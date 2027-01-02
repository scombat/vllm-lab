"""Injects prompts while eight answers are being generated, and timestamps every token.

    python3 common/interference.py <out file> <model> <kind> <waves>

`vllm bench serve` cannot wait for a request to reach its decode, this script can. One wave:
start 8 requests (200 tokens in, 1000 out), wait until each one streams, then inject prompts
that ask for a single token. Kinds of wave:

alone    no injection, the reference
inject   6 prompts of 2000 tokens, one every 5 s
pairs    the same, two prompts at a time
lengths  prompts of 32 to 1024 tokens, 3 of each in a shuffled order, one every 1.5 s

Prompts are random token ids drawn from the wave's own seed: the same in every run, and never
twice in a wave, so the prefix cache cannot answer. One JSON line per wave; times are in
seconds since the epoch.
"""

import asyncio
import json
import os
import random
import sys
import time

import aiohttp

URL = "http://localhost:8000"
STREAMS, STREAM_IN, STREAM_OUT = 8, 200, 1000
READY = 10  # tokens received by every stream before the first injection
SETTLE = 2  # seconds of undisturbed decode, right after
LENGTHS = [32, 64, 128, 256, 512, 1024]
SPEED = float(os.environ.get("LAB_SPEED", 1))  # tests only: a fake server this much faster
EPOCH = time.time() - time.perf_counter()


def now():
    return EPOCH + time.perf_counter()


def plan(kind, rng):
    """The injections of a wave, as (seconds to wait after it, prompt lengths)."""
    if kind == "alone":
        return []
    if kind == "lengths":
        lengths = LENGTHS * 3
        rng.shuffle(lengths)
        return [(1.5, [n]) for n in lengths]
    return [(5, [2000] * (2 if kind == "pairs" else 1))] * 6


async def complete(session, model, prompt, max_tokens, on_token=lambda n: None):
    """One streamed completion: when it was sent, when each token arrived."""
    body = {
        "model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0,
        "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True},
    }
    record = {"start": now(), "prompt_tokens": len(prompt), "tokens": []}
    async with session.post(f"{URL}/v1/completions", json=body) as response:
        response.raise_for_status()
        async for line in response.content:
            if not line.startswith(b"data: {"):
                continue
            arrived, chunk = now(), json.loads(line[6:])
            if chunk.get("error"):
                raise RuntimeError(chunk["error"])
            if chunk.get("choices"):
                record["tokens"].append(arrived)
                on_token(len(record["tokens"]))
            if chunk.get("usage"):
                record["generated"] = chunk["usage"]["completion_tokens"]
    return record


async def wave(session, model, kind, seed):
    rng = random.Random(f"{kind}-{seed}")

    def prompt(length):
        return [rng.randrange(1000, 100_000) for _ in range(length)]

    async with session.post(f"{URL}/reset_prefix_cache") as response:
        response.raise_for_status()
    ready = [asyncio.Event() for _ in range(STREAMS)]
    streams = [
        asyncio.create_task(complete(
            session, model, prompt(STREAM_IN), STREAM_OUT,
            lambda n, event=event: event.set() if n >= READY else None,
        ))
        for event in ready
    ]
    everyone = asyncio.gather(*(event.wait() for event in ready))
    await asyncio.wait([everyone, *streams], return_when=asyncio.FIRST_COMPLETED)
    if not everyone.done():  # a stream ended before the others started: it failed
        raise RuntimeError("a stream ended before every stream was decoding")
    await asyncio.sleep(SETTLE / SPEED)
    injections = []
    for pause, lengths in plan(kind, rng):
        prompts = [prompt(n) for n in lengths]
        injections.append([asyncio.create_task(complete(session, model, p, 1)) for p in prompts])
        await asyncio.sleep(pause / SPEED)
    return {
        "kind": kind,
        "seed": seed,
        "streams": await asyncio.gather(*streams),
        "injections": [await asyncio.gather(*group) for group in injections],
    }


async def main(out, model, kind, waves):
    timeout = aiohttp.ClientTimeout(total=300)
    connector = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        for seed in range(int(waves)):
            record = await wave(session, model, kind, seed)
            with open(out, "a") as file:
                file.write(json.dumps(record) + "\n")
            print(f"{kind} wave {seed + 1}/{waves}: {len(record['injections'])} injections")


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
