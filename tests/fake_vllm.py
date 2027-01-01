"""Stands in for the `vllm` command in tests/run.sh: same interface, no model, no GPU.

`serve` spends a token budget like the scheduler does (running requests in order, then the
waiting ones) and a pass lasts max(40 ms, 0.256 ms per prompt token), divided by LAB_SPEED. `bench serve` sends the load and writes the fields common/scheduling.py reads.
"""

import argparse
import asyncio
import json
import os
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import aiohttp
from aiohttp import web

SPEED = float(os.environ["LAB_SPEED"])
URL = "http://localhost:8000"


def log(message):
    print(f"(APIServer pid=1) INFO {datetime.now(timezone.utc):%m-%d %H:%M:%S} [fake.py:1] {message}", flush=True)


def serve(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
    budget = parser.parse_known_args(argv)[0].max_num_batched_tokens
    running, waiting = [], []

    async def engine(_):
        async def loop():
            index = 0
            while True:
                left, plan = budget, []
                running.extend(waiting)
                waiting.clear()
                for r in running:
                    n = min(left, r["todo"] or 1)
                    if n:
                        plan.append((r, n, bool(r["todo"])))
                        left -= n
                if not plan:
                    await asyncio.sleep(0.001)
                    continue
                prompts = [n for _, n, prefill in plan if prefill]
                ms = max(40, 0.256 * sum(prompts))
                await asyncio.sleep(ms / 1000 / SPEED)
                log(f"Engine 000: Iteration({index}): {len(prompts)} context requests, {sum(prompts)} context tokens, "
                    f"{len(plan) - len(prompts)} generation requests, {len(plan) - len(prompts)} generation tokens, "
                    f"iteration elapsed time: {ms:.2f} ms, GPU KV cache usage: 10.0%")
                index += 1
                for r, n, prefill in plan:
                    r["todo"] -= n if prefill else 0
                    if not r["todo"]:
                        r["left"] -= 1
                        r["queue"].put_nowait(r["left"])
                        if not r["left"]:
                            running.remove(r)
        app["engine"] = asyncio.create_task(loop())

    async def completions(request):
        body = await request.json()
        size = len(body["prompt"])
        r = {"todo": size, "left": body["max_tokens"], "queue": asyncio.Queue()}
        waiting.append(r)
        response = web.StreamResponse()
        await response.prepare(request)
        left = 1
        while left:
            left = await r["queue"].get()
            await response.write(b'data: {"choices": [{"text": "x"}]}\n\n')
        usage = {"choices": [], "usage": {"completion_tokens": body["max_tokens"]}}
        await response.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())
        return response

    async def ok(_):
        return web.Response(text="")

    async def metrics(_):
        return web.Response(text='vllm:kv_cache_usage_perc{engine="0"} 0.1\nvllm:num_preemptions_total{engine="0"} 0.0\n')

    log("config: 'cudagraph_mode': <CUDAGraphMode.FULL_AND_PIECEWISE: (2, 1)>, 'max_cudagraph_capture_size': 512}")
    log("GPU KV cache size: 35,008 tokens, Maximum concurrency for 34,944 tokens per request: 1.00x")
    app = web.Application()
    app.on_startup.append(engine)
    app.add_routes([web.get("/health", ok), web.get("/metrics", metrics), web.post("/reset_prefix_cache", ok),
                    web.post("/v1/completions", completions)])
    web.run_app(app, port=8000, print=None, access_log=None)


async def bench(a):
    rng = random.Random(a.seed)
    long = a.request_rate < float("inf")
    size = a.random_input_len if a.dataset_name == "random" else 100
    limit = asyncio.Semaphore(a.max_concurrency or 10_000)
    outputs = []

    async def one(session):
        async with limit:
            start, times = time.perf_counter(), []
            body = {"prompt": [1] * size, "max_tokens": a.random_output_len or a.custom_output_len}
            async with session.post(f"{URL}/v1/completions", json=body) as response:
                async for line in response.content:
                    if b'"text"' in line:
                        times.append(time.perf_counter())
            outputs.append((start, times[0] - start, [y - x for x, y in zip(times, times[1:])]))

    began = time.perf_counter()
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as session:
        tasks = []
        for _ in range(a.num_prompts):
            tasks.append(asyncio.create_task(one(session)))
            if long:
                await asyncio.sleep(rng.expovariate(a.request_rate) / SPEED)
        await asyncio.gather(*tasks)
    duration = time.perf_counter() - began
    result = {
        "start_times": [o[0] for o in outputs], "ttfts": [o[1] for o in outputs], "itls": [o[2] for o in outputs],
        "errors": ["" for _ in outputs], "duration": duration,
        "output_throughput": sum(1 + len(o[2]) for o in outputs) / duration,
        "mean_tpot_ms": 1000 * statistics.mean(statistics.mean(o[2]) for o in outputs),
    }
    Path(a.result_dir, a.result_filename).write_text(json.dumps(result))


if sys.argv[1] == "serve":
    serve(sys.argv[2:])
else:
    p = argparse.ArgumentParser()
    for name in ("seed", "num-prompts", "max-concurrency", "random-input-len", "random-output-len", "custom-output-len"):
        p.add_argument(f"--{name}", type=int)
    for name in ("dataset-name", "result-dir", "result-filename"):
        p.add_argument(f"--{name}")
    p.add_argument("--request-rate", type=float, default=float("inf"))
    asyncio.run(bench(p.parse_known_args(sys.argv[3:])[0]))
