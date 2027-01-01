"""Tables of the scheduling piece, from the folders written by `just sweep`.

    python3 common/scheduling.py <run> [<run> ...] > summary.md

A run holds one folder per variant (see 04-scheduling/variants); a variant measured again in
a later run replaces the earlier one. Everything is read from the raw files: the server log
(configuration, one line per pass), the probe samples and the token timestamps.
"""

import json
import re
import statistics as st
import sys
from datetime import datetime, timezone
from pathlib import Path

SLO_TTFT, SLO_TPOT = 1000, 50  # ms, same as `just bench`
BLOCK = 64  # tokens per KV cache block
MIN_BLOCKS = 421  # the heaviest load: 8 conversations of 2024 tokens, 5 long prompts of 2100
ITERATION = re.compile(
    r"INFO (\d\d-\d\d \d\d:\d\d:\d\d).*Iteration\((\d+)\): (\d+) context requests, (\d+) context tokens, "
    r"(\d+) generation requests, (\d+) generation tokens(?:, iteration elapsed time: ([\d.]+) ms)?"
)


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def percentile(values, p):
    values = sorted(values)
    if not values:
        return None
    rank = (len(values) - 1) * p / 100
    low = int(rank)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (rank - low)


def gaps(tokens):
    return [(b, 1000 * (b - a)) for a, b in zip(tokens, tokens[1:])]


def variants(runs):
    """{variant name: its folder}, for every variant that reached its first measure."""
    found = {}
    for run in map(Path, runs):
        for folder in sorted(p for p in run.iterdir() if (p / "probe.jsonl").exists()):
            found[folder.name] = folder
    def natural(name):  # b256 before b1024
        return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name)]

    return {name: found[name] for name in sorted(found, key=natural)}


def stamp(text, year):
    return datetime.strptime(f"{year}-{text}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()


def server(folder):
    """What the log says: effective configuration and every pass, in order."""
    log = (folder / "server.log").read_text()
    probe = jsonl(folder / "probe.jsonl")
    year = datetime.fromtimestamp(probe[0]["t"], timezone.utc).year

    def last(pattern):
        matches = re.findall(pattern, log)
        return matches[-1] if matches else None

    tokens = last(r"GPU KV cache size: ([\d,]+) tokens")
    first = re.search(r"INFO (\d\d-\d\d \d\d:\d\d:\d\d)", log)
    passes = [
        dict(zip(("t", "index", "ctx_requests", "ctx_tokens", "gen_requests", "gen_tokens", "ms"),
                 (stamp(m[0], year), *map(int, m[1:6]), float(m[6]) if m[6] else None)))
        for m in ITERATION.findall(log)
    ]
    return {
        "blocks": int(tokens.replace(",", "")) // BLOCK if tokens else None,
        "max_model_len": last(r"Maximum concurrency for ([\d,]+) tokens"),
        "attention": last(r"attention \|\s+\d+ \| (\w+)"),
        "graphs": last(r"'cudagraph_mode': <CUDAGraphMode\.(\w+)"),
        "capture": last(r"'max_cudagraph_capture_size': (\d+)"),
        "startup": probe[0]["t"] - stamp(first[1], year) if first else None,
        "passes": passes,
        "probe": probe,
    }


def gained(probe, start, end, key):
    """What a vLLM counter gained between two times."""
    before = [s for s in probe if s["t"] <= start and key in s][-1:] or probe[:1]
    after = [s for s in probe if s["t"] >= end and key in s][:1] or probe[-1:]
    return after[0].get(key, 0) - before[0].get(key, 0)


def injections(wave):
    """Each injection of a wave: what it cost the eight streams.

    The delay of a stream is the time its tokens took after the injection, beyond what the
    same number of tokens takes at the pace measured right before it.
    """
    groups = wave["injections"]
    for i, group in enumerate(groups):
        at = group[0]["start"]
        following = groups[i + 1][0]["start"] if i + 1 < len(groups) else at + 5
        window = min(2, (following - at) * 2 / 3)
        quiet = min(1.5, (following - at) / 3)
        before, after = [], []
        for stream in wave["streams"]:
            itls = gaps(stream["tokens"])
            before += [ms for t, ms in itls if at - quiet <= t < at]
            after.append([ms for t, ms in itls if at <= t < at + window])
        if not before or not all(after):
            continue  # a stream was already finished
        pace = st.mean(before)
        yield {
            "length": sum(r["prompt_tokens"] for r in group),
            "before": pace,
            "max_itl": st.median(max(a) for a in after),
            "delay": st.mean(sum(a) - pace * len(a) for a in after),
            "ttft": max(1000 * (r["tokens"][0] - r["start"]) for r in group),
        }


def mixed_passes(passes, wave, length):
    """The consecutive passes that computed `length` injected tokens beside the 8 streams."""
    start, end = wave["streams"][0]["start"], max(s["tokens"][-1] for s in wave["streams"])
    groups, current = [], []
    for p in (p for p in passes if start - 1 <= p["t"] <= end + 1):
        if p["ctx_tokens"] and p["gen_requests"] == 8:
            current.append(p)
        elif current:
            groups.append(current)
            current = []
    return [g for g in groups + [current] if g and sum(p["ctx_tokens"] for p in g) == length]


def table(title, header, rows):
    rows = list(rows)
    if not rows:
        return
    print(f"## {title}\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        cells = ("" if v is None else f"{v:.2f}" if isinstance(v, float) else str(v) for v in row)
        print("| " + " | ".join(cells) + " |")
    print()


def configuration(name, log):
    preemptions = log["probe"][-1].get("vllm:num_preemptions_total", 0)
    queries = log["probe"][-1].get("vllm:prefix_cache_queries_total", 0)
    hits = log["probe"][-1].get("vllm:prefix_cache_hits_total", 0)
    peak = max(s.get("vllm:kv_cache_usage_perc", 0) for s in log["probe"])
    interference = not name.startswith("a-")  # the decode variants need far fewer blocks
    accepted = not preemptions and (not interference or (log["blocks"] or 0) >= MIN_BLOCKS)
    return (name, log["startup"], log["blocks"], log["max_model_len"], log["attention"], log["graphs"],
            log["capture"], 100 * peak, int(preemptions), 100 * hits / queries if queries else None,
            "yes" if accepted else "NO")


def decode(name, folder, log):
    """Experiment A: one row per level, over its repetitions."""
    levels = {}
    for level in jsonl(folder / "levels.jsonl"):
        if match := re.fullmatch(r"decode-r\d+-c(\d+)", level["file"]):
            levels.setdefault(int(match[1]), []).append(level)
    for c, repeats in sorted(levels.items()):
        results = [json.loads((folder / f"{r['file']}.json").read_text()) for r in repeats]
        tpots = [r["mean_tpot_ms"] for r in results]
        inside = [s for r in repeats for s in log["probe"] if r["start"] <= s["t"] <= r["end"]
                  and s.get("vllm:num_requests_running") == c]  # not while the client starts
        timed = [
            p["ms"] for r in repeats for p in log["passes"]
            if r["start"] <= p["t"] <= r["end"] and p["ms"] and not p["ctx_tokens"] and p["gen_requests"] == c
        ]
        yield (name, c, len(repeats), st.mean(tpots), min(tpots), max(tpots),
               st.mean(r["output_throughput"] for r in results),
               st.mean(s["utilization.gpu"] for s in inside) if inside else None,
               st.median(timed) if timed else None)


def interference(name, folder, log):
    """Experiment B: one row per kind of wave and injected length."""
    waves = jsonl(folder / "interference.jsonl")
    for kind in dict.fromkeys(w["kind"] for w in waves):
        mine = [w for w in waves if w["kind"] == kind]
        itls = [ms for w in mine for s in w["streams"] for _, ms in gaps(s["tokens"])]
        merged = sum(s.get("generated", 0) - len(s["tokens"]) for w in mine for s in w["streams"])
        if merged:  # several tokens in one chunk: the ITLs would be wrong
            print(f"{name}, {kind}: {merged} tokens arrived without their own chunk", file=sys.stderr)
        if kind == "alone":
            yield (name, kind, 0, 0, None, None, st.median(itls), percentile(itls, 99.9), None, None)
            continue
        seen = [i for w in mine for i in injections(w)]
        for length in sorted({i["length"] for i in seen}):
            same = [i for i in seen if i["length"] == length]
            groups = [g for w in mine for g in mixed_passes(log["passes"], w, length)]
            timed = [p["ms"] for g in groups for p in g if p["ms"]]
            yield (name, kind, length, len(same),
                   "/".join(map(str, sorted({len(g) for g in groups}))) or None,
                   st.median(timed) if timed else None,
                   st.median(i["before"] for i in same), st.median(i["max_itl"] for i in same),
                   st.median(i["delay"] for i in same), st.median(i["ttft"] for i in same))


def requests(result):
    """(start, token times, TTFT, TPOT) of every successful request, in ms for the last two."""
    for start, ttft, itls, error in zip(*(result[k] for k in ("start_times", "ttfts", "itls", "errors"))):
        if error or not ttft:
            continue
        times = [start + ttft]
        for itl in itls:
            times.append(times[-1] + itl)
        yield start, times, 1000 * ttft, 1000 * sum(itls) / len(itls) if itls else 0


def mixed(name, folder, log):
    """Experiment C: one row per population; ITLs only while 8 conversations are in flight."""
    windows = {lvl["file"]: lvl for lvl in jsonl(folder / "levels.jsonl")}
    for file in ("chat-alone", "chat-mixed", "long-mixed"):
        if file not in windows:
            continue
        result = json.loads((folder / f"{file}.json").read_text())
        rows = list(requests(result))
        last = max(start for start, *_ in rows) if file != "long-mixed" else float("inf")
        itls = [ms for _, times, _, _ in rows for t, ms in gaps(times) if t <= last]
        ttfts, tpots = [r[2] for r in rows], [r[3] for r in rows]
        window = windows[file]["start"], windows[file]["end"]
        queued = gained(log["probe"], *window, "vllm:request_queue_time_seconds_count")
        waited = gained(log["probe"], *window, "vllm:request_queue_time_seconds_sum")
        good = sum(a <= SLO_TTFT and b <= SLO_TPOT for a, b in zip(ttfts, tpots))
        yield (name, file, len(rows), *(percentile(ttfts, p) for p in (50, 95, 99)),
               st.mean(tpots), percentile(tpots, 95), *(percentile(itls, p) for p in (50, 95, 99, 99.9)),
               *(100 * sum(i > ms for i in itls) / len(itls) if itls else None for ms in (100, 250)),
               st.median(max((ms for _, ms in gaps(r[1])), default=0) for r in rows),
               result["output_throughput"], 100 * good / len(rows), good / result["duration"],
               1000 * waited / queued if queued else None)


def main(runs):
    found = {name: (folder, server(folder)) for name, folder in variants(runs).items()}
    table("Effective configuration",
          ["variant", "startup (s)", "KV blocks", "max_model_len", "attention", "CUDA graphs", "largest capture",
           "KV cache max (%)", "preemptions", "prefix hits (%)", "accepted"],
          (configuration(n, log) for n, (_, log) in found.items()))
    table("A: decode", ["variant", "c", "repeats", "TPOT (ms)", "lowest", "highest", "out tok/s", "GPU (%)",
                        "pass on the GPU (ms)"],
          (row for n, (f, log) in found.items() for row in decode(n, f, log)))
    table("B: interference", ["variant", "wave", "prompt tokens", "injections", "passes", "mixed pass (ms)",
                              "ITL before (ms)", "longest ITL (ms)", "delay per stream (ms)", "injected TTFT (ms)"],
          (row for n, (f, log) in found.items() for row in interference(n, f, log)))
    table("C: mixed load", ["variant", "population", "requests", "TTFT p50", "p95", "p99", "TPOT mean", "p95",
                            "ITL p50", "p95", "p99", "p99.9", "ITL > 100 ms (%)", "ITL > 250 ms (%)",
                            "longest ITL, median", "out tok/s", "within SLO (%)", "goodput (req/s)",
                            "queue, both (ms)"],
          (row for n, (f, log) in found.items() for row in mixed(n, f, log)))


if __name__ == "__main__":
    main(sys.argv[1:])
