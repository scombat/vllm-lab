"""Turns the runs of a piece into one Markdown table per payload.

    python3 common/report.py <run> [<run> ...] > summary.md

A run is a folder written by `just job`: one `vllm bench serve` result per level
(<payload>-c<n>.json), when each level ran (levels.jsonl), the probe samples.
"""

import sys

from results import load


def mean(samples, key):
    return sum(s[key] for s in samples) / len(samples)


def hit_rate(counters):
    queries = counters.get("vllm:prefix_cache_queries_total")
    return 100 * counters["vllm:prefix_cache_hits_total"] / queries if queries else None


COLUMNS = [  # header, how to read it from a level
    ("c", lambda r: r["max_concurrency"]),
    ("TTFT p95 (ms)", lambda r: r["p95_ttft_ms"]),
    ("TPOT p95 (ms)", lambda r: r["p95_tpot_ms"]),
    ("ITL p95 (ms)", lambda r: r["p95_itl_ms"]),
    ("E2E p95 (ms)", lambda r: r["p95_e2el_ms"]),
    ("req/s", lambda r: r["request_throughput"]),
    ("goodput (req/s)", lambda r: r.get("request_goodput")),
    ("out tok/s", lambda r: r["output_throughput"]),
    ("running max", lambda r: max(s.get("vllm:num_requests_running", 0) for s in r["probe"])),
    ("KV cache max (%)", lambda r: 100 * max(s.get("vllm:kv_cache_usage_perc", 0) for s in r["probe"])),
    ("preemptions", lambda r: r["counters"].get("vllm:num_preemptions_total")),
    ("prefix hits (%)", lambda r: hit_rate(r["counters"])),
    ("GPU (%)", lambda r: mean(r["probe"], "utilization.gpu")),
    ("power (W)", lambda r: mean(r["probe"], "power.draw")),
]


def cell(value):
    return "" if value is None else f"{value:.1f}" if isinstance(value, float) else str(value)


levels = load(sys.argv[1:])
for payload in sorted({lvl["payload"] for lvl in levels}):
    print(f"## {payload}\n")
    print("| " + " | ".join(h for h, _ in COLUMNS) + " |")
    print("|" + "---|" * len(COLUMNS))
    for r in (lvl for lvl in levels if lvl["payload"] == payload):
        print("| " + " | ".join(cell(get(r)) for _, get in COLUMNS) + " |")
    print()
