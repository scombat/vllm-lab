"""Turns the results of a run into one Markdown table per payload.

    python3 common/report.py out/02-inference-limits/<run> > summary.md

Reads the `vllm bench serve` result of each level (<payload>-c<n>.json), when
each level ran (levels.jsonl) and the probe samples taken meanwhile (probe.jsonl).
"""

import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
probe = [json.loads(line) for line in (run / "probe.jsonl").read_text().splitlines()]
times = {t["file"]: t for t in map(json.loads, (run / "levels.jsonl").read_text().splitlines())}

COLUMNS = [  # header, how to read it from a level's result and probe samples
    ("c", lambda r, p: r["max_concurrency"]),
    ("TTFT p95 (ms)", lambda r, p: r["p95_ttft_ms"]),
    ("TPOT p95 (ms)", lambda r, p: r["p95_tpot_ms"]),
    ("ITL p95 (ms)", lambda r, p: r["p95_itl_ms"]),
    ("E2E p95 (ms)", lambda r, p: r["p95_e2el_ms"]),
    ("req/s", lambda r, p: r["request_throughput"]),
    ("goodput (req/s)", lambda r, p: r.get("request_goodput")),
    ("out tok/s", lambda r, p: r["output_throughput"]),
    ("KV cache max (%)", lambda r, p: 100 * max(s.get("vllm:kv_cache_usage_perc", 0) for s in p)),
    ("GPU (%)", lambda r, p: sum(s["utilization.gpu"] for s in p) / len(p)),
    ("power (W)", lambda r, p: sum(s["power.draw"] for s in p) / len(p)),
]


def samples(result):
    """Probe samples taken while this level ran (or the nearest one)."""
    start, end = times[result["file"]]["start"], times[result["file"]]["end"]
    inside = [s for s in probe if start <= s["t"] <= end]
    return inside or [min(probe, key=lambda s: abs(s["t"] - end))]


def cell(value):
    return "" if value is None else f"{value:.1f}" if isinstance(value, float) else str(value)


levels = [json.loads(f.read_text()) | {"file": f.stem} for f in run.glob("*-c*.json")]
for payload in sorted({lvl["file"].rsplit("-c", 1)[0] for lvl in levels}):
    rows = sorted((lvl for lvl in levels if lvl["file"].startswith(payload + "-c")),
                  key=lambda lvl: lvl["max_concurrency"])
    print(f"## {payload}\n")
    print("| " + " | ".join(h for h, _ in COLUMNS) + " |")
    print("|" + "---|" * len(COLUMNS))
    for r in rows:
        print("| " + " | ".join(cell(get(r, samples(r))) for _, get in COLUMNS) + " |")
    print()
