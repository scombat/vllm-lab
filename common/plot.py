"""Draws the charts of a piece as SVG files.

    python3 common/plot.py <out dir> <run> [<run> ...]

throughput.svg  output tokens/s per concurrency level, one line per payload
latency.svg     TTFT p95 and TPOT p95 per concurrency level, with the SLOs
goodput.svg     requests/s served, and served within the SLOs
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402

from matplotlib.ticker import FuncFormatter  # noqa: E402
from results import load  # noqa: E402

SLO = {"p95_ttft_ms": 1000, "p95_tpot_ms": 50}  # same as `just bench`
COLORS = {"wildchat": "#0072B2", "prefill": "#D55E00", "decode": "#009E73"}  # colour-blind safe

PLAIN = FuncFormatter(lambda v, _: f"{v:g}")  # 128, not 2^7
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
levels = load(sys.argv[2:])
payloads = [p for p in COLORS if any(lvl["payload"] == p for lvl in levels)]


def series(payload, key):
    rows = [lvl for lvl in levels if lvl["payload"] == payload]
    return [r["max_concurrency"] for r in rows], [r.get(key) for r in rows]


def axes(ax, ylabel):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_formatter(PLAIN)
    ax.yaxis.set_major_formatter(PLAIN)
    ax.set_xlabel("concurrent requests")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(out / name)
    plt.close(fig)


fig, ax = plt.subplots(figsize=(7, 4))
for p in payloads:
    ax.plot(*series(p, "output_throughput"), "o-", color=COLORS[p], label=p)
axes(ax, "output tokens/s")
ax.legend()
save(fig, "throughput.svg")

fig, panels = plt.subplots(1, 2, figsize=(10, 4))
for ax, (key, label) in zip(panels, [("p95_ttft_ms", "TTFT p95 (ms)"), ("p95_tpot_ms", "TPOT p95 (ms)")]):
    for p in payloads:
        ax.plot(*series(p, key), "o-", color=COLORS[p], label=p)
    ax.axhline(SLO[key], color="grey", linestyle="--", label="SLO")
    ax.set_yscale("log")
    axes(ax, label)
panels[0].legend()
save(fig, "latency.svg")

fig, ax = plt.subplots(figsize=(7, 4))
for p in payloads:
    ax.plot(*series(p, "request_throughput"), "o-", color=COLORS[p], label=f"{p}: served")
    ax.plot(*series(p, "request_goodput"), "o--", color=COLORS[p], alpha=0.6, label=f"{p}: within SLO")
axes(ax, "requests/s")
ax.legend(fontsize="small")
save(fig, "goodput.svg")
