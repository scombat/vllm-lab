"""Draws one payload measured in several runs on the same chart, as SVG.

    python3 common/compare.py <out file> <payload> <label>=<run> <label>=<run> [...]

Left: most requests running at once. Right: TTFT p95, with the SLO of `just bench`.
"""

import sys

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402

from matplotlib.ticker import FuncFormatter  # noqa: E402
from results import load  # noqa: E402

COLORS = ["#0072B2", "#D55E00", "#009E73"]  # colour-blind safe
PLAIN = FuncFormatter(lambda v, _: f"{v:g}")  # 128, not 2^7
out, payload, *runs = sys.argv[1:]

fig, (running, ttft) = plt.subplots(1, 2, figsize=(10, 4))
for color, (label, run) in zip(COLORS, (r.split("=", 1) for r in runs)):
    levels = [lvl for lvl in load([run]) if lvl["payload"] == payload]
    c = [lvl["max_concurrency"] for lvl in levels]
    peak = [max(s.get("vllm:num_requests_running", 0) for s in lvl["probe"]) for lvl in levels]
    running.plot(c, peak, "o-", color=color, label=label)
    ttft.plot(c, [lvl["p95_ttft_ms"] for lvl in levels], "o-", color=color, label=label)
ttft.axhline(1000, color="grey", linestyle="--", label="SLO")
ttft.set_yscale("log")
for ax, label in ((running, "requests running (max)"), (ttft, "TTFT p95 (ms)")):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_formatter(PLAIN)
    ax.yaxis.set_major_formatter(PLAIN)
    ax.set_xlabel(f"concurrent requests ({payload})")
    ax.set_ylabel(label)
    ax.grid(alpha=0.3)
    ax.legend()
fig.tight_layout()
fig.savefig(out)
