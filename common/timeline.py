"""Charts of the scheduling piece, as SVG.

    python3 common/timeline.py <out dir> <run> [<run> ...]

interference.svg  one wave per budget: the ITLs of the 8 streams over time, injections as lines
mixed.svg         the same on the realistic load, long prompts as lines
itl.svg           share of the ITLs above a duration, one line per budget
passes.svg        GPU time of a mixed pass against the prompt tokens it computes
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402

from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402
from scheduling import gaps, jsonl, requests, server, variants  # noqa: E402

COLORS = ["#0072B2", "#56B4E9", "#009E73", "#E69F00", "#D55E00"]  # colour-blind safe
PLAIN = FuncFormatter(lambda v, _: f"{v:g}")
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
budgets = {  # b256, b512...: the variants that only change the budget
    int(name[1:]): folder for name, folder in variants(sys.argv[2:]).items() if name[1:].isdigit()
}
budgets = dict(sorted(budgets.items()))
colors = dict(zip(budgets, COLORS))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(out / name, dpi=150)
    plt.close(fig)


def in_ms(axis):
    """Plain numbers on a log axis of durations, instead of 4 x 10^2."""
    axis.set_major_locator(FixedLocator([30, 40, 60, 100, 200, 300, 500, 1000]))
    axis.set_major_formatter(PLAIN)
    axis.set_minor_formatter(NullFormatter())


def over_time(name, traces):
    """One panel per budget: {budget: (token times of each request, injection times)}."""
    if not traces:
        return
    fig, panels = plt.subplots(len(traces), 1, figsize=(10, 2 * len(traces)), sharex=True, sharey=True, squeeze=False)
    for ax, (budget, (streams, arrivals)) in zip(panels[:, 0], traces.items()):
        zero = min(times[0] for times in streams)
        for at in arrivals:
            ax.axvline(at - zero, color="grey", linewidth=0.8, linestyle=":")
        for times in streams:
            ax.plot(*zip(*((t - zero, ms) for t, ms in gaps(times))), ".", color=colors[budget], markersize=2,
                    rasterized=True)  # tens of thousands of points: a bitmap inside the SVG
        ax.set_ylabel(f"ITL (ms)\nbudget {budget}")
        ax.set_yscale("log")
        in_ms(ax.yaxis)
        ax.grid(alpha=0.3)
    panels[-1, 0].set_xlabel("time (s); dotted lines: a long prompt arrives")
    save(fig, name)


waves = {}
mixed = {}
for budget, folder in budgets.items():
    wave = next((w for w in jsonl(folder / "interference.jsonl") if w["kind"] == "inject"), None)
    if wave:
        waves[budget] = [s["tokens"] for s in wave["streams"]], [g[0]["start"] for g in wave["injections"]]
    if (folder / "chat-mixed.json").exists():
        chat = list(requests(json.loads((folder / "chat-mixed.json").read_text())))
        long = list(requests(json.loads((folder / "long-mixed.json").read_text())))
        mixed[budget] = [r[1] for r in chat if len(r[1]) > 1], [r[0] for r in long]
over_time("interference.svg", waves)
over_time("mixed.svg", mixed)

if mixed:
    fig, ax = plt.subplots(figsize=(7, 4))
    for budget, (streams, _) in mixed.items():
        itls = sorted(ms for times in streams for _, ms in gaps(times))
        ax.step(itls, [100 * (len(itls) - i) / len(itls) for i in range(len(itls))], color=colors[budget],
                label=f"budget {budget}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    in_ms(ax.xaxis)
    ax.yaxis.set_major_formatter(PLAIN)
    ax.set_xlabel("ITL (ms)")
    ax.set_ylabel("share of ITLs at least this long (%)")
    ax.grid(alpha=0.3)
    ax.legend()
    save(fig, "itl.svg")

fig, ax = plt.subplots(figsize=(7, 4))
for budget, folder in budgets.items():
    points = [
        (p["ctx_tokens"], p["ms"]) for p in server(folder)["passes"]
        if p["ms"] and p["ctx_tokens"] and p["gen_requests"] == 8
    ]
    if points:
        ax.plot(*zip(*points), ".", color=colors[budget], alpha=0.6, label=f"budget {budget}")
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.xaxis.set_major_formatter(PLAIN)
in_ms(ax.yaxis)
ax.set_xlabel("prompt tokens computed in the pass, beside 8 decodes")
ax.set_ylabel("GPU time of the pass (ms)")
ax.grid(alpha=0.3)
if ax.has_data():
    ax.legend()
save(fig, "passes.svg")
