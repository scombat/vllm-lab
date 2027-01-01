"""Draws the charts of a piece as SVG files.

    python3 common/plot.py <out dir> <run> [<run> ...]

throughput.svg  output tokens/s per concurrency level, one line per payload
latency.svg     TTFT p95 and TPOT p95 per concurrency level, with the SLOs
goodput.svg     requests/s served, and served within the SLOs
memory.svg      KV cache peak and preemptions per concurrency level
roofline.svg    the GPU roofline with the measured decode and prefill points
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402

from matplotlib.ticker import FuncFormatter  # noqa: E402
from results import load  # noqa: E402

SLO = {"p95_ttft_ms": 1000, "p95_tpot_ms": 50}  # same as `just bench`
COLORS = {"wildchat": "#0072B2", "prefill": "#D55E00", "decode": "#009E73", "prefix": "#CC79A7"}  # colour-blind safe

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

fig, panels = plt.subplots(1, 2, figsize=(10, 4))
for lvl in levels:
    lvl["kv_peak"] = 100 * max(s.get("vllm:kv_cache_usage_perc", 0) for s in lvl["probe"])
    lvl["preemptions"] = lvl["counters"].get("vllm:num_preemptions_total", 0)
for ax, (key, label) in zip(panels, [("kv_peak", "KV cache peak (%)"), ("preemptions", "preemptions")]):
    for p in payloads:
        ax.plot(*series(p, key), "o-", color=COLORS[p], label=p)
    axes(ax, label)
panels[0].legend()
save(fig, "memory.svg")

# Roofline of the GPU, with the measured points placed on it. Model: a forward pass
# does 2 FLOP per weight per token (attention FLOPs ignored) and reads every weight
# once (2 bytes in BF16), plus the KV cache of each request in the batch.
#   decode, B requests: i = 2N.B / (2N + B.M_kv), M_kv = KV cache read per request
#   and step, at the payload's average context (input + half the output);
#   one prefill of n tokens (c=1): about n FLOP/byte, done in the median TTFT.
GPU = {"name": "A10G", "flops": 125e12, "bandwidth": 600e9}  # FP16 dense, AWS Builder Center
MODELS = {  # parameters, and KV cache bytes per token: 2 (K, V) x layers x KV heads x head dim x 2 bytes
    "Qwen/Qwen2.5-1.5B-Instruct": {"params": 1.54e9, "kv_per_token": 2 * 28 * 2 * 128 * 2},
    "Qwen/Qwen3-8B": {"params": 8.19e9, "kv_per_token": 2 * 36 * 8 * 128 * 2},
}
PREFILL_TOKENS = 2000  # same as the prefill payload in `just bench`
DECODE_CONTEXT = 200 + 1000 / 2  # decode payload: 200 in, 1000 out, so 700 tokens on average

model = MODELS[levels[0]["model_id"]]
params, kv = model["params"], model["kv_per_token"] * DECODE_CONTEXT


def intensity(batch):
    return 2 * params * batch / (2 * params + batch * kv)


ridge = GPU["flops"] / GPU["bandwidth"]
fig, ax = plt.subplots(figsize=(7, 4.5))
x = [0.5, ridge, 10_000]
ax.plot(x, [min(GPU["flops"], i * GPU["bandwidth"]) / 1e12 for i in x], color="black", label=f"{GPU['name']} roofline")
ax.axvline(ridge, color="grey", linestyle=":", label=f"ridge point ({ridge:.0f} FLOP/byte)")
decode = [lvl for lvl in levels if lvl["payload"] == "decode"]
running = [max(s.get("vllm:num_requests_running", 0) for s in lvl["probe"]) or lvl["max_concurrency"] for lvl in decode]
ax.plot([intensity(b) for b in running], [2 * params * lvl["output_throughput"] / 1e12 for lvl in decode],
        "o-", color=COLORS["decode"], label=f"decode, measured ({min(running):.0f} to {max(running):.0f} requests running)")
first = next((lvl for lvl in levels if lvl["payload"] == "prefill" and lvl["max_concurrency"] == 1), None)
if first:
    tflops = 2 * params * PREFILL_TOKENS / (first["median_ttft_ms"] / 1000) / 1e12
    ax.plot([PREFILL_TOKENS], [tflops], "s", color=COLORS["prefill"], label=f"prefill of {PREFILL_TOKENS} tokens, measured")
ax.set_xscale("log")
ax.set_yscale("log")
ax.xaxis.set_major_formatter(PLAIN)
ax.yaxis.set_major_formatter(PLAIN)
ax.set_xlabel("arithmetic intensity (FLOP/byte)")
ax.set_ylabel("TFLOP/s")
ax.grid(alpha=0.3, which="both")
ax.legend(fontsize="small", loc="lower right")
save(fig, "roofline.svg")
