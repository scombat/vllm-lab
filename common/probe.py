"""Samples the GPU and vLLM every few seconds while the bench runs.

    python3 common/probe.py out/probe.jsonl &

One JSON line per sample: the time, a few nvidia-smi readings and the vLLM
gauges and counters we report on (KV cache, preemptions, prefix cache, queue).
"""

import json
import os
import subprocess
import sys
import time
import urllib.request

EVERY = float(os.environ.get("PROBE_EVERY", 5))  # seconds
GPU = "utilization.gpu,utilization.memory,memory.used,power.draw"
VLLM = (
    "vllm:kv_cache_usage_perc",
    "vllm:num_preemptions_total",
    "vllm:prefix_cache_queries_total",
    "vllm:prefix_cache_hits_total",
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:request_queue_time_seconds_sum",
    "vllm:request_queue_time_seconds_count",
)


def gpu():
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={GPU}", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()[0]
    return dict(zip(GPU.split(","), map(float, out.split(", "))))


def vllm():
    text = urllib.request.urlopen("http://localhost:8000/metrics").read().decode()
    values = {}
    for line in text.splitlines():
        name = line.split("{")[0].split(" ")[0]
        if name in VLLM:  # summed over labels (one engine, one model here)
            values[name] = values.get(name, 0) + float(line.rsplit(" ", 1)[1])
    return values


with open(sys.argv[1], "a") as out:
    while True:
        out.write(json.dumps({"t": time.time(), **gpu(), **vllm()}) + "\n")
        out.flush()
        time.sleep(EVERY)
