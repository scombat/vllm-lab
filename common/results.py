"""Loads the runs of a piece: one dict per load level, shared by report.py and plot.py."""

import json
from pathlib import Path


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def load(runs):
    """Every level of these runs, with the probe samples taken while it ran.

    A level measured again in a later run replaces the earlier one, so a run can
    add levels to another (e.g. the decode payload at 256 and 512).
    """
    levels = {}
    for run in map(Path, runs):
        probe = jsonl(run / "probe.jsonl")
        for level in jsonl(run / "levels.jsonl"):
            inside = [s for s in probe if level["start"] <= s["t"] <= level["end"]]
            nearest = min(probe, key=lambda s: abs(s["t"] - level["end"]))
            before = [s for s in probe if s["t"] <= level["start"]][-1:] or [{}]
            after = [s for s in probe if s["t"] >= level["end"]][:1] or probe[-1:]
            counters = {k: v - before[0].get(k, 0) for k, v in after[0].items() if k.endswith("_total")}
            result = json.loads((run / f"{level['file']}.json").read_text())
            levels[level["file"]] = result | {
                "payload": level["file"].rsplit("-c", 1)[0],
                "probe": inside or [nearest],
                "counters": counters,  # what the vLLM counters gained during the level
            }
    return sorted(levels.values(), key=lambda lvl: (lvl["payload"], lvl["max_concurrency"]))
