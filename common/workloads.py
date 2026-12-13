"""Builds the WildChat payload: a fixed sample of real first user turns.

    python3 common/workloads.py out/wildchat.jsonl

Same revision, same seed, same sample on every run: every piece replays exactly
the same requests. The prefill and decode payloads need no file: they are
`vllm bench serve --dataset-name random` with fixed lengths (see the justfile).
"""

import json
import sys

from datasets import load_dataset

REVISION = "f12f35c1a0a6084770f68fa40a6167d36b1984e1"  # allenai/WildChat-1M, ODC-BY
SHARD = "data/train-00000-of-00014.parquet"  # 1/14 of the dataset, plenty to sample from
SEED = 42
SIZE = 1000

rows = load_dataset("allenai/WildChat-1M", revision=REVISION, data_files=SHARD, split="train")
rows = rows.filter(lambda r: not r["redacted"]).shuffle(seed=SEED).select(range(SIZE))

with open(sys.argv[1], "w") as out:
    for row in rows:
        prompt = row["conversation"][0]["content"]  # the first user turn
        out.write(json.dumps({"prompt": prompt}, ensure_ascii=False) + "\n")
