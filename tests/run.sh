#!/usr/bin/env bash
# Plays a piece's sweep with fake `vllm` and `nvidia-smi` commands, then checks that the
# analysis finds in the raw files what the fake scheduler did. Usage: tests/run.sh <piece>
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf "$work" out-wildchat.jsonl' EXIT
mkdir "$work/bin"
uv venv -q "$work/venv"
uv pip install -q --python "$work/venv/bin/python3" aiohttp matplotlib
printf '#!/bin/sh\nexec python3 "%s/tests/fake_vllm.py" "$@"\n' "$PWD" > "$work/bin/vllm"
printf '#!/bin/sh\ncase "$1" in *memory.used) echo 0;; *) echo "50, 10, 100, 90";; esac\n' > "$work/bin/nvidia-smi"
chmod +x "$work"/bin/*
# workloads.py needs the dataset and the tokenizer: the fake bench does not read its output
printf '#!/bin/sh\n[ "$1" = common/workloads.py ] && exec touch "$2"\nexec "%s" "$@"\n' "$work/venv/bin/python3" > "$work/bin/python3"
chmod +x "$work/bin/python3"
export PATH="$work/bin:$PATH" LAB_MOUNT="$work/results" LAB_SPEED=8
REPEATS=1 WAVES=1 CHATS=12 LONGS=4 ONLY="a-1.5b-standard b256 b2048 b4096" just sweep "$1" > "$work/out.txt" 2>&1 \
  || { tail -60 "$work/out.txt"; exit 1; }
run=$(echo "$work/results/$1"/*)
cat "$run/summary.md"
python3 common/timeline.py "$work/charts" "$run"
ls "$work/charts"
if [ -n "${KEEP:-}" ]; then mkdir -p "$KEEP" && cp -R "$run" "$work/charts" "$KEEP"; fi

expect() { grep -qE "$1" "$run/summary.md" || { echo "missing in the summary: $1"; exit 1; }; }
expect '^\| b256 \| inject \| 2000 \| [1-9][0-9]* \| 9 \|'   # the passes of 2000 tokens beside 8 decodes
expect '^\| b2048 \| inject \| 2000 \| [1-9][0-9]* \| 1 \|'
expect '^\| b2048 \| lengths \| 128 \|'
expect '^\| b4096 \| pairs \| 4000 \|'
expect '^\| b2048 \| chat-alone \| 12 \|'
expect '^\| b256 \| long-mixed \| 4 \|'
echo OK
