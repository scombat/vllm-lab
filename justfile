# vLLM lab: `just` lists the recipes. Each piece is a folder of settings
# (serve.args, lab.env); the recipes are the same for every piece.
# Setup (README): copy .env.example to .env and set LAB_BUCKET.

set dotenv-load

image := "vllm/vllm-openai:v0.35.0"  # pinned for the whole series
ref := env("LAB_REF", "main")  # branch of the lab the job runs, to try a change before merging it
repo := "https://codeload.github.com/scombat/vllm-lab/tar.gz/refs/heads/" + ref
bucket := env("LAB_BUCKET", "")  # your Hugging Face bucket for the results
timeout := env("LAB_TIMEOUT", "4h")  # a job is stopped (and no longer paid) after this

# Launch a piece on a Hugging Face A10G (paid, ~1 $/h, stops at the timeout).
run lab *env:
    @test -n "{{bucket}}" || { echo "Set LAB_BUCKET in .env (see README)"; exit 1; }
    hf jobs run --flavor a10g-small --timeout {{timeout}} --secrets HF_TOKEN \
      -v hf://buckets/{{bucket}}:/results {{env}} {{image}} \
      bash -c "pip install -q rust-just datasets && curl -sL {{repo}} | tar xz \
      && cd vllm-lab-* && just job {{lab}}"

# A short run to check the whole chain: one payload, three levels (~10 min).
smoke lab:
    just run {{lab}} -e PAYLOADS=prefill -e "'CONCURRENCY=1 4 16'"

# Copy the runs of a piece from the bucket to results/raw/ (not committed).
fetch lab:
    hf buckets sync hf://buckets/{{bucket}}/{{lab}} results/raw/{{lab}} --exclude server.log

# Table and charts from some runs of a piece (later runs win), into results/<piece>/.
# e.g. just results 02-inference-limits 20261213-1145 20261213-2030
results lab +runs:
    #!/usr/bin/env bash
    set -euo pipefail
    runs=$(for r in {{runs}}; do echo results/raw/{{lab}}/$r; done)
    mkdir -p results/{{lab}}
    python3 common/report.py $runs > results/{{lab}}/summary.md
    uv run -q --with matplotlib python3 common/plot.py results/{{lab}} $runs

# One payload of several runs on the same chart, into results/<lab>/compare-<payload>.svg.
# e.g. just compare 03-memory prefix "off=03-memory-baseline/20270101-0130" "on=03-memory/20270101-0134"
[positional-arguments]
compare lab payload +runs:
    #!/usr/bin/env bash
    set -euo pipefail
    runs=()
    for r in "${@:3}"; do runs+=("${r%%=*}=results/raw/${r#*=}"); done
    uv run -q --with matplotlib python3 common/compare.py "results/$1/compare-$2.svg" "$2" "${runs[@]}"

# Inside the job: start vLLM and the probe, replay every payload at every
# level, write the report; everything lands in the bucket.
job lab:
    #!/usr/bin/env bash
    set -euo pipefail
    source {{lab}}/lab.env
    out=/results/{{lab}}/$(date -u +%Y%m%d-%H%M) && mkdir -p "$out"
    cp {{lab}}/serve.args {{lab}}/lab.env "$out"
    python3 common/workloads.py out-wildchat.jsonl
    export VLLM_SERVER_DEV_MODE=1  # opens /reset_prefix_cache; the port never leaves the job
    vllm serve "$MODEL" $(cat {{lab}}/serve.args) > "$out/server.log" 2>&1 &
    until curl -sf localhost:8000/health > /dev/null; do sleep 5; done
    python3 common/probe.py "$out/probe.jsonl" &
    for payload in $PAYLOADS; do
      for c in $CONCURRENCY; do just bench "$out" "$MODEL" "$payload" "$c"; done
    done
    python3 common/report.py "$out" > "$out/summary.md"
    cat "$out/summary.md"

# One load level: `c` requests in flight, 10 rounds of them. Every level replays the
# same seed, so the prefix cache is emptied first: a level never profits from the last one.
# --ignore-eos makes `prefix` answers reach their full length; `random` sets it by itself.
bench out model payload c:
    #!/usr/bin/env bash
    set -euo pipefail
    curl -sf -X POST localhost:8000/reset_prefix_cache && echo
    start=$(date +%s)
    vllm bench serve --model {{model}} --max-concurrency {{c}} --num-prompts {{c}}0 \
      --seed 42 --temperature 0 --goodput ttft:1000 tpot:50 --percentile-metrics ttft,tpot,itl,e2el \
      --metric-percentiles 50,95,99 --save-result --result-dir {{out}} \
      --result-filename {{payload}}-c{{c}}.json {{ if payload == "wildchat" { "--dataset-name custom --dataset-path out-wildchat.jsonl --custom-output-len 1024" } else if payload == "prefix" { "--dataset-name prefix_repetition --prefix-repetition-num-prefixes 5 --prefix-repetition-prefix-len 1536 --prefix-repetition-suffix-len 256 --prefix-repetition-output-len 128 --ignore-eos" } else if payload == "prefill" { "--dataset-name random --random-input-len 2000 --random-output-len 100" } else { "--dataset-name random --random-input-len 200 --random-output-len 1000" } }}
    echo "{\"file\": \"{{payload}}-c{{c}}\", \"start\": $start, \"end\": $(date +%s)}" >> {{out}}/levels.jsonl
