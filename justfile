# vLLM lab: `just` lists the recipes. Each piece is a folder of settings
# (serve.args, lab.env); the recipes are the same for every piece.
# A piece that compares several servers adds a `variants` file, one server per line.
# Setup (README): copy .env.example to .env and set LAB_BUCKET.

set dotenv-load

image := "vllm/vllm-openai:v0.35.0"  # pinned for the whole series
ref := env("LAB_REF", "main")  # branch of the lab the job runs, to try a change before merging it
repo := "https://codeload.github.com/scombat/vllm-lab/tar.gz/refs/heads/" + ref
bucket := env("LAB_BUCKET", "")  # your Hugging Face bucket for the results
timeout := env("LAB_TIMEOUT", "4h")  # a job is stopped (and no longer paid) after this
mount := env("LAB_MOUNT", "/results")  # where the job sees the bucket

# Launch a piece on a Hugging Face A10G (paid, ~1 $/h, stops at the timeout).
run lab *env:
    @test -n "{{bucket}}" || { echo "Set LAB_BUCKET in .env (see README)"; exit 1; }
    hf jobs run --flavor a10g-small --timeout {{timeout}} --secrets HF_TOKEN \
      -v hf://buckets/{{bucket}}:{{mount}} {{env}} {{image}} \
      bash -c "pip install -q rust-just datasets && curl -sL {{repo}} | tar xz \
      && cd vllm-lab-* && if [ -f {{lab}}/variants ]; then just sweep {{lab}}; else just job {{lab}}; fi"

# A short run to check the whole chain: one payload, three levels (~10 min), or a few variants.
smoke lab:
    if [ -f {{lab}}/variants ]; then just run {{lab}} -e SMOKE=1; \
      else just run {{lab}} -e PAYLOADS=prefill -e "'CONCURRENCY=1 4 16'"; fi

# Copy the runs of a piece from the bucket to results/raw/ (not committed).
fetch lab:
    hf buckets sync hf://buckets/{{bucket}}/{{lab}} results/raw/{{lab}}

# Table and charts from some runs of a piece (later runs win), into results/<piece>/.
# e.g. just results 02-inference-limits 20261213-1145 20261213-2030
results lab +runs:
    #!/usr/bin/env bash
    set -euo pipefail
    runs=$(for r in {{runs}}; do echo results/raw/{{lab}}/$r; done)
    mkdir -p results/{{lab}}
    if [ -f {{lab}}/variants ]; then report=scheduling charts=timeline; else report=report charts=plot; fi
    python3 common/$report.py $runs > results/{{lab}}/summary.md
    uv run -q --with matplotlib python3 common/$charts.py results/{{lab}} $runs

# One payload of several runs on the same chart, into results/<lab>/compare-<payload>.svg.
# e.g. just compare 03-memory prefix "off=03-memory-baseline/20270101-0130" "on=03-memory/20270101-0134"
[positional-arguments]
compare lab payload +runs:
    #!/usr/bin/env bash
    set -euo pipefail
    runs=()
    for r in "${@:3}"; do runs+=("${r%%=*}=results/raw/${r#*=}"); done
    uv run -q --with matplotlib python3 common/compare.py "results/$1/compare-$2.svg" "$2" "${runs[@]}"

# The whole `sweep` of a piece on this machine, against a fake vLLM: no GPU, nothing paid.
test lab="04-scheduling":
    tests/run.sh {{lab}}

# Inside the job: start vLLM and the probe, replay every payload at every
# level, write the report; everything lands in the bucket.
job lab:
    #!/usr/bin/env bash
    set -euo pipefail
    source {{lab}}/lab.env
    out={{mount}}/{{lab}}/$(date -u +%Y%m%d-%H%M) && mkdir -p "$out"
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

# Inside the job, for a piece with a `variants` file: one server after the other.
# A variant that fails is reported at the end and does not stop the next ones.
# The folder carries $ONLY: jobs started in the same minute do not share one.
sweep lab:
    #!/usr/bin/env bash
    set -euo pipefail
    source {{lab}}/lab.env
    out={{mount}}/{{lab}}/$(date -u +%Y%m%d-%H%M)-$(echo $ONLY | tr " " _) && mkdir -p "$out"
    cp {{lab}}/* "$out"
    python3 common/workloads.py out-wildchat.jsonl Qwen/Qwen3-8B 1000
    failed=""
    for name in $(grep -v '^#' {{lab}}/variants | cut -d'|' -f1); do
      for prefix in $ONLY; do
        if [[ "$name" == "$prefix"* ]]; then
          just variant {{lab}} "$out" "$name" || failed="$failed $name"
          break
        fi
      done
    done
    python3 common/scheduling.py "$out" > "$out/summary.md"
    cat "$out/summary.md"
    [ -z "$failed" ] || { echo "Failed:$failed"; exit 1; }

# One variant: start its server, play its steps, stop it and wait for the GPU memory to be free.
variant lab out name:
    #!/usr/bin/env bash
    set -euo pipefail
    source {{lab}}/lab.env
    IFS='|' read -r _ model steps flags <<< "$(grep '^{{name}}|' {{lab}}/variants)"
    out={{out}}/{{name}} && mkdir -p "$out"
    echo "== {{name}}: $steps"
    export VLLM_SERVER_DEV_MODE=1  # opens /reset_prefix_cache; the port never leaves the job
    vllm serve "$model" $(cat {{lab}}/serve.args) $flags > "$out/server.log" 2>&1 &
    server=$! probe=""
    stop() {
      kill $probe $server 2>/dev/null || true
      for _ in $(seq 60); do
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
        if ! kill -0 $server 2>/dev/null && [ "$used" -lt 1000 ]; then return; fi
        sleep 1
      done
      echo "{{name}}: the server still holds the GPU after 60 s" && kill -9 $server 2>/dev/null || true
    }
    trap stop EXIT
    until curl -sf localhost:8000/health > /dev/null; do
      kill -0 $server 2>/dev/null || { tail -40 "$out/server.log"; exit 1; }
      sleep 2
    done
    PROBE_EVERY=2 python3 common/probe.py "$out/probe.jsonl" &
    probe=$!
    for step in $steps; do
      case $step in
        decode)
          just bench "$out" "$model" decode 8 1 -warmup
          for r in $(seq $REPEATS); do
            for c in $CONCURRENCY; do
              just bench "$out" "$model" decode $c $((c == 1 ? 2 : 1)) -r$r
            done
          done ;;
        chat) just chat "$out" "$model" $CHATS 0 ;;
        mixed) just chat "$out" "$model" $CHATS $LONGS ;;
        *) python3 common/interference.py "$out/interference.jsonl" "$model" ${step%:*} ${WAVES:-${step#*:}} ;;
      esac
    done
    sleep 3  # one more probe sample after the last step

# Conversations, 8 in flight, with `longs` prompts of 2000 tokens arriving beside them at
# 0.3 per second (0: none). Same seed, so same prompts and same arrivals for every variant.
chat out model chats longs:
    #!/usr/bin/env bash
    set -euo pipefail
    curl -sf -X POST localhost:8000/reset_prefix_cache && echo
    start=$(date +%s)
    load() {  # <name of the result> <options of the load>
      vllm bench serve --model {{model}} --seed 42 --temperature 0 --goodput ttft:1000 tpot:50 \
        --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99,99.9 \
        --save-result --save-detailed --result-dir {{out}} --result-filename $1.json "${@:2}"
      echo "{\"file\": \"$1\", \"start\": $start, \"end\": $(date +%s)}" >> {{out}}/levels.jsonl
    }
    name=chat-alone long=""
    if [ {{longs}} -gt 0 ]; then
      name=chat-mixed
      load long-mixed --dataset-name random --random-input-len 2000 --random-output-len 100 \
        --request-rate 0.3 --num-prompts {{longs}} > {{out}}/long-mixed.log 2>&1 &
      long=$!
    fi
    load $name --dataset-name custom --dataset-path out-wildchat.jsonl --custom-output-len 1024 \
      --max-concurrency 8 --num-prompts {{chats}}
    [ -z "$long" ] || wait $long

# One load level: `c` requests in flight, 10 rounds of them by default. Every level replays the
# same seed, so the prefix cache is emptied first: a level never profits from the last one.
# --ignore-eos makes `prefix` answers reach their full length; `random` sets it by itself.
bench out model payload c rounds="10" tag="":
    #!/usr/bin/env bash
    set -euo pipefail
    curl -sf -X POST localhost:8000/reset_prefix_cache && echo
    start=$(date +%s)
    vllm bench serve --model {{model}} --max-concurrency {{c}} --num-prompts $(({{c}} * {{rounds}})) \
      --seed 42 --temperature 0 --goodput ttft:1000 tpot:50 --percentile-metrics ttft,tpot,itl,e2el \
      --metric-percentiles 50,95,99 --save-result --result-dir {{out}} \
      --result-filename {{payload}}{{tag}}-c{{c}}.json {{ if payload == "wildchat" { "--dataset-name custom --dataset-path out-wildchat.jsonl --custom-output-len 1024" } else if payload == "prefix" { "--dataset-name prefix_repetition --prefix-repetition-num-prefixes 5 --prefix-repetition-prefix-len 1536 --prefix-repetition-suffix-len 256 --prefix-repetition-output-len 128 --ignore-eos" } else if payload == "prefill" { "--dataset-name random --random-input-len 2000 --random-output-len 100" } else { "--dataset-name random --random-input-len 200 --random-output-len 1000" } }}
    echo "{\"file\": \"{{payload}}{{tag}}-c{{c}}\", \"start\": $start, \"end\": $(date +%s)}" >> {{out}}/levels.jsonl
