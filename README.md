# vllm-lab

Code of the vLLM lab series published on [stevecombat.fr](https://stevecombat.fr): from a first
vLLM server with its default settings to a production-grade configuration, one optimization at a
time, each one measured.

## How it works

- One folder per piece of the series (`02-inference-limits/`, `03-memory/`, ...), added with the
  piece that uses it.
- GPU runs are ephemeral: Hugging Face Jobs, NVIDIA A10G 24 GB, image `vllm/vllm-openai`.
- The bench runs in the same job as the server, so network latency does not skew the timings.
- Baselines are cumulative: piece 2 measures vLLM with every default optimization that can be
  turned off turned off; each later piece starts from the previous piece's final state.
- Reference models: `Qwen/Qwen2.5-1.5B-Instruct`, then `Qwen/Qwen3-8B` from the memory piece on.
- Workloads: a fixed sample of `allenai/WildChat-1M` (pinned revision and seed, pulled at job
  start, no data in this repository), a prefill-heavy one (~2000 in / 100 out) and a
  decode-heavy one (~200 in / 1000 out).

## Layout

```text
justfile                  # every command: `just` lists them
common/
  workloads.py            # builds the WildChat payload
  probe.py                # samples nvidia-smi and vLLM /metrics during the bench
  report.py               # one Markdown table per payload
02-inference-limits/
  serve.args              # vLLM flags of the piece
  lab.env                 # model, payloads, concurrency levels
```

The diff between two pieces' `serve.args` is exactly the optimization a piece adds.

## Run it yourself

You need a Hugging Face account with Jobs access (paid per minute), the
[`hf` CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) logged in, and
[`just`](https://just.systems).

1. Create a bucket for the results: `hf buckets create vllm-lab-results --private`.
2. Copy `.env.example` to `.env` and set `LAB_BUCKET` to `<your-username>/vllm-lab-results`.
3. Check the chain with a short run (one payload, three levels, about 10 minutes):
   `just smoke 02-inference-limits`.
4. Run a whole piece: `just run 02-inference-limits` (stops at the 2 h timeout at most).

Each run writes to `<bucket>/<piece>/<UTC date>/`: the settings used, the server log, one
`vllm bench serve` result per level, the probe samples and `summary.md`. Copy them back with
`hf buckets sync hf://buckets/<your-username>/vllm-lab-results ./results`.

## License

[MIT](LICENSE), like the code of the blog.
