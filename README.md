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

## Status

Empty for now: the bench comes with piece 2.

## License

[MIT](LICENSE), like the code of the blog.
