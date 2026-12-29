# DFlash-2 greedy probe

Run from the cs_puli root after building the native CUDA backend. This optional diagnostic uses .NET 11 and a Python environment with CUDA PyTorch, numpy and safetensors. The tested environment uses PyTorch 2.14.0+cu130 and a 3090 Ti. Keep both checkpoints in ~/LLM or supply --target and --draft to probe.py. Use a trusted target because the script imports its codec.py.

```sh
dotnet build tools/DraftProbe -c Release
~/.venv/bin/python -B tools/DraftProbe/probe.py --limit 128 > /tmp/draft.jsonl
python3 tools/DraftProbe/summary.py < /tmp/draft.jsonl
```

Use `--lengths 15 --prompts 'Write a limerick about a tree.'` to try a single comparison. Use short prompts that fit 512 tokens including the low-strength chat template. For reproducibility the template date is fixed to 2026-12-28.

The resident C# process runs the packed target with a single sequence and a 2048-token cache. It exports post-layer residuals from layers 1, 13, 25, 37 and 49 through a pipe. Python runs the unchanged assistant in BF16, decompressing Puli's token embeddings on demand and its output head once. For each anchor the assistant predicts masked positions using grouped convolutions and a top-16 selector. The C# target evaluates the anchor and all proposals in one pass. Only the matching prefix and the first target correction or bonus are emitted. The next call overwrites rejected positions. Each new prompt starts at position zero.

Timing covers decode after the first token, including IPC, feature transfers, repeated draft context KV projection, candidate selection and verification. Both paths use the same bridge, with feature export disabled for the baseline. The diagnostic uses one attention partition for feature export. The baseline uses the engine's usual partition selection. The summary pools decoded tokens over elapsed time and compares all IDs, including control tokens and EOS. The proposed count includes unused suffixes near EOS or the output limit. Inspect the JSONL for per-prompt performance. One warmup per length precedes the timed runs.

This is a short-context greedy test only. It bypasses the production scheduler and packed repetition policy. The normal CLI, prompt lookup and Vulkan paths remain unchanged.

## Local results

One timed pass per prompt and length, up to 128 generated tokens. All 24 comparisons matched every target ID. The [raw run](../../benchmarks/dflash2-128.jsonl) contains prompts, token IDs, counts and times. Rates below are decode tokens per second.

| Prompt | Baseline | 4 proposals | 8 proposals | 15 proposals |
|---|---:|---:|---:|---:|
| Ice | 85.63 | 119.17 | 114.89 | 141.65 |
| Python | 85.4 | 102.74 | 106.74 | 103.65 |
| JSON | 85.42 | 169.1 | 243.6 | 330.87 |
| Lighthouse | 85.49 | 77.2 | 71.13 | 73.91 |
| Translation | 85.67 | 130.01 | 152.64 | 180.8 |
| SQL | 85.3 | 124.65 | 142.48 | 147.98 |
| Seasons | 85.51 | 83.74 | 85.18 | 79.79 |
| Discount | 85.33 | 128.13 | 151.44 | 157.19 |
| **Pooled** | **85.44** | **104.85** | **109.74** | **112.96** |
