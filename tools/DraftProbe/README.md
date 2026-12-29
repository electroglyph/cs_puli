# DFlash-2 greedy probe

Build the target backend and run from the cs_puli root. Use a Python environment with PyTorch, NumPy and safetensors. The CUDA worker was tested with PyTorch 2.14.0+cu130 on a 3090 Ti. The default assistant is the original BF16 model under `~/LLM`. For the [QAT checkpoint](https://huggingface.co/electroglyph/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64), pass its directory explicitly.

```sh
dotnet build tools/DraftProbe -c Release
draft="$HOME/LLM/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64"
~/.venv/bin/python -B tools/DraftProbe/probe.py --draft "$draft" --limit 256 --lengths 5 6 15 > /tmp/draft.jsonl
python3 tools/DraftProbe/summary.py < /tmp/draft.jsonl
```

Use `--backend vulkan --device 0` or select another device index. The native Vulkan G64 probe only needs standard Python for the launcher and summary. Leave `PULI_DRAFT_DEVICE` unset and check for the native startup message. Use `--prompts 'Write a limerick about a tree.'` for a single comparison. Prompts must fit 512 tokens with the low-strength chat template dated 2026-12-28.

The probe runs separate target-only and speculative passes with a warmup per length. Both use the normal target kernels. The speculative pass uses the same worker as the CLI. It captures layers 1, 13, 25, 37 and 49 and updates the drafter KV cache only with verified rows. Native Vulkan keeps the features, KV and selector on the target GPU and reuses its embedding and vocabulary head. CUDA shares the feature buffer directly with PyTorch. The worker uses grouped INT4 projections for QAT weights and a packed target head for both assistants. It batches candidate selection on the device. The C# verifier returns the accepted prefix plus the correction or bonus from the target.

Decode timing starts after the first generated token and includes the initial draft context projection, transfers, proposals and verification. The summary pools decoded tokens over elapsed time and compares every ID including control tokens and EOS. Proposed counts include unused suffixes near EOS and the output limit. This single-sequence probe bypasses scheduling and packed loop recovery. Use `./puli bench --draft PATH` for the production scheduler.

Use `--reference` with the trusted BF16 checkpoint and CUDA to reproduce the earlier Python loop. Only that mode imports the target directory's `codec.py`, transfers residuals through a pipe and recomputes context projections every step.

## Historical BF16 reference results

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
