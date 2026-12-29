# Radeon 8060S tuning history

These measurements use the original G64 drafter. The [current DFlash benchmarks](../README.md#parallel-dflash-requests) use v2.

The original [Radeon suite](../benchmarks/dflash-suite-radeon-8060s.jsonl) and [parallel runs](../benchmarks/dflash-parallel-radeon-8060s.jsonl) remain available. The experiments below use shorter outputs and a separate prompt mix to track changes between Radeon builds.

## Scheduler performance

The launcher enables tree verification on RDNA. The drafter scores alternate continuations and the target checks up to 15 proposed tokens in one pass. Each branch sees only its own history. Only accepted rows enter the continuing sequence. Sampling and concurrent batches use linear verification. Set `PULI_TREE=0` to disable branching.

| Build | Decode tokens/s | Output tokens/s including prefill | Mean time to first token |
|---|---:|---:|---:|
| [Original RDNA build, 4521d03](../benchmarks/radeon-8060s-baseline.jsonl) | 50.42 | 36.91 | 533 ms |
| [Vectorized kernels and tree verification](../benchmarks/radeon-8060s-tree.jsonl) | 60.79 | 42.86 | 503 ms |
| [Taller prompt tiles and grouped attention, 8e7a08f](../benchmarks/radeon-8060s-grouped.jsonl) | 62.45 | 45.95 | 423 ms |

All builds ran the same eight prompts after warmup with 15 proposals, greedy selection, an 80-token budget, no prefix caching and no prompt lookup. The first two rows each report a single run. The last row pools three runs, which ranged from 62.25 to 62.58 decode tokens/s. All 566 emitted token IDs matched the target in each run. Rates exclude model loading. Decode counts tokens after the first per request. First-token times include control tokens that the CLI normally hides.

Reproduce with the current scheduler using the stored target outputs.

```sh
dotnet build tools/DraftProbe -c Release
PULI_TREE=1 dotnet tools/DraftProbe/bin/Release/net11.0/DraftProbe.dll measure \
  "$HOME/LLM/Loyal-Puli-1.5-30B" vulkan 0 \
  "$HOME/LLM/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64" benchmarks/dflash-radeon-8060s.jsonl
```

## Radeon tuning notes

The RDNA path chooses among 80, 128 and 176 row projection tiles for large prompt batches. A wave shares one set of keys and values across 16 query heads. For speculative branches, split attention walks the path mask so sibling tokens remain invisible. The attention kernels use half-precision matrix inputs and FP32 accumulation. Floating-point rounding can affect close token choices on other prompts.

On this machine, three launches with a warm filesystem cache took 2.03–2.04 seconds to load both models. Vulkan loading on systems with at least eight logical processors uses an extra 160 MiB host buffer during layer packing. All checkpoint digest checks remain enabled.

For a longer context check, the following prompt has 2,358 input tokens with the local chat template. Run with both tree settings to compare the raw output. Both settings produced identical output ending in `apricot`. With tree verification and Vulkan validation enabled, time to first token fell from 7.38 seconds to 5.26 seconds in a single before-and-after check.

```sh
for tree in 0 1; do
  python3 -c 'print("The password is apricot. " + "Lorem ipsum dolor sit amet. "*365 + "What is the password? Reply with one word.")' |
    PULI_TREE=$tree ./puli-fast - --max 88 --raw
done
```

## Initial linear draft width comparison

| Proposals | Pooled decode tokens/s | Same token IDs as target |
|---:|---:|---:|
| Target only | 24.87 | — |
| 7 | 46.46 | 8/8 |
| 11 | 48.31 | 8/8 |
| 15 | 50.38 | 8/8 |

These [paired measurements](../benchmarks/dflash-radeon-8060s.jsonl) use one warmed run per prompt and width, greedy decoding and an 80-token limit. Rates exclude model loading and prompt prefill. The probe bypasses the scheduler and history lookup. Reproduce with the .NET SDK on PATH and `DOTNET_ROOT` set for a user-local SDK.

```sh
dotnet build tools/DraftProbe -c Release
python3 tools/DraftProbe/probe.py --backend vulkan \
  --draft "$HOME/LLM/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64" \
  --limit 80 --lengths 7 11 15 | python3 tools/DraftProbe/summary.py
```
