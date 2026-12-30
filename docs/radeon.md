# Radeon 8060S tuning history

For comparisons with the RTX 3090 Ti and Arc A770, use the [shared DFlash benchmarks](../README.md#parallel-dflash-requests). The cross-GPU tables use linear verification.

## Launcher settings on the 11-prompt suite

Both verifier runs used commit `e4a35b0` with G64 v1 and the [production scheduler benchmark](../tools/DraftProbe/README.md#production-scheduler-benchmark) with the same prompt order, output budgets, warmup and three passes. Prompt lookup and prefix caching were disabled. All 99 output sequences in the tree run matched the corresponding linear run, including the target-only controls. Rates are pooled generation tokens/sec.

| Verification | Target only | Adaptive 7–15 | Fixed 15 |
|---|---:|---:|---:|
| [Linear](../benchmarks/dflash-suite-radeon-8060s.jsonl) | 25.9 | 52.4 | 52.8 |
| [Tree](../benchmarks/radeon-8060s-tree-suite.jsonl) | 25.7 | 56.6 | 61.6 |

The launcher keeps width 15 because it was fastest here. Run `./puli-fast --interactive --prefix --lookahead 0` to enable adaptive tree verification. When the width changes, the GPU returns scores only for the requested depths. The verifier ignores any remaining scores from the previous step.

To reproduce the tree run, set the variables from the production scheduler benchmark and run these commands from the repository root.

```sh
PULI_TREE=1 dotnet "$probe" suite "$model" vulkan 0 "$draft" > "$out/tree.jsonl"
python3 tools/DraftProbe/suite_summary.py "$out/tree.jsonl"
```

## Prefix and target-only trials

The [cold prefix checks](../benchmarks/prefix-miss-radeon-8060s-linux-x64.csv) compare `cb28071` with `ced8e46`. Median time to the first token across five misses fell from 467 to 434 ms with DFlash and rose from 417 to 429 ms with the target alone. All output IDs matched.

The [target-only trials](../benchmarks/target-parallel-linux-x64.csv) used a warmed prefix and 48 output tokens per request. Median wall throughput across two runs fell from 134.1 to 129.7 tokens/sec at eight requests and from 273.3 to 267.6 at sixteen.

The scale conversion check repeated the [target-only command](../tools/DraftProbe/README.md#target-only-attention-comparison) with the same `ced8e46` runtime and changed only `rdna18.spv`. The [alternating runs](../benchmarks/radeon-8060s-scales.csv) used the new upload-time conversion, the `cb28071` shader twice, then upload-time conversion again, with two measured runs per launch. Median throughput favored upload-time conversion at eight requests (125.9 vs 124.3 tokens/sec) and sixteen (261.4 vs 259.4). These small differences do not explain the slowdown between full builds.

## Earlier eight-prompt scheduler tests

These earlier experiments used shorter outputs and a different prompt mix to track changes between Radeon builds.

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
