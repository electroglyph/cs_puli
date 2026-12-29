# Puli

Puli runs Loyal-Puli-1.5-30B on CUDA and Vulkan. The C# engine uses gigatoken_cs for tokenization and continuously batches requests on a single GPU.

## Radeon 8060S on Linux

With the two checkpoints in `~/LLM`, build once and use the streaming chat launcher.

```sh
./build.sh -DPULI_CUDA=OFF
./puli-fast 'Why does ice float?'
```

For repeated requests, run `./puli-fast` without arguments. Enter one independent prompt per line and use `/quit` to exit. Both models stay in memory. The engine reuses matching prompt prefixes and starts each answer with a fresh conversation. To set a custom budget in this mode, use `./puli-fast --interactive --prefix --max 1024`.

The launcher runs `./puli chat` with Vulkan, the stream profile, the INT4 G64 drafter and `--lookahead 15`. Set `PULI_MODEL` and `PULI_DRAFT` to change the paths. For target-only chat, use `./puli chat 'Why does ice float?' --profile stream`. A Vulkan-only CLI build selects Vulkan by default.

On the Ryzen AI Max+ PRO 395 with Mesa RADV 26.3.3, startup should print `Register matrix path 18` and `Native Vulkan DFlash-2 INT4 G64, matrix tile 16`. The runtime checks the GPU's wave32 matrix layout before enabling the RDNA shaders. This path needs no Python worker.

### Scheduler performance

The launcher enables tree verification on RDNA. The drafter scores alternate continuations and the target checks up to 15 proposed tokens in one pass. Each branch sees only its own history. Only accepted rows enter the continuing sequence. Sampling and concurrent batches use linear verification. Set `PULI_TREE=0` to disable branching.

| Build | Decode tokens/s | Output tokens/s including prefill | Mean time to first token |
|---|---:|---:|---:|
| [Original RDNA build, 4521d03](benchmarks/radeon-8060s-baseline.jsonl) | 50.42 | 36.91 | 533 ms |
| [Vectorized kernels and tree verification](benchmarks/radeon-8060s-tree.jsonl) | 60.79 | 42.86 | 503 ms |
| [Taller prompt tiles and grouped attention, 8e7a08f](benchmarks/radeon-8060s-grouped.jsonl) | 62.45 | 45.95 | 423 ms |

All builds ran the same eight prompts after warmup with 15 proposals, greedy selection, an 80-token budget, no prefix caching and no prompt lookup. The first two rows each report a single run. The last row pools three runs, which ranged from 62.25 to 62.58 decode tokens/s. All 566 emitted token IDs matched the target in each run. Rates exclude model loading. Decode counts tokens after the first per request. First-token times include control tokens that the CLI normally hides.

Reproduce with the current scheduler using the stored target outputs.

```sh
dotnet build tools/DraftProbe -c Release
PULI_TREE=1 dotnet tools/DraftProbe/bin/Release/net11.0/DraftProbe.dll measure \
  "$HOME/LLM/Loyal-Puli-1.5-30B" vulkan 0 \
  "$HOME/LLM/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64" benchmarks/dflash-radeon-8060s.jsonl
```

### Radeon tuning notes

The RDNA path chooses among 80, 128 and 176 row projection tiles for large prompt batches. A wave shares one set of keys and values across 16 query heads. For speculative branches, split attention walks the path mask so sibling tokens remain invisible. The attention kernels use half-precision matrix inputs and FP32 accumulation. Floating-point rounding can affect close token choices on other prompts.

On this machine, three launches with a warm filesystem cache took 2.03–2.04 seconds to load both models. Vulkan loading on systems with at least eight logical processors uses an extra 160 MiB host buffer during layer packing. All checkpoint digest checks remain enabled.

For a longer context check, the following prompt has 2,358 input tokens with the local chat template. Run with both tree settings to compare the raw output. Both settings produced identical output ending in `apricot`. With tree verification and Vulkan validation enabled, time to first token fell from 7.38 seconds to 5.26 seconds in a single before-and-after check.

```sh
for tree in 0 1; do
  python3 -c 'print("The password is apricot. " + "Lorem ipsum dolor sit amet. "*365 + "What is the password? Reply with one word.")' |
    PULI_TREE=$tree ./puli-fast - --max 88 --raw
done
```

### Initial linear draft width comparison

| Proposals | Pooled decode tokens/s | Same token IDs as target |
|---:|---:|---:|
| Target only | 24.87 | — |
| 7 | 46.46 | 8/8 |
| 11 | 48.31 | 8/8 |
| 15 | 50.38 | 8/8 |

These [paired measurements](benchmarks/dflash-radeon-8060s.jsonl) use one warmed run per prompt and width, greedy decoding and an 80-token limit. Rates exclude model loading and prompt prefill. The probe bypasses the scheduler and history lookup. Reproduce with the .NET SDK on PATH and `DOTNET_ROOT` set for a user-local SDK.

```sh
dotnet build tools/DraftProbe -c Release
python3 tools/DraftProbe/probe.py --backend vulkan \
  --draft "$HOME/LLM/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64" \
  --limit 80 --lengths 7 11 15 | python3 tools/DraftProbe/summary.py
```

## Parallel DFlash requests

All rates are **tokens/sec**. Each burst runs concurrent requests on one GPU. The workload mixes eight prompts covering code, prose, math, copying and structured extraction. Every concurrency level uses the same prompt mix, with greedy decoding, default DFlash settings, prompt lookup disabled and no prefix reuse.

| GPU | Requests | Prefill | Generation, total | Generation, per request | Output including prefill |
|---|---:|---:|---:|---:|---:|
| RTX 3090 Ti CUDA | 1 | 1,471.1 | 170.3 | 162.3 | 142.3 |
| RTX 3090 Ti CUDA | 2 | 1,561.7 | 233.5 | 143.7 | 185.7 |
| RTX 3090 Ti CUDA | 4 | 1,563.3 | 351.8 | 105.9 | 258.6 |
| RTX 3090 Ti CUDA | 8 | 1,598.0 | 462.5 | 66.1 | 317.8 |
| RTX 3090 Ti Vulkan | 1 | 1,439.0 | 148.7 | 152.3 | 126.6 |
| RTX 3090 Ti Vulkan | 2 | 1,595.8 | 235.0 | 147.7 | 187.5 |
| RTX 3090 Ti Vulkan | 4 | 1,569.3 | 366.1 | 118.0 | 270.9 |
| RTX 3090 Ti Vulkan | 8 | 1,633.8 | 527.6 | 76.1 | 347.9 |
| Arc A770 Vulkan | 1 | 617.9 | 85.5 | 87.3 | 69.1 |
| Arc A770 Vulkan | 2 | 648.3 | 122.8 | 77.7 | 92.6 |
| Arc A770 Vulkan | 4 | 656.9 | 194.3 | 60.8 | 130.9 |
| Arc A770 Vulkan | 8 | 672.0 | 268.9 | 40.5 | 163.5 |

Effective prefill runs until every request has its first token. Aggregate generation counts subsequent tokens from the earliest first token to the last completion. Those intervals can overlap. Per-request generation uses each request’s own decode time. The last column covers the entire burst. Rates are medians across three passes after warmup.

At 16 active requests the scheduler uses the full verification budget for target tokens. The drafter supplied no proposals in those bursts. The [full sweep](benchmarks/dflash-parallel-linux-x64.csv) includes that limit and the [benchmark guide](tools/DraftProbe/README.md#parallel-requests) explains how to reproduce it.

## Single-request DFlash generation by prompt

Generation in **tokens/sec** with the [Puli DFlash-2 INT4 G64 drafter](https://huggingface.co/electroglyph/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64). Each cell shows **default / wide** generation rates. The default proposes up to 6 tokens on CUDA and 7 on Vulkan. Wide proposes up to 15 on both. The suite disables prompt lookup so all proposals come from the assistant.

| Prompt | RTX 3090 Ti CUDA | RTX 3090 Ti Vulkan | Arc A770 Vulkan |
|---|---:|---:|---:|
| Single JSON object | 307.2 / 369.1 | 310.5 / 418.5 | 179.8 / 213.4 |
| Records to JSON | 302.3 / 341.6 | 274.4 / 388.1 | 163.4 / 194.2 |
| Repeated text | 312.9 / 430.6 | 300.3 / 485.1 | 179.3 / 245.0 |
| Translation | 243.6 / 205.3 | 214.1 / 261.2 | 127.3 / 133.2 |
| Math | 229.6 / 210.5 | 190.3 / 227.7 | 112.7 / 114.9 |
| Factual answer | 201.6 / 186.6 | 175.4 / 250.9 | 102.8 / 125.6 |
| Python | 174.4 / 154.1 | 160.1 / 171.6 | 94.6 / 87.5 |
| SQL | 181.5 / 159.3 | 166.5 / 173.1 | 98.0 / 87.4 |
| Explanation | 129.3 / 95.4 | 110.6 / 108.1 | 66.1 / 54.3 |
| Description | 114.2 / 86.5 | 97.8 / 98.2 | 58.2 / 49.9 |
| Story | 107.0 / 86.7 | 93.3 / 97.6 | 55.5 / 49.1 |
| **Pooled generation** | 176.2 / 152.3 | 155.9 / 172.4 | 92.4 / 86.8 |

Measured on Linux on December 29, 2026 with one active request, greedy streaming, and prefix caching off. Each task shows the median of three runs after warmup. The pooled rate divides all tokens after the first in each response by their total generation time, including drafting and verification. Every drafted run matched the target-only output token for token.

[Prompts and methodology](tools/DraftProbe/README.md#production-scheduler-benchmark) · [Timings, acceptance and output checks](benchmarks/dflash-suite-linux-x64.csv)

## DFlash prefill

Effective prefill in **tokens/sec** for a lighthouse story request with and without added filler. Each rate is the median of three runs after warmup. The calculation divides the full prompt length by time to the first generated token, including scheduling and first-token selection. The model was already loaded and prefix caching was off.

| Prompt tokens | RTX 3090 Ti CUDA | RTX 3090 Ti Vulkan | Arc A770 Vulkan |
|---:|---:|---:|---:|
| 159 | 1,727.9 | 1,811.8 | 678.3 |
| 2,263 | 1,849.3 | 1,914.7 | 674.0 |

[Reproduce prefill](docs/runtime.md#reproduce-the-benchmarks) · [Run timings](benchmarks/draft-prefill-generation-linux-x64.csv) · [CLI logs](benchmarks/draft-verification-linux-x64.txt)

## Build and run

Install the .NET SDK specified by [global.json](global.json), CMake, a C++ compiler and the GPU toolkits for your backends. Run `./build.sh` on Linux or `./build.ps1` on Windows. See the [build instructions](docs/runtime.md#build-from-source) for single-backend builds and deployment.

The default model directory is `$HOME/LLM/Loyal-Puli-1.5-30B`. Set `PULI_MODEL` to override it. Point `draft` at the unpacked assistant checkpoint.

```sh
draft="$HOME/LLM/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64"
./puli verify
./puli chat 'Why does ice float?' --backend cuda --draft "$draft" --profile model
./puli chat 'Why does ice float?' --backend vulkan --draft "$draft" --profile stream
```

CUDA uses a Python worker with PyTorch, NumPy and safetensors. Set `PULI_PYTHON` to select the interpreter. Supported Vulkan devices run the drafter natively. Leave `PULI_DRAFT_DEVICE` unset for automatic selection.

Use `--profile model` for model-card sampling or `--profile stream` for greedy streaming. The default chat profile buffers the answer while it checks for repetition. Puli verifies draft proposals and controls token selection in every profile.

See the [runtime reference](docs/runtime.md) for the C# API, parallel requests, cache sizing, decoding profiles and verification tests.
