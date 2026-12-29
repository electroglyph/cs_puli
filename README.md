# Puli

Puli runs Loyal-Puli-1.5-30B on CUDA and Vulkan. The C# engine uses gigatoken_cs for tokenization and continuously batches requests on a single GPU.

The tables below use the same [INT4 G64 drafter](https://huggingface.co/electroglyph/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64) and [benchmark procedure](tools/DraftProbe/README.md#production-scheduler-benchmark) on all GPUs. All GPUs use adaptive drafting by default. See [Radeon setup](#radeon-8060s-on-linux) for the optional tree verifier.

## Parallel DFlash requests

All rates are **tokens/sec**. Each burst runs concurrent requests on one GPU. The workload mixes eight prompts covering code, prose, math, copying and structured extraction. Every concurrency level uses the same prompt mix, with greedy decoding, prompt lookup disabled and no prefix reuse. Adaptive widening applies only while one request is active.

| GPU | Requests | Prefill | Generation, total | Generation, per request | Output including prefill |
|---|---:|---:|---:|---:|---:|
| RTX 3090 Ti CUDA | 1 | 1,481.1 | 173.0 | 166.2 | 144.3 |
| RTX 3090 Ti CUDA | 2 | 1,571.2 | 235.3 | 144.2 | 187.2 |
| RTX 3090 Ti CUDA | 4 | 1,563.0 | 347.3 | 105.9 | 259.7 |
| RTX 3090 Ti CUDA | 8 | 1,612.8 | 457.0 | 64.8 | 316.0 |
| RTX 3090 Ti Vulkan | 1 | 1,457.5 | 160.6 | 160.3 | 135.4 |
| RTX 3090 Ti Vulkan | 2 | 1,601.4 | 232.7 | 148.9 | 189.4 |
| RTX 3090 Ti Vulkan | 4 | 840.6 | 352.8 | 121.5 | 219.8 |
| RTX 3090 Ti Vulkan | 8 | 1,657.8 | 533.2 | 79.8 | 352.6 |
| Arc A770 Vulkan | 1 | 664.1 | 94.3 | 94.4 | 75.8 |
| Arc A770 Vulkan | 2 | 687.3 | 128.4 | 82.1 | 98.6 |
| Arc A770 Vulkan | 4 | 688.8 | 201.9 | 63.2 | 136.9 |
| Arc A770 Vulkan | 8 | 702.5 | 279.8 | 42.1 | 170.4 |
| Radeon 8060S Vulkan | 1 | 323.3 | 48.6 | 48.3 | 38.6 |
| Radeon 8060S Vulkan | 2 | 348.8 | 73.1 | 45.9 | 53.5 |
| Radeon 8060S Vulkan | 4 | 363.8 | 117.0 | 36.9 | 76.6 |
| Radeon 8060S Vulkan | 8 | 382.1 | 156.2 | 23.9 | 94.5 |

Effective prefill runs until every request has its first token. Aggregate generation counts subsequent tokens from the earliest first token to the last completion. Those intervals can overlap. Per-request generation uses each request’s own decode time. The last column covers the entire burst. Rates are medians across three passes after warmup. Two of the RTX Vulkan passes at four requests had unusually slow first tokens. The table includes both stalls.

At 16 active requests the scheduler uses the full verification budget for target tokens. The drafter supplied no proposals in those bursts. The [full sweep](benchmarks/dflash-parallel-linux-x64.csv) includes that limit and the [benchmark guide](tools/DraftProbe/README.md#parallel-requests) explains how to reproduce it.

## Single-request DFlash generation by prompt

Generation in **tokens/sec**. Each cell shows **default / wide** generation rates. The default starts at 6 proposals on CUDA and 7 on Vulkan. It widens to 15 after a step accepts at least 6 proposals, then shrinks again after a shorter match. Wide uses an explicit limit of 15. Both widths use linear verification. The suite disables prompt lookup so all proposals come from the assistant.

| Prompt | RTX 3090 Ti CUDA | RTX 3090 Ti Vulkan | Arc A770 Vulkan | Radeon 8060S Vulkan |
|---|---:|---:|---:|---:|
| Single JSON object | 337.0 / 368.3 | 433.7 / 425.6 | 229.2 / 221.8 | 128.7 / 129.3 |
| Records to JSON | 333.7 / 341.6 | 392.4 / 390.9 | 211.9 / 201.5 | 120.7 / 119.2 |
| Repeated text | 437.9 / 431.4 | 494.2 / 495.5 | 264.2 / 254.3 | 150.2 / 149.0 |
| Translation | 271.9 / 204.4 | 240.0 / 263.7 | 133.4 / 137.2 | 72.0 / 79.7 |
| Math | 225.7 / 211.1 | 210.3 / 230.3 | 118.7 / 118.2 | 63.5 / 69.7 |
| Factual answer | 212.4 / 186.0 | 204.6 / 255.3 | 115.7 / 130.5 | 61.2 / 76.3 |
| Python | 177.5 / 153.9 | 175.2 / 175.9 | 101.6 / 90.4 | 52.8 / 53.3 |
| SQL | 187.7 / 159.0 | 180.7 / 176.6 | 103.7 / 90.4 | 54.4 / 53.5 |
| Explanation | 128.4 / 96.1 | 115.4 / 109.8 | 67.1 / 56.3 | 34.4 / 33.0 |
| Description | 120.9 / 86.5 | 104.1 / 100.6 | 60.6 / 51.5 | 31.1 / 29.3 |
| Story | 107.6 / 86.8 | 97.2 / 98.7 | 56.6 / 50.6 | 29.0 / 29.9 |
| **Pooled generation** | 184.8 / 152.4 | 174.2 / 175.1 | 99.9 / 90.1 | 52.3 / 52.7 |

Measured on Linux on December 29, 2026 with one active request, greedy streaming, and prefix caching off. Each task shows the median of three runs after warmup. The pooled rate divides all tokens after the first in each response by their total generation time, including drafting and verification. Every drafted run matched the target-only output token for token.

[Prompts and methodology](tools/DraftProbe/README.md#production-scheduler-benchmark) · [Timings, acceptance and output checks](benchmarks/dflash-suite-linux-x64.csv)

## DFlash prefill

Effective prefill in **tokens/sec** for a lighthouse story request with and without added filler. Each rate is the median of three runs after warmup. The calculation divides the full prompt length by time to the first generated token, including scheduling and first-token selection. The model was already loaded and prefix caching was off.

| Prompt tokens | RTX 3090 Ti CUDA | RTX 3090 Ti Vulkan | Arc A770 Vulkan | Radeon 8060S Vulkan |
|---:|---:|---:|---:|---:|
| 159 | 1,721.3 | 1,808.1 | 721.7 | 426.9 |
| 2,263 | 1,847.0 | 1,904.0 | 706.2 | 455.3 |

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

## Radeon 8060S on Linux

With the two checkpoints in `~/LLM`, build once and use the streaming chat launcher.

```sh
./build.sh -DPULI_CUDA=OFF
./puli-fast 'Why does ice float?'
```

For repeated requests, run `./puli-fast` without arguments. Enter one independent prompt per line and use `/quit` to exit. Both models stay in memory. The engine reuses matching prompt prefixes and starts each answer with a fresh conversation. To set a custom budget in this mode, use `./puli-fast --interactive --prefix --max 1024`.

The launcher runs `./puli chat` with Vulkan, the stream profile, the INT4 G64 drafter and `--lookahead 15`. Set `PULI_MODEL` and `PULI_DRAFT` to change the paths. For target-only chat, use `./puli chat 'Why does ice float?' --profile stream`. A Vulkan-only CLI build selects Vulkan by default.

On the Ryzen AI Max+ PRO 395 with Mesa RADV 26.3.3, startup should print `Register matrix path 18` and `Native Vulkan DFlash-2 INT4 G64, matrix tile 16`. The runtime checks the GPU's wave32 matrix layout before enabling the RDNA shaders. This path needs no Python worker.

The launcher enables tree verification at width 15, which reached **62.2 tokens/sec** on the [same 11-prompt suite](docs/radeon.md#launcher-settings-on-the-11-prompt-suite). Pass `--lookahead 0` for adaptive tree verification (57.1 tokens/sec). Set `PULI_TREE=0` to use the linear verifier from the shared tables.
