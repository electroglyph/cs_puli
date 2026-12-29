# Puli

Puli runs Loyal-Puli-1.5-30B on CUDA and Vulkan. The C# engine uses gigatoken_cs for tokenization and continuously batches requests on a single GPU.

The tables below use the same [INT4 G64 drafter](https://huggingface.co/electroglyph/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64) and [benchmark procedure](tools/DraftProbe/README.md#production-scheduler-benchmark) on all GPUs. All GPUs use adaptive drafting by default. See [Radeon setup](#radeon-8060s-on-linux) for the optional tree verifier.

## Reproduce these benchmarks

With the [target](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B) and [pinned G64 v1 assistant](https://huggingface.co/electroglyph/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64/tree/754662d2bdbd0ae561fa8602b3f3b250dbbffee8) in the default directories, run the following command from the repository root. Replace `vulkan` with `cuda` for NVIDIA CUDA.

```sh
python3 tools/DraftProbe/benchmark.py --build --backend vulkan --device 0
```

The runner saves a report, raw measurements and hardware details under `artifacts/benchmarks/`. See the [setup and comparison guide](tools/DraftProbe/README.md#reproduce-the-readme-on-your-gpu) for downloads, custom model paths, Windows and comparisons across machines.

The RTX 3090 Ti and Arc A770 results were refreshed on Linux on December 29, 2026. [Run environments](benchmarks/dflash-environments.json) include the GPU drivers and build settings. The Radeon 8060S results come from the [separate Radeon host](docs/radeon.md) and were retained from commit `89f8a80`.

## Parallel DFlash requests

All rates are **tokens/sec**. Each burst runs concurrent requests on one GPU. The workload mixes eight prompts covering code, prose, math, copying and structured extraction. Every concurrency level uses the same prompt mix, with greedy decoding, prompt lookup disabled and no prefix reuse. Adaptive widening applies only while one request is active.

| GPU | Requests | Prefill | Generation, total | Generation, per request | Output including prefill |
|---|---:|---:|---:|---:|---:|
| RTX 3090 Ti CUDA | 1 | 1,521.0 | 194.0 | 190.9 | 159.3 |
| RTX 3090 Ti CUDA | 2 | 1,626.4 | 275.0 | 168.0 | 213.0 |
| RTX 3090 Ti CUDA | 4 | 1,650.0 | 429.0 | 135.7 | 306.0 |
| RTX 3090 Ti CUDA | 8 | 1,695.8 | 585.6 | 86.6 | 377.7 |
| RTX 3090 Ti Vulkan | 1 | 1,454.2 | 157.7 | 157.3 | 133.2 |
| RTX 3090 Ti Vulkan | 2 | 1,593.4 | 233.5 | 146.5 | 186.7 |
| RTX 3090 Ti Vulkan | 4 | 1,560.9 | 369.8 | 113.9 | 272.2 |
| RTX 3090 Ti Vulkan | 8 | 1,608.1 | 504.0 | 75.6 | 336.5 |
| Arc A770 Vulkan | 1 | 640.0 | 91.1 | 91.3 | 73.2 |
| Arc A770 Vulkan | 2 | 664.5 | 126.6 | 79.0 | 95.2 |
| Arc A770 Vulkan | 4 | 638.5 | 188.3 | 59.0 | 129.3 |
| Arc A770 Vulkan | 8 | 659.6 | 264.3 | 37.7 | 160.7 |
| Radeon 8060S Vulkan | 1 | 323.3 | 48.6 | 48.3 | 38.6 |
| Radeon 8060S Vulkan | 2 | 348.8 | 73.1 | 45.9 | 53.5 |
| Radeon 8060S Vulkan | 4 | 363.8 | 117.0 | 36.9 | 76.6 |
| Radeon 8060S Vulkan | 8 | 382.1 | 156.2 | 23.9 | 94.5 |

Effective prefill runs until every request has its first token. Aggregate generation counts subsequent tokens from the earliest first token to the last completion. Those intervals can overlap. Per-request generation uses each request’s own decode time. The last column covers the entire burst. Rates are medians across three passes after warmup.

At 16 active requests the scheduler uses the full verification budget for target tokens. The drafter supplied no proposals in those bursts. The [full sweep](benchmarks/dflash-parallel-linux-x64.csv) includes that limit and the [benchmark guide](tools/DraftProbe/README.md#parallel-requests) explains how to reproduce it.

## Single-request DFlash generation by prompt

Generation in **tokens/sec**. Each cell shows **default / wide** generation rates. The default starts at 6 proposals on CUDA and 7 on Vulkan. It widens to 15 after a step accepts at least 6 proposals, then shrinks again after a shorter match. Wide uses an explicit limit of 15. Both widths use linear verification. The suite disables prompt lookup so all proposals come from the assistant.

| Prompt | RTX 3090 Ti CUDA | RTX 3090 Ti Vulkan | Arc A770 Vulkan | Radeon 8060S Vulkan |
|---|---:|---:|---:|---:|
| Single JSON object | 420.1 / 479.5 | 415.9 / 408.6 | 221.5 / 211.8 | 128.7 / 129.3 |
| Records to JSON | 409.2 / 437.6 | 380.3 / 375.2 | 206.2 / 192.0 | 120.7 / 119.2 |
| Repeated text | 536.2 / 552.4 | 476.4 / 476.8 | 257.1 / 247.1 | 150.2 / 149.0 |
| Translation | 324.3 / 296.0 | 232.7 / 252.5 | 130.1 / 130.1 | 72.0 / 79.7 |
| Math | 255.2 / 257.2 | 203.5 / 221.0 | 115.6 / 112.2 | 63.5 / 69.7 |
| Factual answer | 218.1 / 281.5 | 196.5 / 242.2 | 112.9 / 123.7 | 61.2 / 76.3 |
| Python | 210.2 / 194.1 | 170.1 / 168.1 | 98.8 / 87.9 | 52.8 / 53.3 |
| SQL | 214.5 / 194.8 | 175.2 / 169.1 | 101.1 / 86.1 | 54.4 / 53.5 |
| Explanation | 142.7 / 121.7 | 111.3 / 104.9 | 65.3 / 53.1 | 34.4 / 33.0 |
| Description | 128.7 / 111.5 | 100.8 / 96.1 | 59.0 / 48.7 | 31.1 / 29.3 |
| Story | 118.6 / 109.7 | 94.0 / 94.6 | 55.2 / 48.0 | 29.0 / 29.9 |
| **Pooled generation** | 208.2 / 194.6 | 168.3 / 168.0 | 97.2 / 85.9 | 52.3 / 52.7 |

These tests use one active request, greedy streaming and no prefix caching. Each task shows the median of three runs after warmup. The pooled rate divides all tokens after the first in each response by their total generation time, including drafting and verification. Every drafted run in the single-request suite matched the target-only output token for token. The second adaptive RTX Vulkan description run took 3.64 seconds to return its first token. The [suite CSV](benchmarks/dflash-suite-linux-x64.csv) includes this delay in pooled prefill. Generation timing starts after the first token.

[Prompts and methodology](tools/DraftProbe/README.md#production-scheduler-benchmark) · [Timings, acceptance and output checks](benchmarks/dflash-suite-linux-x64.csv)

## DFlash prefill

Effective prefill in **tokens/sec** for a lighthouse story request with and without added filler. Each rate is the median of three runs after warmup. The calculation divides the full prompt length by time to the first generated token, including scheduling and first-token selection. The model was already loaded and prefix caching was off.

| Prompt tokens | RTX 3090 Ti CUDA | RTX 3090 Ti Vulkan | Arc A770 Vulkan | Radeon 8060S Vulkan |
|---:|---:|---:|---:|---:|
| 159 | 1,714.7 | 1,810.9 | 695.7 | 426.9 |
| 2,263 | 1,926.5 | 1,841.4 | 679.4 | 455.3 |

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

CUDA and supported Vulkan devices run the G64 drafter on the target GPU without Python. Leave `PULI_DRAFT_DEVICE` unset and check for `Native CUDA DFlash-2` or `Native Vulkan DFlash-2` at startup. See the [runtime guide](docs/runtime.md#dflash-2-decoding) for fallback requirements and the [CUDA comparison](benchmarks/cuda-draft-worker/README.md) for worker timings.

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
