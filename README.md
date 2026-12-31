# Puli

Puli runs Loyal-Puli-1.5-30B on CUDA and Vulkan. The C# engine uses gigatoken_cs for tokenization and continuously batches requests on a single GPU.

## Packages

The [publish workflow](.github/workflows/publish.yml) builds one [`cs_puli` NuGet package](docs/nuget.md) for Linux and Windows x64. Each [workflow run](https://github.com/electroglyph/cs_puli/actions/workflows/publish.yml) also produces self-contained CLI archives named `puli-linux-x64` and `puli-win-x64`. Extract the archive and keep all files together. Supply the model directory with `--model`. GPU drivers and model weights are separate.

See [publishing](docs/publishing.md) for the release procedure and package checks.

## DFlash throughput

All rates are **tokens/sec** with the [G64 v1 drafter](https://huggingface.co/electroglyph/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64/tree/754662d2bdbd0ae561fa8602b3f3b250dbbffee8) running natively on the target GPU. Runs use greedy decoding, adaptive proposal widths and linear verification.

| GPU | Prefill, 159 tokens | Prefill, 2,263 tokens | Generation, 1 request | Generation, 8 requests total |
|---|---:|---:|---:|---:|
| RTX 3090 Ti CUDA | 1,716.5 | 1,922.5 | 208.2 | 585.4 |
| RTX 3090 Ti Vulkan | 1,808.3 | 1,880.9 | 168.0 | 508.0 |
| Arc A770 Vulkan | 697.3 | 677.7 | 94.3 | 238.3 |
| Radeon 8060S Vulkan | 424.5 | 445.1 | 52.4 | 155.7 |

**Prefill** divides prompt length by time to first token, including scheduling and first-token selection. The two columns show medians for short and long versions of the same lighthouse story prompt. The model was warm and prefix caching was off.

**Generation** counts tokens after the first, including time spent drafting and verifying. The single-request rate pools the [eleven prompts below](#single-request-dflash-generation-by-prompt). The eight-request rate combines all requests in the [eight-prompt parallel test](#parallel-dflash-requests). Use the parallel table to compare concurrency levels on the same workload.

The RTX 3090 Ti and Arc A770 ran on Linux at commit `a2035f1` on December 29, 2026. The [Radeon 8060S](docs/radeon.md) ran on a separate Linux host at `e4a35b0` with CLI 1.0.2 and Mesa RADV 26.3.3. Its [optional tree verifier](#radeon-8060s-on-linux) was disabled for these tables.

[Reproduce the benchmarks](#reproduce-these-benchmarks) · [Run environments](benchmarks/dflash-environments.json) · [Prefill timings](benchmarks/draft-prefill-generation-linux-x64.csv) · [CLI logs](benchmarks/draft-verification-linux-x64.txt)

## Parallel DFlash requests

All rates are **tokens/sec**. Each burst runs concurrent requests on one GPU. The workload mixes eight prompts covering code, prose, math, copying and structured extraction. Every concurrency level uses the same prompt mix, with greedy decoding, prompt lookup disabled and no prefix reuse. Adaptive widening applies only while one request is active.

| GPU | Requests | Prefill | Generation, total | Generation, per request | Output including prefill |
|---|---:|---:|---:|---:|---:|
| RTX 3090 Ti CUDA | 1 | 1,522.6 | 194.1 | 191.0 | 159.3 |
| RTX 3090 Ti CUDA | 2 | 1,627.4 | 275.0 | 167.9 | 212.9 |
| RTX 3090 Ti CUDA | 4 | 1,671.8 | 432.7 | 135.7 | 306.4 |
| RTX 3090 Ti CUDA | 8 | 1,692.0 | 585.4 | 86.7 | 377.7 |
| RTX 3090 Ti Vulkan | 1 | 1,453.2 | 158.4 | 158.1 | 133.7 |
| RTX 3090 Ti Vulkan | 2 | 1,575.4 | 235.7 | 147.6 | 187.7 |
| RTX 3090 Ti Vulkan | 4 | 1,577.2 | 375.8 | 118.0 | 271.5 |
| RTX 3090 Ti Vulkan | 8 | 1,612.2 | 508.0 | 76.3 | 339.7 |
| Arc A770 Vulkan | 1 | 643.6 | 91.5 | 91.6 | 73.5 |
| Arc A770 Vulkan | 2 | 668.1 | 127.9 | 80.0 | 96.0 |
| Arc A770 Vulkan | 4 | 666.6 | 195.2 | 60.6 | 132.9 |
| Arc A770 Vulkan | 8 | 672.2 | 238.3 | 38.8 | 164.7 |
| Radeon 8060S Vulkan | 1 | 321.0 | 47.4 | 47.3 | 37.8 |
| Radeon 8060S Vulkan | 2 | 349.4 | 71.8 | 45.4 | 53.2 |
| Radeon 8060S Vulkan | 4 | 360.4 | 116.4 | 36.7 | 76.4 |
| Radeon 8060S Vulkan | 8 | 374.9 | 155.7 | 24.0 | 93.8 |

Effective prefill runs until every request has its first token. Aggregate generation counts subsequent tokens from the earliest first token to the last completion. Those intervals can overlap. Per-request generation uses each request’s own decode time. The last column covers the entire burst. Rates are medians across three passes after warmup.

At 16 active requests the scheduler uses the full verification budget for target tokens. The drafter supplied no proposals in those bursts. The [full sweep](benchmarks/dflash-parallel-linux-x64.csv) includes that limit and the [benchmark guide](tools/DraftProbe/README.md#parallel-requests) explains how to reproduce it.

## Single-request DFlash generation by prompt

Generation in **tokens/sec**. Each cell shows **default / wide** generation rates. The default starts at 6 proposals on CUDA and 7 on Vulkan. It widens to 15 after a step accepts at least 6 proposals, then shrinks again after a shorter match. Wide uses an explicit limit of 15. Both widths use linear verification. The suite disables prompt lookup so all proposals come from the assistant.

| Prompt | RTX 3090 Ti CUDA | RTX 3090 Ti Vulkan | Arc A770 Vulkan | Radeon 8060S Vulkan |
|---|---:|---:|---:|---:|
| Single JSON object | 420.4 / 478.3 | 417.1 / 423.1 | 222.1 / 214.8 | 130.4 / 129.8 |
| Records to JSON | 409.0 / 435.9 | 376.6 / 389.3 | 205.9 / 196.2 | 121.3 / 119.8 |
| Repeated text | 534.7 / 552.2 | 472.8 / 490.3 | 256.8 / 246.7 | 151.0 / 150.1 |
| Translation | 324.7 / 296.1 | 227.4 / 264.4 | 129.8 / 133.5 | 72.4 / 80.4 |
| Math | 255.1 / 257.4 | 202.1 / 230.2 | 115.9 / 115.4 | 63.5 / 70.1 |
| Factual answer | 218.2 / 281.0 | 196.2 / 248.9 | 112.8 / 126.9 | 61.3 / 76.4 |
| Python | 210.4 / 193.7 | 169.9 / 175.1 | 99.0 / 87.9 | 52.8 / 53.5 |
| SQL | 214.6 / 194.4 | 174.4 / 174.1 | 101.1 / 88.0 | 54.6 / 53.5 |
| Explanation | 142.7 / 121.6 | 110.9 / 109.4 | 65.4 / 54.8 | 34.4 / 33.1 |
| Description | 128.7 / 111.4 | 100.1 / 100.0 | 58.9 / 50.3 | 31.1 / 29.3 |
| Story | 118.6 / 109.6 | 93.7 / 98.1 | 55.0 / 49.5 | 29.1 / 29.8 |
| **Pooled generation** | 208.2 / 194.3 | 168.0 / 174.2 | 94.3 / 87.7 | 52.4 / 52.8 |

These tests use one active request, greedy streaming and no prefix caching. Each task shows the median of three runs after warmup. The pooled rate divides all tokens after the first in each response by their total generation time, including drafting and verification. Every drafted run in the single-request suite matched the target-only output token for token. The pooled Arc A770 rate includes a slower second adaptive story run. See the [raw timings](benchmarks/dflash-suite-vulkan0.jsonl).

[Prompts and methodology](tools/DraftProbe/README.md#production-scheduler-benchmark) · [Timings, acceptance and output checks](benchmarks/dflash-suite-linux-x64.csv)

## Reproduce these benchmarks

With a structurally compatible [target](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B) and [G64 assistant](https://huggingface.co/electroglyph/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64/tree/754662d2bdbd0ae561fa8602b3f3b250dbbffee8) in the default directories, run from the repository root. Choose the command for your backend and set the device index for your GPU.

```sh
python3 tools/DraftProbe/benchmark.py --build --backend cuda --device 0
python3 tools/DraftProbe/benchmark.py --build --backend vulkan --device 0
```

The runner saves a report, raw measurements and hardware details under `artifacts/benchmarks/`. See the [setup and comparison guide](tools/DraftProbe/README.md#reproduce-the-readme-on-your-gpu) for downloads, custom model paths, Windows and comparisons across machines.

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

The launcher runs `./puli chat` with Vulkan, the stream profile, the INT4 G64 drafter and `--lookahead 15`. It looks for G64 v2 first and falls back to G64 v1 when the v2 files are absent. Set `PULI_MODEL` and `PULI_DRAFT` to override the paths. For target-only chat, use `./puli chat 'Why does ice float?' --profile stream`. A Vulkan-only CLI build selects Vulkan by default.

On the Ryzen AI Max+ PRO 395 with Mesa RADV 26.3.3, startup should print `Register matrix path 18` and `Native Vulkan DFlash-2 INT4 G64, matrix tile 16`. The runtime checks the GPU's wave32 matrix layout before enabling the RDNA shaders. This path needs no Python worker.

The launcher enables [tree verification at width 15](docs/radeon.md#launcher-settings-on-the-11-prompt-suite), which averaged **61.6 tokens/sec** on the same eleven prompts with G64 v1. Pass `--lookahead 0` for adaptive tree verification. Set `PULI_TREE=0` to use the linear verifier from the shared tables.
