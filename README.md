# Puli

Puli runs Loyal-Puli-1.5-30B on CUDA and Vulkan. The C# engine uses gigatoken_cs for tokenization and continuously batches requests on a single GPU.

The tables below use the same [INT4 G64 v2 drafter](https://huggingface.co/electroglyph/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64-v2) and [benchmark procedure](tools/DraftProbe/README.md#production-scheduler-benchmark) on all GPUs. The target checkpoint is unchanged. [Radeon tuning results](docs/radeon.md) used the previous drafter and are tracked separately.

## Parallel DFlash requests

All rates are **tokens/sec**. Each burst runs concurrent requests on one GPU. The workload mixes eight prompts covering code, prose, math, copying and structured extraction. Every concurrency level uses the same prompt mix, with greedy decoding, prompt lookup disabled and no prefix reuse. Adaptive widening applies only while one request is active.

| GPU | Requests | Prefill | Generation, total | Generation, per request | Output including prefill |
|---|---:|---:|---:|---:|---:|
| RTX 3090 Ti CUDA | 1 | 1,476.3 | 172.0 | 169.5 | 143.5 |
| RTX 3090 Ti CUDA | 2 | 1,565.4 | 229.2 | 139.5 | 183.2 |
| RTX 3090 Ti CUDA | 4 | 1,552.9 | 318.3 | 103.7 | 255.8 |
| RTX 3090 Ti CUDA | 8 | 1,603.9 | 453.2 | 65.6 | 313.6 |
| RTX 3090 Ti Vulkan | 1 | 1,152.3 | 154.3 | 156.9 | 125.5 |
| RTX 3090 Ti Vulkan | 2 | 1,228.3 | 226.4 | 145.9 | 172.0 |
| RTX 3090 Ti Vulkan | 4 | 1,155.7 | 363.1 | 114.4 | 243.0 |
| RTX 3090 Ti Vulkan | 8 | 1,614.1 | 496.2 | 74.1 | 333.7 |
| Arc A770 Vulkan | 1 | 640.5 | 89.6 | 91.4 | 72.2 |
| Arc A770 Vulkan | 2 | 660.8 | 123.3 | 78.9 | 93.0 |
| Arc A770 Vulkan | 4 | 648.9 | 173.4 | 59.0 | 130.8 |
| Arc A770 Vulkan | 8 | 677.8 | 269.7 | 38.9 | 164.9 |

Effective prefill runs until every request has its first token. Aggregate generation counts subsequent tokens from the earliest first token to the last completion. Those intervals can overlap. Per-request generation uses each request’s own decode time. The last column covers the entire burst. Rates are medians across three passes after warmup. RTX Vulkan switched to narrower tiles after a [prefill stall](tools/DraftProbe/README.md#parallel-requests) during the sweep.

Of 432 parallel outputs, 431 matched the single-request target token for token. One RTX Vulkan story at two concurrent requests diverged at token 56. The table includes this run.

At 16 active requests the scheduler uses the full verification budget for target tokens. The drafter supplied no proposals in those bursts. The [full sweep](benchmarks/dflash-parallel-linux-x64.csv) includes that limit and the [benchmark guide](tools/DraftProbe/README.md#parallel-requests) explains how to reproduce it.

## Single-request DFlash generation by prompt

Generation in **tokens/sec**. Each cell shows **default / wide** generation rates. The default starts at 6 proposals on CUDA and 7 on Vulkan. It widens to 15 after a step accepts at least 6 proposals, then shrinks again after a shorter match. Wide uses an explicit limit of 15. Both widths use linear verification. The suite disables prompt lookup so all proposals come from the assistant.

| Prompt | RTX 3090 Ti CUDA | RTX 3090 Ti Vulkan | Arc A770 Vulkan |
|---|---:|---:|---:|
| Single JSON object | 336.6 / 368.9 | 424.2 / 430.0 | 221.7 / 215.8 |
| Records to JSON | 354.9 / 369.7 | 393.2 / 418.1 | 206.3 / 211.5 |
| Repeated text | 437.9 / 432.1 | 496.0 / 491.1 | 258.1 / 247.4 |
| Translation | 245.9 / 204.7 | 243.0 / 236.5 | 132.6 / 118.8 |
| Math | 211.5 / 202.8 | 204.2 / 231.6 | 110.4 / 115.9 |
| Factual answer | 188.3 / 201.7 | 170.3 / 230.3 | 92.7 / 116.6 |
| Python | 187.1 / 167.3 | 185.4 / 188.2 | 104.1 / 95.7 |
| SQL | 194.7 / 159.4 | 181.6 / 179.7 | 101.0 / 91.0 |
| Explanation | 128.1 / 100.0 | 114.1 / 111.5 | 64.1 / 55.5 |
| Description | 118.4 / 90.1 | 99.5 / 98.1 | 56.3 / 48.8 |
| Story | 113.0 / 84.9 | 98.1 / 99.1 | 55.3 / 49.8 |
| **Pooled generation** | 185.2 / 155.9 | 171.9 / 175.8 | 95.4 / 88.4 |

Measured on Linux on December 29, 2026 with one active request, greedy streaming, and prefix caching off. Each task shows the median of three runs after warmup. The pooled rate divides all tokens after the first in each response by their total generation time, including drafting and verification. All single-request drafted runs matched the target-only output token for token.

[Prompts and methodology](tools/DraftProbe/README.md#production-scheduler-benchmark) · [Timings, acceptance and output checks](benchmarks/dflash-suite-linux-x64.csv)

## DFlash prefill

Effective prefill in **tokens/sec** for a lighthouse story request with and without added filler. Each rate is the median of three runs after warmup. The calculation divides the full prompt length by time to the first generated token, including scheduling and first-token selection. The model was already loaded and prefix caching was off.

| Prompt tokens | RTX 3090 Ti CUDA | RTX 3090 Ti Vulkan | Arc A770 Vulkan |
|---:|---:|---:|---:|
| 159 | 1,719.7 | 1,818.6 | 660.7 |
| 2,263 | 1,846.1 | 1,862.6 | 684.1 |

[Reproduce prefill](docs/runtime.md#reproduce-the-benchmarks) · [Run timings](benchmarks/draft-prefill-generation-linux-x64.csv) · [CLI logs](benchmarks/draft-verification-linux-x64.txt)

## Build and run

Install the .NET SDK specified by [global.json](global.json), CMake, a C++ compiler and the GPU toolkits for your backends. Run `./build.sh` on Linux or `./build.ps1` on Windows. See the [build instructions](docs/runtime.md#build-from-source) for single-backend builds and deployment.

The default model directory is `$HOME/LLM/Loyal-Puli-1.5-30B`. Set `PULI_MODEL` to override it. Point `draft` at the v2 directory containing `config.json` and `model.safetensors`.

```sh
draft="$HOME/LLM/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64-v2"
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

The launcher runs `./puli chat` with Vulkan, the stream profile, the INT4 G64 v2 drafter and `--lookahead 15`. Set `PULI_MODEL` and `PULI_DRAFT` to change the paths. For target-only chat, use `./puli chat 'Why does ice float?' --profile stream`. A Vulkan-only CLI build selects Vulkan by default.

On the Ryzen AI Max+ PRO 395 with Mesa RADV 26.3.3, startup should print `Register matrix path 18` and `Native Vulkan DFlash-2 INT4 G64, matrix tile 16`. The runtime checks the GPU's wave32 matrix layout before enabling the RDNA shaders. This path needs no Python worker.

The launcher enables tree verification. Set `PULI_TREE=0` for the linear width-15 verifier used in the shared benchmarks. See the [Radeon tuning history](docs/radeon.md) for the separate tree experiments.
