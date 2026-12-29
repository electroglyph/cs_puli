# Puli

Puli runs Loyal-Puli-1.5-30B on CUDA and Vulkan. The C# engine uses gigatoken_cs for tokenization and continuously batches requests on a single GPU.

## DFlash generation by prompt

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
