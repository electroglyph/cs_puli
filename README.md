# Puli

Puli runs Loyal-Puli-1.5-30B on CUDA and Vulkan. The C# engine uses gigatoken_cs for tokenization and continuously batches requests on a single GPU.

## DFlash prefill and generation

Measured on Linux on December 29, 2026 with the [Puli DFlash-2 INT4 G64 drafter](https://huggingface.co/electroglyph/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64). Both prompts ask for a lighthouse story. The longer prompt adds filler before the request.

| GPU | Backend | Prompt tokens | Prefill (tokens/sec) | DFlash generation (tokens/sec) |
|---|---|---:|---:|---:|
| RTX 3090 Ti | CUDA | 2,263 | 1,849.3 | 95.7 |
| RTX 3090 Ti | Vulkan | 2,263 | 1,914.7 | 88.2 |
| Arc A770 | Vulkan | 2,263 | 674.0 | 44.3 |
| RTX 3090 Ti | CUDA | 159 | 1,727.9 | 105.7 |
| RTX 3090 Ti | Vulkan | 159 | 1,811.8 | 99.6 |
| Arc A770 | Vulkan | 159 | 678.3 | 53.5 |

Each rate is the median of three runs after warmup, with one request at a time, greedy streaming, and prefix caching off. Model loading is excluded.

- **Effective prefill** divides the full prompt token count by seconds to the first generated token. It includes scheduling and first-token selection.
- **Generation** divides the remaining generated tokens by elapsed seconds after the first token. It includes drafting and verification.

The [CLI logs](benchmarks/draft-verification-linux-x64.txt) show accepted DFlash proposals for every benchmark and a separate chat run on each backend. Prompt lookup supplied no proposals.

[Reproduce the benchmarks](docs/runtime.md#reproduce-the-benchmarks) · [Run timings and calculated rates](benchmarks/draft-prefill-generation-linux-x64.csv)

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
