# Puli

Standalone C# 14 / .NET 11 text inference for the Loyal-Puli-1.5-30B `sustain_0006` pack. One engine owns a GPU, a resident copy of the packed weights and a continuously batched request queue. The CUDA and Vulkan implementations use the same model graph. The runtime uses **gigatoken_cs 0.14.1** for tokenization and incremental UTF-8 decoding. Python is used for reference fixtures, the CUDA drafter and the optional [DFlash-2 benchmark](tools/DraftProbe/README.md).

## Run on this machine

The Linux x64 build lives in `artifacts/puli/`. Run from the project root.

```sh
./puli verify
./puli chat 'Why does ice float?'
./puli chat 'Why does ice float?' --backend vulkan --device 0
./puli chat 'Why does ice float?' --profile model --seed 42
./puli chat 'Why does ice float?' --profile stream --max 512
./puli chat 'What is 2 + 2?' --profile model --lookahead 15
./puli bench 'Explain gravity in one sentence.' --parallel 4 --runs 5
./puli --help
```

The default checkpoint is `$HOME/LLM/Loyal-Puli-1.5-30B`. Override with `PULI_MODEL` or `--model PATH`. The loader verifies tensor files against embedded SHA-256 digests. Keep the model directory separate from the application. The original checkpoint licenses and usage policy remain in that directory.

CUDA device 0 here is the GeForce RTX 3090 Ti. Vulkan device 0 is the Intel Arc A770 and Vulkan device 1 is the RTX. Device ordering can change. Check with `nvidia-smi -L` or `vulkaninfo --summary`.

## Decoding profiles

The local model card describes separate packed CLI and serving behaviors. Both stop on IDs 200001 and 200008. Stop IDs are excluded from responses.

| Profile | Selection | Default reasoning | Output |
|---|---|---|---|
| `packed` (default for `chat`) | Greedy with the pack's repetition policy | low | Buffered until the answer passes the checks |
| `model` (default for `generate`) | Temperature 1.0, top-k 64, top-p 0.95 | xhigh for chat | Streaming |
| `stream` (default for `bench`) | Greedy, or specify a positive temperature | low | Streaming |

- `packed` implements the cuts and token bans from the checkpoint's `streaming.py`. A loop must span at least 128 tokens and four periods. A sixth loop or a loop crossing a message boundary triggers one fresh attempt with seed 72431, raw top-32 logits, temperature 0.8 and no nucleus filter. Persistent loops fail without publishing a provisional answer. A repair replays the prompt and retained answer to rebuild KV. Literal repetition requests bypass repairs. Simple counted copy requests can finish early.
- `model` follows `generation_config.json`, the serving section of the model card and the multiplier and tanh soft cap in `config.json`. Streaming samplers first find the top 64 on GPU, then send 64 scores and 64 IDs to C# for temperature and nucleus sampling. The soft cap is monotone. Only 512 bytes per sampled row cross to the host. Greedy batches return one ID per row. Mixed batches preserve per-request selection and RNG state.
- Use `--strength low|medium|high|xhigh` to override the template. Explicit `--temperature` on `chat` selects `stream` unless a profile is given. Zero is greedy. Normal sampling defaults to seed 42. The .NET RNG and GPU rounding can produce different sequences from PyTorch, MLX or vLLM at the same seed.
- `--max` counts all generated tokens, including control tokens. Packed chat uses the remaining configured capacity by default. Model sampling defaults to 4,096 tokens, stream to 512 and bench to 64. A short budget can end before the final answer. `--raw` prints control tokens too. `generate` accepts preformatted input with no automatic BOS. Use `-` for stdin.
- `bench` warms up with one short request, then prints CSV for concurrent bursts. It grows the default slot count to cover `--parallel`, capped at 64. Pass `--slots` to override. Wall time includes scheduling and prompt work. The first generated token may precede visible answer text. Use `--profile model` to measure sampling with the serving defaults.

### Prompt lookup decoding

Use `--lookahead 15` or `EngineOptions(..., Lookahead: 15)` to let an active request propose up to 15 tokens from repeated phrases in its own prompt and verified output. This is useful for copying, structured output and responses that revisit earlier text. No draft model is required. It works with either backend, both token selection paths and optional prefix caching.

The engine checks the proposed sequence with a causal forward pass. It emits only tokens chosen by Puli, stops verification at the first mismatch and rewinds that slot's KV write position. The sampler draws only for positions reached during verification. Subsequent writes replace the rejected suffix. Each slot has a private history index. Short ambiguous matches are skipped.

- The default is `0`. Leave it off for unpredictable text or many concurrent requests. Failed proposals cost extra compute and different batch shapes can change rounding and the continuation, even at a fixed seed.
- The engine limits proposals by available batch rows, concurrent slots, remaining output budget and queue space. It reserves extra vocabulary projection space when enabled. A request can receive several tokens in a burst. Compare wall time or the decode rate reported by `chat --profile stream`, since a single inter-token gap can be nearly zero.
- Read `ProposedTokens` and `AcceptedTokens` on the engine or check the CLI summary. These count speculative work, including any packed attempts subsequently rewound. Prefix reuse instead skips matching prompt work across requests.

## DFlash-2 decoding

Pass a local assistant directory with `--draft` or `EngineOptions(..., DraftPath: path)`. The worker accepts the original BF16 Muse-Glimmer 1.5 30B assistant and the [Puli INT4 G64 checkpoint](https://huggingface.co/electroglyph/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64). Use the same target pack as ordinary generation.

```sh
draft="$HOME/LLM/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64"
./puli chat 'Write a story about a lighthouse.' --draft "$draft" --profile stream
./puli bench 'Explain gravity in one sentence.' --draft "$draft" --prefix --runs 3
```

DFlash proposes six tokens on CUDA and seven on Vulkan by default. When the last eight or more tokens match earlier text in the same request, prompt lookup can supply a full block of up to 15 proposals. An explicit `--lookahead 1` through `--lookahead 15` caps both sources. Without `--draft`, a positive lookahead enables lookup alone. The target checks each proposal and controls sampling, stop decisions, rollback and packed retries. Block sizes adapt to concurrency and output budgets. As with ordinary lookup, a different verification batch can change floating-point rounding.

The CLI reports accepted and proposed tokens plus the number of blocks supplied by history. Read `DraftLookupBlocks` on the engine for the latter. A history match skips the assistant's query block and vocabulary projection. The worker still updates its KV cache with verified rows so it can resume on the next miss. In a mixed batch, prompt chunks and lookup blocks update history while the other slots request proposals. Native Vulkan batches prefix restores and gathers the non-anchor rows during the final RMS normalization. Deploy the managed assembly and `dflash.py` together. The worker checks protocol version 2 at startup.

On Vulkan the INT4 G64 drafter runs directly on the target GPU when the register layout probe passes for 8×8 or 16×16 cooperative matrices. The CLI prints `Native Vulkan DFlash-2 INT4 G64`. This path requires neither Python nor CUDA. It reuses the target embedding and output head, keeps residuals and draft KV on the GPU and reads back the proposed IDs. Allow about 1.67 GiB for draft weights plus temporary workspace and 20 KiB per draft KV row. History uses the smaller of the shared cache capacity and 2,048 rows per slot. Proposals add 16 rows per slot, and prefix reuse adds one batch of rows. Rebuild and deploy the Vulkan library together with all the shaders.

```sh
./puli bench 'Write a story about a lighthouse.' --backend vulkan --device 0 --draft "$draft" --runs 3
```

The CUDA path, BF16 assistants and Vulkan devices without a supported register layout use the Python worker with PyTorch, NumPy and safetensors. Set `PULI_PYTHON` to the interpreter path if needed. The launcher checks `~/.venv/bin/python` and then `python3`. CUDA uses GPU IPC on the selected device and needs CUDA IPC support and a recent PyTorch build with tiled INT4 kernels. The Vulkan fallback transfers features through host memory and selects CUDA device 0 if available. Setting `PULI_DRAFT_DEVICE` explicitly forces this fallback. Use a CUDA ordinal or `-1` for CPU. Leave the variable unset for native Vulkan. The CPU path expands weights to BF16. Set `PULI_DRAFT_EAGER=1` to diagnose CUDA graph issues. The ordinary target-only runtime has no Python dependency.

### DFlash measurements on Linux x64, 2026-12-29

The [36 timed runs](benchmarks/draft-hybrid-linux-x64.csv) compare the preceding DFlash build with the combined policy above on the same INT4 G64 checkpoint. Each value is the median generated tokens/s of three greedy runs after warmup with one request and prefix caching. Timing includes prefix restoration, drafting, verification and scheduling, and excludes loading. The story generated 128 tokens and the copy task generated 160. The last three CSV columns are totals across each set of three runs.

| Device and API | Story before → after | Repeated phrase before → after |
|---|---:|---:|
| RTX 3090 Ti CUDA | 107.47 → 107.66 | 311.39 → 459.50 |
| RTX 3090 Ti Vulkan | 99.20 → 98.89 | 305.27 → 481.23 |
| Arc A770 Vulkan | 54.50 → 55.09 | 175.97 → 255.93 |

The story had zero lookup blocks and no clear speed change. The repeated phrase benefited from seven or eight lookup blocks per request. This is a favorable case for copying. The three RTX Vulkan copy runs ranged from 403 to 483 tokens/s. Use wall-clock throughput because verified tokens arrive in bursts.

```sh
tools/benchmark-draft.sh cuda 0 "$draft"
tools/benchmark-draft.sh vulkan 1 "$draft"
tools/benchmark-draft.sh vulkan 0 "$draft"
```

## Build from source

Use .NET SDK 11.0.100 or a compatible patch, CMake 3.24+, and a C++17 compiler. Build CUDA for SM80 or newer with a recent NVIDIA toolkit, NVCC and libcu++. The packed kernels have no cuBLAS dependency. Vulkan builds need a recent SDK with headers and glslc supporting KHR cooperative matrices, plus the Vulkan loader. The package lock pins Gigatoken and its native runtime, so the build does not depend on a sibling checkout or a Rust toolchain.

```sh
# Linux x64, both backends, targeting the local RTX 3090 Ti
./build.sh -DCMAKE_CUDA_ARCHITECTURES=86

# Alternatives for a fresh build
./build.sh -DPULI_CUDA=OFF -DPULI_VULKAN=ON
./build.sh -DPULI_CUDA=ON -DPULI_VULKAN=OFF
```

CMake caches options under `artifacts/build`. Set both flags explicitly when changing backends. The default CUDA architecture is 80. To redistribute a single backend from a previously mixed build, use a fresh build directory and clean staging and publish directories.

On Windows x64 use a Visual Studio C++ toolchain and run `./build.ps1` from PowerShell. Optional switches are `-VulkanOnly`, `-CudaOnly` and `-CudaArchitecture 86`. Windows builds have not been exercised here.

The current command format and device queries require ABI 7. Deploy the managed assembly and native libraries together. The scripts build native libraries and shaders first, restore managed packages, run CPU checks and publish the self-contained CLI. Copy the complete `artifacts/puli` directory together. Run `Puli.Cli` or `Puli.Cli.exe` inside it. The target still needs compatible GPU drivers and the selected backend's shared libraries, including the Vulkan loader when using Vulkan. The portable shaders require Vulkan 1.1, a compute queue and at least a 715 MB storage buffer range. The fast path uses Vulkan 1.3, FP16 and subgroup size control. Cooperative matrices are optional. Linux testing used CUDA 13.5 and Vulkan 1.4 drivers.

For C# edits after the native build, use `dotnet build -c Release` and `dotnet run -c Release --project src/Puli.Cli -- chat "Hello"`. Rebuild the published directory to update the `./puli` launcher.

## Library

Reference `src/Puli/Puli.csproj`. External hosts should copy the selected native libraries and Vulkan SPIR-V files from `artifacts/native` beside the host executable.

```csharp
using Puli;

string path = Environment.GetEnvironmentVariable("PULI_MODEL")!;
using var chat = new Chat(path);
await using var engine = await PuliEngine.LoadAsync(
    new EngineOptions(path, Backend.Cuda, Slots: 4, BatchTokens: 128, CacheTokens: 32768, PrefixCache: true));

async Task<string> Answer(string question, CancellationToken cancellationToken)
{
    var prompt = chat.Encode(Chat.Prompt(question));
    var decoder = chat.CreateDecoder();
    var text = new System.Text.StringBuilder();
    await foreach (int id in engine.GenerateAsync(prompt, 512, cancellationToken: cancellationToken))
        text.Append(decoder.Push(id));
    return text.Append(decoder.Finish()).ToString();
}

var answers = await Task.WhenAll(Answer("What is ice?", default), Answer("What is steam?", default));
foreach (var answer in answers) Console.WriteLine(answer);
```

The example streams greedy tokens. For buffered packed behavior call `await engine.GeneratePackedAsync(chat, prompt, 512, cancellationToken)`. For sampling use `Chat.Prompt(question, "xhigh")` and pass `Sampling.ModelDefault` as the third argument to `GenerateAsync`. Set a different `Seed` per request for independent draws.

Reuse the engine across requests. Pass prior question/answer pairs to `Chat.Prompt(..., history: turns)` to format a conversation. Each generation owns its decoder and RNG. Breaking the enumeration cancels that request. A slow consumer pauses after 64 pending tokens and retains its reserved cache until resumed or cancelled.

## Execution and sizing

- Reads and SHA-256 checks overlap packing and GPU uploads. Both backends expand base-3 digits losslessly to 2-bit lanes on the GPU. Resident tensors use about 7.64 GiB on Vulkan and 7.83 GiB on CUDA. CUDA interleaves weight pairs and metadata for 16 × 64 tiles. The CUDA split-K buffer uses 8 MiB for batches through 256 and grows to 16 MiB at 512. The Vulkan 16 × 16 matrix path reserves 6.5 MiB for split-K when the storage buffer limit permits. Allow additional room for activation buffers, graphs, driver allocations and KV. Start with a 12 GiB discrete GPU for the defaults.
- Each GPU step mixes chunked prefill and decode rows. The scheduler skips sorting when all requests fit. Otherwise short requests receive their rows first and long prompts share the remaining budget. C# reuses the last command list when row count, output count, selection mode, attention partitioning and any selected final row match. It still submits fresh token and page updates. When no row requires logits, the step ends as soon as the final layer has updated KV. On the tested matrix paths, chunks of at least three rows also skip the final query and attention gate in this case. When only one row needs logits in a step of at least 32 rows, only that row runs the last output projection and MLP. The 13 full layers share a 16-token page table. The 39 sliding layers use per-slot rings of 2,048 positions plus one chunk of staging. Vulkan uses the shared page table for those layers when that takes less memory, retaining the 2,048-token window. Vulkan checks the estimated load before uploading weights and reserves at least 1 GiB of headroom on device-local heaps. A request reserves pages for prompt plus budget at admission. The scheduler returns all finished requests’ pages before admitting more work. After a prefix operation, it checks once for arrivals that can join this step without waiting or building a second snapshot. FIFO admission can delay a small request behind a larger one.
- `--slots` bounds active requests from 1 to 64. `--batch` bounds aggregate rows per step from the slot count to 512. `--cache` sizes the full-layer pool in multiples of 16. KV in KiB is `13 * cache + 39 * slots * (2048 + batch)`, plus `52 * batch` with prefix reuse. With one request and up to four slots the CLI defaults to 512 rows. With four slots this reserves 806 MiB of KV. Use `--batch 128` to reduce both KV and activation memory. Parallel CLI runs, larger slot counts and the C# library default to 128 rows (747.5 MiB of KV at four slots). Check estimates with `./puli inspect --cache 131072 --slots 1`. A single sequence is capped at 131,072 tokens including template and generated tokens. The default aggregate pool is 32,768. There is no CPU offload.
- `--prefix` or `PrefixCache: true` keeps one GPU snapshot of up to the first chunk, leaving the last prompt token for evaluation. At least 16 token IDs must match. Each restored slot receives private copies of KV, and unrelated admissions can replace the snapshot. Scope each enabled engine to one trust domain. The default is off. Inspect `ReusedPromptTokens` for actual hits.
- CUDA single-row decode pairs the query and attention gate, key and value, and MLP gate and up projections. For three or more rows a single grid computes both K and V, followed by one reduction that writes their separate outputs. Warp butterflies combine rotation with activation packing and SwiGLU. Fused RMS normalization preloads the residual and both scale vectors. Q/K normalization and rotary embedding feed cache writes. CUDA Graphs replay eligible greedy and sampled batches of up to 16 rows.
- CUDA repacks the Q4 vocabulary matrix and scales in 16-channel × 64-input tiles at upload. Tensor cores process 8, 16, 32 or 64 rows per tile according to the number of outputs. For more than 16 input rows the ternary kernel reuses each activation fragment across two sets of 16 output channels per warp. Each projection shape has its own split-K schedule. For larger tiles CUDA schedules adjacent token blocks together to reuse weights in L2. Large prefill grids revisit 128 channels across token tiles. For 192 rows and selected chunks of 384–512 rows, CUDA doubles the token tile from 32 to 64 to reuse decoded weights. Query and attention gate projections retain 32 rows per tile for more parallel work. The larger tile requires a final tile more than half full.
- With at least four rows and unpartitioned attention, a CUDA block shares one KV head across 16 query heads. Four warps visit different 16-token stripes, transpose values with `ldmatrix` and combine online softmax results in FP32. For two to eight rows, attention switches to 16 partitions per head when any position reaches 384.
- Single-row decode on CUDA and the RTX Vulkan matrix path uses 16, 32 and 64 context partitions starting at positions 128, 1,024 and 4,096. Sliding layers use at most 32. Each partition shares K/V across 16 query heads and writes its maximum, denominator and weighted values for an FP32 merge. CUDA caches separate graphs for each partition count.
- Vulkan lets independent projections overlap and replays the last recorded command buffer when command sequences match. It selects subgroup, cooperative matrix or portable tiled shaders by device features. A startup probe verifies input and accumulator register layouts before enabling direct register access on either GPU. All Arc acceleration uses Vulkan compute and `VK_KHR_cooperative_matrix`. No additional GPU runtime is required.
- On the RTX 3090 Ti, the Vulkan register probe enables the 16 × 16 cooperative matrix path. Upload arranges 16 channels and 64 inputs together for ternary and Q4 vocabulary projections. Single-row ternary decode uses eight subgroups per tile and loads each group of 16 activations as two adjacent vectors. Ternary kernels process 16, 32 or 64 rows at a time. Small grids split the input dimension. Larger grids write directly from accumulator registers. From 17 to 128 rows, selected projections distribute the input dimension over two to ten workgroups. A second dispatch adds the FP32 partial products in partition order. The 32-row × 128-channel tiles use four subgroups. From 192 rows, large unsplit prefill grids use 64 rows per tile when the last tile is more than half full. Successive workgroups revisit the same channels across prompt rows. For matrix kernels a 32-lane butterfly packs a complete 16-byte activation fragment per lane. At 32 or more rows a subgroup shares a KV head across 16 query heads, processing 16 positions per iteration with FP32 softmax accumulation. This path uses Vulkan throughout.
- On the 16 × 16 Vulkan path, the engine times submissions that use the 128-channel tiles. If an identical command buffer replay takes over 100 ms and over three times as long as the previous submission, the engine logs the change, discards that recording and uses 16-channel workgroups for the rest of the engine lifetime. The narrower tiles keep the same input partitions, accumulation order and FP32 reduction. This heuristic measures host time through queue completion, so unrelated system pauses can trigger it. Set `PULI_NARROW=1` before startup to start with 16-channel workgroups. Both choices use Vulkan.
- The tested A770 reports `matrix tile 8` and `Register matrix path 19`. Upload packs 16 output channels × 16 trits and groups each channel with the one eight positions away. Codes, scales and gains stay compressed. The Q4 vocabulary head uses eight-channel tiles and reuses the same temporary upload buffer. Above eight output rows the scheduler groups eight adjacent vocabulary tiles across all token tiles to reuse weights. Three radix-8 stages of the 512-point Hadamard transform pack the rotated inputs into two strips of four tokens so adjacent lanes load contiguous vectors.
- One-row Arc ternary projections load each group of 16 activations as two vectors and dispatch Q with its attention gate and the MLP gate with its up projection. At two rows, the ternary projections, K/V and the head switch to cooperative matrices. Both Vulkan register paths dispatch adjacent K and V together, with separate diagonals, weight offsets and destinations. A ternary workgroup computes 8 or 16 rows × 16 channels, reusing activations and weights. It splits the input dimension across eight subgroups or four for wide grids. Wide grids schedule eight neighboring channel tiles together across up to 16 token tiles for weight reuse. The matrix kernels scale FP32 dot products after multiplication. This changes rounding relative to scaling each weight in FP16.
- With at least 16 rows, the Arc attention kernel shares 64 cached positions across eight query heads. Queries and softmax weights enter matrix operations as FP16. The running maximum, denominator and output sums use FP32. Single-row decode streams pairs of positions per subgroup. It uses four partitions from position 384 and six from 1,536. At 8,192 the 13 full-context layers switch to 32 partitions sharing K/V across eight heads. Sliding layers stay at six because they read at most 2,048 positions. Batches of two to eight rows retain the 16-partition schedule from position 384. Both paths use the same page tables, sliding rings and causal limits.
- Vulkan and CUDA decode Q4 as `(code - 7.5) * scale`. Using half-precision values near 512 makes the midpoint representable. Earlier fast paths rounded the midpoint to 8, which can change continuations even with the same seed.
- Set `PULI_PROFILE=1` for instrumented GPU times on the first submission in each row-count bucket. Vulkan timestamps require queue support. Set `PULI_NO_DIRECT=1`, `PULI_NO_MATRIX=1` or `PULI_PORTABLE=1` for progressively more conservative Vulkan paths. Unset these variables for normal measurements.
- The project serves this text checkpoint on one GPU per engine. Tool rendering, multi-GPU routing and automatic memory sizing remain outside the current implementation.

## Verification

```sh
model="$HOME/LLM/Loyal-Puli-1.5-30B"
tests=tests/Puli.Tests/bin/Release/net11.0/Puli.Tests.dll
dotnet "$tests"                     # CPU tests
dotnet "$tests" "$model"            # also compare tokenizer IDs and streamed text
dotnet "$tests" "$model" cuda 0     # also compare GPU tokens and cancellation
dotnet "$tests" "$model" vulkan 0
dotnet "$tests" "$model" vulkan 1
dotnet "$tests" "$model" cuda 0 single
# With the assistant directory from the DFlash example
dotnet "$tests" "$model" cuda 0 draft "$draft" prefix stress
dotnet "$tests" "$model" vulkan 0 draft "$draft" wide
dotnet "$tests" "$model" vulkan 1 draft "$draft" prefix stress
dotnet "$tests" "$model" vulkan 0 single
dotnet "$tests" "$model" vulkan 1 single
dotnet "$tests" "$model" cuda 0 prefix stress lookup
dotnet "$tests" "$model" vulkan 0 prefix stress lookup
dotnet "$tests" "$model" cuda 0 wide
dotnet "$tests" "$model" vulkan 0 wide
dotnet "$tests" "$model" vulkan 1 prefix stress lookup
dotnet "$tests" "$model" vulkan 1 wide
dotnet "$tests" "$model" cuda 0 kernels   # synthetic inputs only after tokenizer checks
dotnet "$tests" "$model" vulkan 0 kernels
PULI_NARROW=1 dotnet "$tests" "$model" vulkan 1 kernels
PULI_NO_DIRECT=1 dotnet "$tests" "$model" vulkan 0 kernels
PULI_NO_MATRIX=1 dotnet "$tests" "$model" vulkan 0 kernels
PULI_PORTABLE=1 dotnet "$tests" "$model" vulkan 0 kernels
```

The two frozen fixtures use the bundled Python runner with recovery disabled and a fixed date. To regenerate them in a compatible Python environment, run `python tools/reference/export.py "$model" tests/Puli.Tests/reference.json` and rebuild the tests. Both prompts matched all 46 generated IDs across the tested CUDA and Vulkan devices. This is a small regression suite. Precision differences can change other greedy continuations. At 8,570 input tokens, all three paths retrieved `apricot` in 35 generated tokens using the single-prompt CLI defaults and greedy streaming. The `single` test crosses positions 384, 1,024, 1,536, 4,096 and 8,192 while generating, verifies retrieval and replays a short fixture on the same engine. The full 131,072-token limit has not been benchmarked.

The GPU checks also compare sharded top-64 selection, ties, sampled IDs and attention against CPU calculations across page boundaries and sliding-ring wraparound. The stress option mixes sampling and greedy decoding, variable request lengths and bursts of one to eight requests. The lookup option checks acceptance, rejected continuations, mixed sampling and uneven output budgets. CPU tests cover retry thresholds, cuts, bans, literal requests and nucleus truncation.

CUDA and Vulkan kernel tests compare the rotation and both ternary and Q4 projections with CPU dot products. They use nonuniform diagonals and 6,656 inputs. The vocabulary check covers 16 batch sizes from 1 to 64. Ternary and K/V checks cover 29 batch sizes through 512 rows, including partial prefill tiles. They also verify that the shorter final-layer rotation produces identical K/V data and cache writes leave queries untouched. The 4,096-channel test exercises the query projection’s split-K schedule. The paired test independently changes the value codes, scales and diagonal and checks both outputs against CPU results. With the default kernels, worst relative L2 error was 0.000428 on CUDA, 0.000476 on Arc and 0.000443 on NVIDIA Vulkan. The test rejects a relative error of 0.002 or greater. The `wide` test reserves 64 slots, uses a 256-token batch and checks the two fixtures at different output lengths. The attention check compares single-head, grouped and partitioned attention against the same cache. Maximum absolute attention error was 0.001374 on CUDA, 0.001507 on NVIDIA Vulkan and 0.001541 on Arc with a limit of 0.015.

CUDA Compute Sanitizer reported zero errors in the kernel suite. CUDA and both Vulkan devices returned the expected answer, `apricot`, from a 2,270-token prompt at batch limits of 256 and 512. This retrieval check crosses the sliding window.

### Arc A770 single-row attention on Linux x64, 2026-12-28

The [16 timings](benchmarks/arc-attention-linux-x64.csv) compare the previous 16-partition decode schedule with four partitions at 770 tokens and six at 2,270. Each partition writes a partial result per head for a separate merge. Fewer partitions reduce that traffic and leave more work per group. The 160-token prompt stays on the same single-partition kernel.

| Input tokens | Median gap before → after | p95 gap before → after | First token before → after |
|---|---:|---:|---:|
| 770 | 25.20 → 24.94 ms | 26.44 → 25.52 ms | 1,095 → 1,100 ms |
| 2,270 | 26.20 → 25.89 ms | 28.36 → 26.66 ms | 3,316 → 3,311 ms |

These are medians of four runs per build, two in each build order, after warmup. The first two retrieval prompts in `RUNS=2 tools/benchmark-single.sh vulkan 0` reproduce the workloads. Both use greedy streaming, one request, a 512-row limit and no prefix reuse. Prefill and multi-row decode are unchanged. The clearest improvement was the 6% drop in p95 gap at 2,270 tokens. The small differences in first-token time were within run-to-run variation.

### Single prompts on Linux x64, 2026-12-28

The [72 raw timings](benchmarks/single-prompt-linux-x64.csv) compare the build immediately before this pass with the prefill and attention optimizations, measured before the last Arc normalization change described below. Both used `--batch 512 --parallel 1 --max 64` with prefix reuse and lookahead off. Each process warmed up on the same prompt. Times include request scheduling and exclude model loading. The short prompt used `model` sampling and generated 64 tokens. The three retrieval prompts used greedy `stream` and generated 31, 35 and 33 tokens respectively.

TTFT measures time to the first generated token, including prefill and selection. Gap is the median time between successive generated tokens. Both columns use milliseconds and lower is faster. The final column estimates steady decode speed as 1,000 divided by the new gap. The CSV also gives end-to-end output tokens per second including prompt time.

| Device and API | Input tokens | Old TTFT | New TTFT | Old gap | New gap | New decode tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3090 Ti CUDA | 160 | 94.4 | 93.5 | 12.15 | 11.66 | 85.8 |
| RTX 3090 Ti CUDA | 2,270 | 1,253.2 | 1,159.4 | 12.34 | 12.05 | 83.0 |
| RTX 3090 Ti CUDA | 8,570 | 5,018.3 | 4,638.8 | 12.88 | 12.22 | 81.8 |
| RTX 3090 Ti CUDA | 31,970 | 21,273.0 | 19,946.8 | 14.82 | 12.85 | 77.8 |
| RTX 3090 Ti Vulkan | 160 | 90.0 | 87.4 | 12.25 | 11.91 | 84.0 |
| RTX 3090 Ti Vulkan | 2,270 | 1,314.9 | 1,172.0 | 12.54 | 12.35 | 81.0 |
| RTX 3090 Ti Vulkan | 8,570 | 5,219.6 | 4,634.5 | 13.16 | 12.51 | 79.9 |
| RTX 3090 Ti Vulkan | 31,970 | 21,608.9 | 19,511.1 | 14.88 | 13.00 | 76.9 |
| Arc A770 Vulkan | 160 | 234.8 | 227.1 | 24.44 | 24.51 | 40.8 |
| Arc A770 Vulkan | 2,270 | 3,361.5 | 3,272.1 | 26.32 | 26.46 | 37.8 |
| Arc A770 Vulkan | 8,570 | 13,214.3 | 13,175.5 | 27.34 | 27.43 | 36.5 |
| Arc A770 Vulkan | 31,970 | 57,452.6 | 55,998.8 | 31.36 | 28.55 | 35.0 |

Values are medians of five, three, two and one timed runs per build in order of increasing prompt length. Arc at 8,570 tokens includes two additional runs per build in reverse build order. Small differences and single-run results should be treated as estimates.

For RTX Vulkan at 31,970 tokens, the table uses two timed runs per build with GPU process monitoring. Only Puli and the desktop compositor appeared in the samples. A separate [six-run series](benchmarks/rtx-vulkan-shared-linux-x64.csv) overlapped another compute workload. Its new median gap was 15.17 ms and varied from 12.98 to 16.24 ms across runs.

Arc showed little change in median token gaps below 9,000 tokens. Using the new grouped decode kernel for sliding layers increased the gap at 2,270 tokens from about 26.5 to 29.2 ms in a separate comparison. The release keeps those layers on the previous kernel. In a [final Arc test](benchmarks/arc-rms-linux-x64.csv), preloading the residual during RMS normalization reduced the median gap on the 160-token prompt from 24.52 to 24.34 ms. Median end-to-end throughput rose from 35.67 to 36.27 tokens/s. Each variant ran eight times in two groups of four with reversed order.

Run these prompts and the additional 770-token Arc test with [tools/benchmark-single.sh](tools/benchmark-single.sh). Set `RUNS` to change the repeat count for every prompt and `BATCH` to override the 512-row limit.

```sh
tools/benchmark-single.sh cuda 0
tools/benchmark-single.sh vulkan 1
tools/benchmark-single.sh vulkan 0
```

### Split-K and paired projections on Linux x64

The [102 raw timings](benchmarks/split-k-linux-x64.csv) compare two earlier builds on the same hardware. These short measurements preceded the automatic Vulkan fallback and single-prompt changes. The sustained comparison below covers the introduction of that fallback. Each value is a median of three runs after a warmup. Timings include scheduling and exclude model loading. The RTX ran one API at a time. Arc used a separate GPU. Differences of a few percent can reflect clock speed or scheduling.

**Cached parallel requests.** The prompt was `What is 2 + 2?` with the chat template on 2026-12-28. Each request reused 159 of 160 input tokens with a 256-row batch limit. Greedy streaming produced 22 tokens per request. The `model` profile used the default sampling settings and a 32-token budget. Rates are aggregate generated tokens per second. TTFT measures time to the first generated ID, including prefix restoration.

| GPU and API | Profile | Requests | Previous tokens/s | Current tokens/s | Change | Previous TTFT | Current TTFT |
|---|---|---:|---:|---:|---:|---:|---:|
| RTX 3090 Ti Vulkan | stream | 16 | 830.90 | 843.37 | +1.5% | 20.1 ms | 18.6 ms |
| RTX 3090 Ti Vulkan | stream | 32 | 910.15 | 1,083.08 | +19.0% | 34.7 ms | 28.6 ms |
| RTX 3090 Ti Vulkan | stream | 64 | 1,169.27 | 1,366.93 | +16.9% | 57.4 ms | 44.6 ms |
| RTX 3090 Ti CUDA | stream | 16 | 868.54 | 929.24 | +7.0% | 30.8 ms | 17.1 ms |
| RTX 3090 Ti CUDA | stream | 32 | 1,216.81 | 1,268.49 | +4.2% | 36.9 ms | 24.9 ms |
| RTX 3090 Ti CUDA | stream | 64 | 1,500.79 | 1,532.40 | +2.1% | 55.9 ms | 41.0 ms |
| Arc A770 Vulkan | stream | 8 | 212.73 | 249.89 | +17.5% | 36.9 ms | 31.3 ms |
| Arc A770 Vulkan | stream | 64 | 586.94 | 595.28 | +1.4% | 120.6 ms | 104.6 ms |
| RTX 3090 Ti Vulkan | model | 64 | 1,014.54 | 1,430.43 | +41.0% | 65.8 ms | 45.0 ms |
| RTX 3090 Ti CUDA | model | 64 | 1,555.25 | 1,581.90 | +1.7% | 54.6 ms | 40.8 ms |
| Arc A770 Vulkan | model | 64 | 609.98 | 615.66 | +0.9% | 128.2 ms | 105.8 ms |

Two baseline RTX Vulkan sampling runs had p95 gaps over 160 ms. A [second comparison](benchmarks/rtx-sampling-linux-x64.csv) ran the new executable first, with five samples per build. Its medians were 1,212.60 tokens/s before and 1,382.97 after (+14.0%). The new build also stalled in two runs of that repeat, with p99 gaps of 1,058 ms and 304 ms. Treat the speedup as approximate.

**One request without prefix reuse.** The short benchmark used the same greedy prompt with a 128-row limit. The long benchmark processed 2,270 input tokens at batch 256 and stopped after one generated ID.

| GPU and API | Previous short tokens/s | Current short tokens/s | Previous token gap | Current token gap | Previous long TTFT | Current long TTFT |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3090 Ti Vulkan | 55.66 | 60.05 | 13.21 ms | 12.15 ms | 1.284 s | 1.293 s |
| RTX 3090 Ti CUDA | 60.85 | 60.93 | 12.04 ms | 12.06 ms | 1.290 s | 1.290 s |
| Arc A770 Vulkan | 28.03 | 28.03 | 24.78 ms | 24.80 ms | 3.398 s | 3.402 s |

**Packaged RTX Vulkan streaming.** In a [repeat with the automatic fallback](benchmarks/rtx-packaged-linux-x64.csv), median throughput over three greedy bursts was 1,072.97 tokens/s at 32 requests and 973.02 at 64. Both workloads triggered the fallback. At 64 requests the first burst reached 1,380.73 tokens/s, then the second burst had a 378 ms gap. In a separate ten-burst test at 64 requests, total throughput including stalls was 1,048.95 tokens/s on the previous build and 1,021.70 on the packaged build (-2.6%). The short-run speedup above is sensitive to when stalls occur.

**Sustained RTX sampling.** With 64 requests, the 128-channel Vulkan projections sometimes slowed down after several bursts. In a diagnostic build, Vulkan timestamps measured 1,057 ms inside one GPU submission. In a second trace, the two wide projection kernels together took about 1,015 ms during a slow step, up from about 33 ms. The underlying cause is unresolved. Switching to narrower tiles can limit subsequent slow steps. The triggering step still incurs the delay.

The [sustained measurements](benchmarks/rtx-sustained-linux-x64.csv) cover 14 consecutive bursts per configuration with the same 64-request cached prompt and 32-token sampling budget. Each row reports total tokens divided by total wall time across all bursts, including stalls. The last column is the largest per-burst p99 inter-token gap. The GPU was an RTX 3090 Ti with driver 620.85.02.

| Configuration | Generated tokens | Wall time | Tokens/s | Highest burst p99 |
|---|---:|---:|---:|---:|
| Previous Vulkan | 28,672 | 26.765 s | 1,071.25 | 165.3 ms |
| Wide Vulkan without fallback | 28,672 | 50.207 s | 571.08 | 1,057.3 ms |
| Packaged Vulkan with automatic fallback | 28,672 | 25.693 s | 1,115.95 | 396.9 ms |
| Packaged Vulkan with `PULI_NARROW=1` | 28,672 | 27.671 s | 1,036.18 | 129.4 ms |
| CUDA | 28,672 | 18.227 s | 1,573.05 | 42.2 ms |

The switch trades peak throughput for smaller pauses. Forced narrow tiling also affects prefill. For example, a 2,270-token retrieval check at batch 256 took 1.79 s to the first ID with forced narrow tiles and 1.28 s with wide tiles. Both returned the expected answer.

To repeat the workloads, use the device indices for your machine. These examples use the local indices.

```bash
PREFIX=1 tools/benchmark.sh vulkan 1 16 32 64
RUNS=10 PREFIX=1 tools/benchmark.sh vulkan 1 64
RUNS=5 PREFIX=1 PROFILE=model MAX_TOKENS=32 tools/benchmark.sh vulkan 1 64
RUNS=14 PREFIX=1 PROFILE=model MAX_TOKENS=32 tools/benchmark.sh vulkan 1 64
PULI_NARROW=1 RUNS=14 PREFIX=1 PROFILE=model MAX_TOKENS=32 tools/benchmark.sh vulkan 1 64
RUNS=14 PREFIX=1 PROFILE=model MAX_TOKENS=32 tools/benchmark.sh cuda 0 64
PREFIX=1 tools/benchmark.sh cuda 0 16 32 64
PREFIX=1 tools/benchmark.sh vulkan 0 8 64
for gpu in "vulkan 1" "cuda 0" "vulkan 0"; do
    read -r backend device <<< "$gpu"
    PREFIX=1 PROFILE=model MAX_TOKENS=32 tools/benchmark.sh "$backend" "$device" 64
    tools/benchmark.sh "$backend" "$device" 1
    tools/benchmark-prefill.sh "$backend" "$device" 256
done
```

### Earlier prefill and parallel decoding measurements

The [raw measurements](benchmarks/prefill-linux-x64.csv) record the earlier prefill optimization pass. Each result is the median of three timed runs after warmup, with profiling disabled and model loading excluded. Both builds used the same checkpoint and greedy `stream` settings.

**Time to first token in seconds.** One uncached 2,270-token chat prompt crosses the sliding window. Each timed run stops at the first generated token, so the measurement includes scheduling, prefill and one vocabulary selection. The batch limit controls the number of prompt rows per GPU step.

| Device and API | Previous batch 256 | Batch 128 | Batch 256 | Batch 512 |
|---|---:|---:|---:|---:|
| RTX 3090 Ti Vulkan | 2.579 | 1.444 | 1.285 | 1.311 |
| RTX 3090 Ti CUDA | 1.322 | 1.392 | 1.286 | 1.259 |
| Arc A770 Vulkan | 3.855 | 3.415 | 3.378 | 3.394 |

In this earlier build, batch 256 on Vulkan and batch 512 on CUDA gave the lowest measured median for this prompt. These measurements predate the 64-row kernels and the single-prompt CLI default change. Larger batches reserve more memory and can delay other requests during prefill.

Two RTX Vulkan runs at batch 128 took about 7.79 s, one in the initial series and one in a repeat. The [batch 128 follow-up data](benchmarks/rtx-prefill-128-linux-x64.csv) include both slow results. The next 18 runs took 1.431–1.449 s, including 13 with GPU monitoring active. The cause remains unresolved.

**Aggregate generated tokens per second.** Each request used `What is 2 + 2?` with the chat template on 2026-12-28, reused 159 of 160 prompt tokens and produced 22 tokens. The batch limit was 256. Rates include prefix restoration, remaining prompt work and scheduling.

| Device and API | Requests | Previous tokens/s | Current tokens/s | Change |
|---|---:|---:|---:|---:|
| RTX 3090 Ti Vulkan | 16 | 689.46 | 807.37 | +17.1% |
| RTX 3090 Ti Vulkan | 64 | 857.25 | 1,175.59 | +37.1% |
| RTX 3090 Ti CUDA | 16 | 873.84 | 877.97 | +0.5% |
| RTX 3090 Ti CUDA | 64 | 1,494.77 | 1,497.45 | +0.2% |
| Arc A770 Vulkan | 64 | 536.08 | 591.59 | +10.4% |

At batch 256 the two RTX paths were within one millisecond of each other on the long prompt. With 64 cached requests, Vulkan reached 79% of CUDA throughput, up from 57%. The changes below 1% on CUDA are within normal run-to-run variability. Use the following commands with the device indices from this machine.

```sh
tools/benchmark-prefill.sh vulkan 1
tools/benchmark-prefill.sh cuda 0
tools/benchmark-prefill.sh vulkan 0
PREFIX=1 tools/benchmark.sh vulkan 1 16 64
PREFIX=1 tools/benchmark.sh cuda 0 16 64
PREFIX=1 tools/benchmark.sh vulkan 0 64
```

### Earlier GPU tile measurements on Linux x64

The [timing CSV](benchmarks/gpu-tiles-linux-x64.csv) records the earlier transition to the 16 × 16 Vulkan register path. Each number is a median over three timed bursts after warmup. Throughput includes prefill and scheduling and excludes loading the checkpoint. These measurements use greedy streaming. Short requests used `What is 2 + 2?` with the chat template on 2026-12-28 and generated 22 tokens each. With prefix caching, each request reused 159 of 160 input tokens.

| Device and API | Requests | Prefix reuse | Previous tokens/s | Current tokens/s | Previous median gap | Current median gap |
|---|---:|---|---:|---:|---:|---:|
| RTX 3090 Ti Vulkan | 1 | Off | 35.52 | 50.31 | 14.49 ms | 13.20 ms |
| RTX 3090 Ti Vulkan | 4 | Off | 51.74 | 88.71 | 34.10 ms | 20.38 ms |
| RTX 3090 Ti Vulkan | 16 | On | 142.88 | 671.70 | 105.86 ms | 21.39 ms |
| RTX 3090 Ti Vulkan | 64 | On | 436.00 | 866.01 | 137.13 ms | 69.69 ms |
| Arc A770 Vulkan | 64 | On | 536.96 | 541.94 | 112.35 ms | 111.48 ms |
| RTX 3090 Ti CUDA | 64 | On | 1,488.53 | 1,493.24 | 40.07 ms | 40.09 ms |

The largest gain came from the 16-row Vulkan matrix kernels on the RTX. Arc and CUDA were already using packed weights. The much smaller differences on those paths can vary with clock speed and scheduling. CUDA's 2,270-token retrieval test used a 256-token batch with prefix reuse off. Median time to the first token went from 1.403 s to 1.327 s. The prompt generated 31 tokens in each run.

```sh
tools/benchmark.sh vulkan 1 1 4
PREFIX=1 tools/benchmark.sh vulkan 1 16 64
PREFIX=1 tools/benchmark.sh vulkan 0 64
PREFIX=1 tools/benchmark.sh cuda 0 64
{ printf 'Here is the password: apricot. '
  for i in $(seq 350); do printf 'Lorem ipsum dolor sit amet. '; done
  echo 'What was the password? Reply with one word.'
} | ./puli bench - --backend cuda --batch 256 --parallel 1 --profile stream --runs 3 --max 64
```

### Historical performance before the 16 × 16 Vulkan register path

The tables show greedy streaming on Linux x64 with 160 input tokens and 22 generated tokens per request. Each figure is the median of three timed bursts after warmup. Aggregate rates include prefill and scheduling and exclude model load. The first token is the first generated ID, which may precede visible text. A770 runs used Mesa 26.3.3. These historical results use the A770 and CUDA parallel builds.

```sh
tools/benchmark.sh cuda 0 1 4 8 16
tools/benchmark.sh vulkan 0 1 4
BATCH=256 tools/benchmark.sh vulkan 0 8 16 64
tools/benchmark.sh vulkan 1 1 4
PREFIX=1 tools/benchmark.sh cuda 0 4 16 32 64
PREFIX=1 tools/benchmark.sh vulkan 0 4 8 16 32 64
BATCH=256 tools/benchmark.sh cuda 0 64
PROFILE=model PREFIX=1 tools/benchmark.sh cuda 0 16 64
PROFILE=model PREFIX=1 tools/benchmark.sh vulkan 0 16 64
PROFILE=model MAX_TOKENS=768 RUNS=2 tools/benchmark.sh cuda 0 4
LOOKAHEAD=15 PROFILE=model MAX_TOKENS=768 tools/benchmark.sh cuda 0 1
```

With prefix reuse off and batch size 128, the A770 reached 41.1 decode tokens/s for one request, calculated from the median inter-token gap. The preceding A770 build needed 501 ms to the first token with a 26.18 ms gap. Four requests previously took 1,974 ms to first token and delivered 31.46 aggregate tokens/s.

| Device and backend | Requests | Mean first token | Median gap | Aggregate tokens/s |
|---|---:|---:|---:|---:|
| RTX 3090 Ti CUDA | 1 | 101 ms | 12.02 ms | 59.89 |
| RTX 3090 Ti CUDA | 4 | 391 ms | 14.07 ms | 125.33 |
| RTX 3090 Ti CUDA | 8 | 781 ms | 14.63 ms | 159.28 |
| RTX 3090 Ti CUDA | 16 | 1,561 ms | 16.62 ms | 182.09 |
| RTX 3090 Ti Vulkan | 1 | 289 ms | 14.50 ms | 35.67 |
| RTX 3090 Ti Vulkan | 4 | 941 ms | 33.90 ms | 52.12 |
| Arc A770 Vulkan | 1 | 277 ms | 24.35 ms | 26.71 |
| Arc A770 Vulkan | 4 | 1,080 ms | 28.80 ms | 50.93 |

On the A770 with a 256-token batch, disabling prefix reuse makes the engine process every prompt in full, even for identical requests. For these short answers, prompt processing dominates wall time.

| Requests | Mean first token | Median gap | Aggregate tokens/s |
|---:|---:|---:|---:|
| 8 | 2,022 ms | 33.26 ms | 63.89 |
| 16 | 4,047 ms | 34.69 ms | 73.15 |
| 64 | 16,088 ms | 108.88 ms | 75.27 |

At 64 requests, the previous build delivered 41.15 tokens/s and needed 28.96 s to first token on this same uncached test. The new build improved throughput by 83%.

For unrelated short prompts on this card, start with 16 slots. Increasing to 64 slots added only 3% aggregate throughput for the uncached test and quadrupled mean time to first token. The 64-request burst processed 10,240 input tokens before finishing 1,408 output tokens. Its p99 gap was 414 ms as some requests entered decode while others were still prefilling.

With prefix reuse on and batch size 256, every timed request reused 159 of 160 input tokens. On Arc, 16 slots give a good balance for interactive streams with shared prefixes. Moving to 64 slots increases aggregate throughput by 36% and roughly triples the gap per request.

| Device and backend | Requests | Mean first token | Median gap | Aggregate tokens/s |
|---|---:|---:|---:|---:|
| RTX 3090 Ti CUDA | 4 | 14 ms | 14.04 ms | 270.04 |
| RTX 3090 Ti CUDA | 16 | 27 ms | 16.47 ms | 886.82 |
| RTX 3090 Ti CUDA | 32 | 37 ms | 24.61 ms | 1,202.99 |
| RTX 3090 Ti CUDA | 64 | 55 ms | 40.00 ms | 1,492.15 |
| Arc A770 Vulkan | 4 | 30 ms | 28.79 ms | 129.41 |
| Arc A770 Vulkan | 8 | 41 ms | 34.21 ms | 217.20 |
| Arc A770 Vulkan | 16 | 53 ms | 35.29 ms | 407.51 |
| Arc A770 Vulkan | 32 | 77 ms | 61.85 ms | 482.27 |
| Arc A770 Vulkan | 64 | 133 ms | 109.04 ms | 553.73 |

See the [CUDA benchmark data](benchmarks/cuda-parallel-linux-x64.csv), [A770 benchmark data](benchmarks/arc-parallel-linux-x64.csv), [preceding build and RTX data](benchmarks/arc-linux-x64.csv), [earlier tuning results](benchmarks/tuned-linux-x64.csv) and [initial results](benchmarks/linux-x64.csv). The CSV version `parallel` identifies the tuned build for each backend and `arc` the baseline. The prompt was `What is 2 + 2?` with the chat template on 2026-12-28. Results can change with the date, clocks, prompt mix and generated lengths. Keep the engine resident to amortize checkpoint loading.

#### RTX 3090 Ti CUDA

At 64 requests with a 256-token batch, the [side-by-side runs](benchmarks/cuda-parallel-linux-x64.csv) show how much the result depends on prompt reuse. Both builds processed the same prompts and generated 1,408 tokens per burst.

| Reused input per request | Previous tokens/s | Current tokens/s | Gain | Previous mean first token | Current mean first token |
|---|---:|---:|---:|---:|---:|
| 0 of 160 | 177.05 | 203.22 | 14.8% | 6.72 s | 5.91 s |
| 159 of 160 | 1,244.70 | 1,492.15 | 19.9% | 63 ms | 55 ms |

With prefix reuse, the median gap per stream fell from 48.28 to 40.00 ms. Single-request decode stayed near 12 ms per token. A separate [GPU profile](benchmarks/cuda-profile-linux-x64.csv) measured one step per shape with instrumentation enabled. Wider ternary tiles saved the most time at 64 rows. A larger 64-row ternary tile slowed both decode and prefill, so the kernel keeps 32 rows per tile.

| GPU work at 64 rows | Previous | Current |
|---|---:|---:|
| Ternary projections | 36.347 ms | 32.330 ms |
| Grouped attention | 3.150 ms | 1.491 ms |
| Vocabulary projection | 3.186 ms | 1.713 ms |
| Key and value projections | 1.389 ms | 1.237 ms |

With the `model` profile, seed 42 and shared prefixes, 16 requests reached 935.22 tokens/s and 64 reached 1,555.17 tokens/s. These runs stopped at 64 generated tokens per request. A separate single request with a 768-token budget returned `2 + 2 = 4` after 482 tokens at 81.38 decode tokens/s.

A 2,270-token retrieval prompt crossed the sliding window and returned the expected word. Time to first token fell from 1.575 s to 1.405 s. Decode stayed near 77 tokens/s. Both measurements used `--profile stream --batch 256` with profiling disabled.

#### Where the A770 gained time

A separate pair of [instrumented runs](benchmarks/arc-profile-linux-x64.csv) measured one 64-row step on each build. Times below include GPU timestamp overhead. The 159-row measurements in the CSV are the initial prefix build. Blank entries indicate operations absent from that step.

| GPU work at 64 rows | Previous | Current |
|---|---:|---:|
| Ternary projections | 176.78 ms | 85.10 ms |
| Vocabulary projection | 13.33 ms | 8.67 ms |
| Hadamard transforms and packing | 8.65 ms | 6.12 ms |
| Attention | 7.92 ms | 3.44 ms |
| K/V projections | 6.31 ms | 3.53 ms |

The largest cost remains the 312 ternary projections. With the shared prefix, greedy throughput increased from 272.59 to 553.73 tokens/s at 64 requests. The median gap fell from 221.90 to 109.04 ms. Use the following command for a diagnostic sample on the current build.

```sh
PULI_PROFILE=1 PREFIX=1 RUNS=1 MAX_TOKENS=8 tools/benchmark.sh vulkan 0 64
```

#### A770 sampling and long prompts

With the `model` profile, seed 42, `xhigh` and a 768-token budget, one A770 request returned the correct answer after 544 tokens at 40.19 decode tokens/s. The previous build produced 482 tokens. Mixed precision and reduction order can change the sampled sequence even when the sampler settings match.

For the sampled parallel test, each request used the same prompt and seed, reused 159 prompt tokens and hit a 64-token budget. These are throughput measurements of partial responses. The longer budget amortizes first-token costs differently from the greedy table.

| Requests | Mean first token | Median gap | Aggregate tokens/s |
|---:|---:|---:|---:|
| 16 | 43 ms | 35.15 ms | 449.03 |
| 64 | 131 ms | 110.16 ms | 577.73 |

A separate retrieval check with `--profile stream --batch 256` returned the expected word after a 2,270-token prompt. With GPU profiling enabled, the first token took 3.92 s and decode reached 36.06 tokens/s. The preceding build took 7.59 s and decoded at 34.03 tokens/s. This is a single check, with the prompt extending beyond the sliding window.

### Lookahead measurements

Run `tools/benchmark-lookup.sh cuda 0` to compare the same three prompts. These are individual runs on the RTX 3090 Ti, with prompt lookup local to each request and no cross-request prefix reuse. The rate measures delivery after the first generated token. The displayed answers matched between the two settings on all three prompts.

| Task | Profile | Generated off / on | Off, tokens/s | Lookahead 15, tokens/s | Accepted / proposed |
|---|---|---:|---:|---:|---:|
| Simple arithmetic | model | 603 / 569 | 81.75 | 88.33 | 65 / 235 |
| Numbered sequence | stream | 243 / 243 | 80.30 | 82.32 | 9 / 35 |
| Repeat a phrase 20 times | stream | 231 / 231 | 80.14 | 336.76 | 186 / 206 |

The last case deliberately favors lookup. To assess a typical workload, compare wall time on representative prompts with the same seed, profile, budget and concurrency. The model still verifies every emitted token. Accepted proposals and generated answers can change with GPU precision, batching or template date.
