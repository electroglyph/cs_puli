# Runtime reference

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

Pass `--draft-bypass-at N` to stop drafting for active requests when concurrency reaches N. New requests can draft again below that threshold. This is off by default, including in the shared benchmarks. See the [bypass measurements](../benchmarks/draft-bypass/README.md).

Pass a local assistant directory with `--draft` or `EngineOptions(..., DraftPath: path)`. Puli accepts the original BF16 Muse-Glimmer 1.5 30B assistant and the [Puli INT4 G64 checkpoint](https://huggingface.co/electroglyph/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64). Use the same target pack as ordinary generation.

```sh
draft="$HOME/LLM/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64"
./puli chat 'Write a story about a lighthouse.' --draft "$draft" --profile stream
./puli bench 'Explain gravity in one sentence.' --draft "$draft" --prefix --runs 3
```

DFlash starts with six proposals on CUDA and seven on Vulkan. With one active request, six consecutive accepted proposals in a verification step expand the next block to at most 15 proposals. Shorter matches return to the initial width. A positive lookahead disables this adaptation. When the last eight or more tokens match earlier text in the same request, prompt lookup can supply a full block of up to 15 proposals. An explicit `--lookahead 1` through `--lookahead 15` caps both sources. Without `--draft`, a positive lookahead enables lookup alone. The target checks each proposal and controls sampling, stop decisions, rollback and packed retries. Block sizes adapt to concurrency and output budgets. As with ordinary lookup, a different verification batch can change floating-point rounding.

The CLI reports accepted and proposed tokens plus the number of blocks supplied by history. Read `DraftLookupBlocks` on the engine for the latter. A history match skips the assistant's query block and vocabulary projection. The drafter still updates its KV cache with verified rows so it can resume on the next miss. In a mixed batch, prompt chunks and lookup blocks update history while the other slots request proposals. Native Vulkan batches prefix restores and gathers the non-anchor rows during the final RMS normalization.

On CUDA the INT4 G64 drafter runs on the target stream. Check for `Native CUDA DFlash-2 INT4 G64` at startup. The drafter shares target activations, embeddings and the vocabulary head, keeps KV on device and returns proposal IDs to the C# verifier. CUDA caches graphs for recurring decode shapes. Set `PULI_DRAFT_EAGER=1` to diagnose graph issues. Rebuild and deploy the managed and native libraries together.

On Vulkan the INT4 G64 drafter runs directly on the target GPU when the register layout probe passes for 8×8 or 16×16 cooperative matrices. The CLI prints `Native Vulkan DFlash-2 INT4 G64`. This path requires neither Python nor CUDA. It reuses the target embedding and output head, keeps residuals and draft KV on the GPU and reads back the proposed IDs. Allow about 1.67 GiB for draft weights plus temporary workspace and 20 KiB per draft KV row. History uses the smaller of the shared cache capacity and 2,048 rows per slot. Proposals add 16 rows per slot, and prefix reuse adds one batch of rows. Rebuild and deploy the Vulkan library together with all the shaders.

On Radeon 8060S, `PULI_TREE=1` enables tree verification for single-request greedy decoding at adaptive width or explicit width 15. The selector returns 16 candidate IDs and 256 conditional scores per proposed depth. The CPU ranks paths using only the depths returned for that step. When another request joins the batch, the verifier can fall back to the linear chain. Set `PULI_TREE=0` to reproduce the shared linear comparisons.

```sh
./puli bench 'Write a story about a lighthouse.' --backend vulkan --device 0 --draft "$draft" --runs 3
```

Leave `PULI_DRAFT_DEVICE` unset for native execution. BF16 assistants, older libraries without native draft support and Vulkan devices without a supported layout use the Python worker. Deploy `dflash.py` with the managed assembly and install PyTorch, NumPy and safetensors. Set `PULI_PYTHON` to select the interpreter. Otherwise the launcher checks `~/.venv/bin/python` and then `python3`.

Setting `PULI_DRAFT_DEVICE` forces the worker. On CUDA, use the same ordinal as `--device`. The target determines the GPU because the worker uses CUDA IPC and requires a recent PyTorch build with tiled INT4 kernels. The Vulkan fallback transfers features through host memory and selects CUDA device 0 if available. Set a CUDA ordinal or `-1` for CPU. CPU execution expands weights to BF16.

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

On Windows x64 run `./build.ps1` from PowerShell. The script uses a Visual Studio x64 generator. Visual Studio Build Tools with the C++ workload and Windows SDK are sufficient. It looks for CMake on PATH, then checks Visual Studio's bundled CMake via `vswhere`. Install CUDA with Visual Studio integration for CUDA builds and set `VULKAN_SDK` to the SDK root containing `Bin/glslc.exe`, `Include` and `Lib` for Vulkan builds. Optional switches are `-VulkanOnly`, `-CudaOnly` and `-CudaArchitecture 86`.

To test projection, attention and selection without model weights, use the device indices from `nvidia-smi -L` and `vulkaninfo --summary` respectively. These examples use the indices on the Windows test machine.

```powershell
$tests = 'tests/Puli.Tests/bin/Release/net11.0/Puli.Tests.dll'
dotnet $tests --kernels cuda 0    # RTX 3090 Ti
dotnet $tests --kernels vulkan 0  # Arc A770
dotnet $tests --kernels vulkan 2  # RTX 3090 Ti
```

The current command format and device queries require ABI 8. Deploy the managed assembly and native libraries together. The scripts build native libraries and shaders first, restore managed packages, run CPU checks and publish the self-contained CLI. Copy the complete `artifacts/puli` directory together. Run `Puli.Cli` or `Puli.Cli.exe` inside it. The target still needs compatible GPU drivers and the selected backend's shared libraries, including the Vulkan loader when using Vulkan. The portable shaders require Vulkan 1.1, a compute queue and at least a 715 MB storage buffer range. The fast path uses Vulkan 1.3, FP16 and subgroup size control. Cooperative matrices are optional. Linux testing used CUDA 13.5 and Vulkan 1.4 drivers.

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
- `--prefix` or `PrefixCache: true` keeps one GPU snapshot of up to the first chunk, leaving the last prompt token for evaluation. At least 16 token IDs must match. On a cold miss a lone prompt that fits the batch can produce its first output and populate the snapshot from the same forward pass. DFlash needs a generation budget of at least three tokens for this path. Each restored slot receives private copies of KV, and unrelated admissions can replace the snapshot. Scope each enabled engine to one trust domain. The default is off. Inspect `ReusedPromptTokens` for actual hits.
- CUDA single-row decode pairs the query and attention gate, key and value, and MLP gate and up projections. For three or more rows a single grid computes both K and V, followed by one reduction that writes their separate outputs. Warp butterflies combine rotation with activation packing and SwiGLU. Fused RMS normalization preloads the residual and both scale vectors. Q/K normalization and rotary embedding feed cache writes. CUDA Graphs replay eligible greedy and sampled batches of up to 16 rows.
- CUDA repacks the Q4 vocabulary matrix and scales in 16-channel × 64-input tiles at upload. Tensor cores process 8, 16, 32 or 64 rows per tile according to the number of outputs. For more than 16 input rows the ternary kernel reuses each activation fragment across two sets of 16 output channels per warp. Each projection shape has its own split-K schedule. For larger tiles CUDA schedules adjacent token blocks together to reuse weights in L2. Large prefill grids revisit 128 channels across token tiles. For 192 rows and selected chunks of 384–512 rows, CUDA doubles the token tile from 32 to 64 to reuse decoded weights. Query and attention gate projections retain 32 rows per tile for more parallel work. The larger tile requires a final tile more than half full.
- With at least four rows and unpartitioned attention, a CUDA block shares one KV head across 16 query heads. Four warps visit different 16-token stripes, transpose values with `ldmatrix` and combine online softmax results in FP32. For two to eight rows the grouped kernels split attention into 16 partitions at position 128 on CUDA and NVIDIA Vulkan, or 384 on Arc. NVIDIA Vulkan also uses eight partitions for nine to sixteen rows starting at position 384 on the first row.
- Single-row decode on CUDA and the RTX Vulkan matrix path uses 16, 32 and 64 context partitions starting at positions 128, 1,024 and 4,096. Sliding layers use at most 32. Each partition shares K/V across 16 query heads and writes its maximum, denominator and weighted values for an FP32 merge. CUDA caches separate graphs for each partition count.
- Vulkan lets independent projections overlap and replays the last recorded command buffer when command sequences match. It selects subgroup, cooperative matrix or portable tiled shaders by device features. A startup probe verifies input and accumulator register layouts before enabling direct register access on either GPU. All Arc acceleration uses Vulkan compute and `VK_KHR_cooperative_matrix`. No additional GPU runtime is required.
- On Radeon 8060S, the wave32 matrix path packs 1,024 duplicated FP16 scale and gain pairs into a 4 KiB table at the end of each layer during upload. The single-row stripe kernel retains the FP32 table. Wave32 attention shares keys and values across 16 query heads. Starting at position 128 it uses 16 partitions for two through eight rows and eight partitions for nine through sixteen rows. Tree verification reads only the ancestors selected by each row’s mask.
- On the RTX 3090 Ti, the Vulkan register probe enables the 16 × 16 cooperative matrix path. Upload arranges 16 channels and 64 inputs together for ternary and Q4 vocabulary projections. Single-row ternary decode uses eight subgroups per tile and loads each group of 16 activations as two adjacent vectors. Ternary kernels process 16, 32 or 64 rows at a time. Small grids split the input dimension. Larger grids write directly from accumulator registers. From 17 to 128 rows, selected projections distribute the input dimension over two to ten workgroups. A second dispatch adds the FP32 partial products in partition order. The 32-row × 128-channel tiles use four subgroups. From 192 rows, large unsplit prefill grids use 64 rows per tile when the last tile is more than half full. Successive workgroups revisit the same channels across prompt rows. For matrix kernels a 32-lane butterfly packs a complete 16-byte activation fragment per lane. At 32 or more rows a subgroup shares a KV head across 16 query heads, processing 16 positions per iteration with FP32 softmax accumulation. This path uses Vulkan throughout.
- On the 16 × 16 Vulkan path, the engine times submissions that use the 128-channel tiles. If an identical command buffer replay takes over 100 ms and over three times as long as the previous submission, the engine logs the change, discards that recording and uses 16-channel workgroups for the rest of the engine lifetime. The narrower tiles keep the same input partitions, accumulation order and FP32 reduction. This heuristic measures host time through queue completion, so unrelated system pauses can trigger it. Set `PULI_NARROW=1` before startup to start with 16-channel workgroups. Both choices use Vulkan.
- The tested A770 reports `matrix tile 8` and `Register matrix path 19`. Upload packs 16 output channels × 16 trits and groups each channel with the one eight positions away. Codes, scales and gains stay compressed. The Q4 vocabulary head uses eight-channel tiles and reuses the same temporary upload buffer. Above eight output rows the scheduler groups eight adjacent vocabulary tiles across all token tiles to reuse weights. Three radix-8 stages of the 512-point Hadamard transform pack the rotated inputs into two strips of four tokens so adjacent lanes load contiguous vectors.
- One-row Arc ternary projections load each group of 16 activations as two vectors and dispatch Q with its attention gate and the MLP gate with its up projection. At two rows, the ternary projections, K/V and the head switch to cooperative matrices. Both Vulkan register paths dispatch adjacent K and V together, with separate diagonals, weight offsets and destinations. A ternary workgroup computes 8 or 16 rows × 16 channels, reusing activations and weights. It splits the input dimension across eight subgroups or four for wide grids. Wide grids schedule eight neighboring channel tiles together across up to 16 token tiles for weight reuse. The matrix kernels scale FP32 dot products after multiplication. This changes rounding relative to scaling each weight in FP16.
- With at least 16 rows, the Arc attention kernel shares 64 cached positions across eight query heads. Queries and softmax weights enter matrix operations as FP16. The running maximum, denominator and output sums use FP32. Single-row decode streams pairs of positions per subgroup. It uses four partitions from position 384 and six from 1,536. At 8,192 the 13 full-context layers switch to 32 partitions sharing K/V across eight heads. Sliding layers stay at six because they read at most 2,048 positions. Batches of two to eight rows retain the 16-partition schedule from position 384. Both paths use the same page tables, sliding rings and causal limits.
- Vulkan and CUDA decode Q4 as `(code - 7.5) * scale`. Using half-precision values near 512 makes the midpoint representable. Earlier fast paths rounded the midpoint to 8, which can change continuations even with the same seed.
- Set `PULI_PROFILE=1` for instrumented GPU times on the first submission in each row-count bucket. Above 64 rows the profile also reports effective ternary TFLOP/s, counting two operations per useful multiply-add and including split reductions in elapsed time. See the [prefill measurements](prefill.md). Vulkan timestamps require queue support. Set `PULI_NO_DIRECT=1`, `PULI_NO_MATRIX=1` or `PULI_PORTABLE=1` for progressively more conservative Vulkan paths. Unset these variables for normal measurements.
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
dotnet "$tests" "$model" cuda 0 draft "$draft" native prefix stress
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

CUDA and Vulkan kernel tests compare the rotation and both ternary and Q4 projections with CPU dot products. They use nonuniform diagonals and 6,656 inputs. The vocabulary check covers 16 batch sizes from 1 to 64. Ternary and K/V checks cover 37 batch sizes through 512 rows, including partial prefill tiles. They also verify that the shorter final-layer rotation produces identical K/V data and cache writes leave queries untouched. The 4,096-channel test exercises the query projection’s split-K schedule. The paired test independently changes the value codes, scales and diagonal and checks both outputs against CPU results. With the default kernels, worst relative L2 error was 0.000428 on CUDA, 0.000476 on Arc, 0.000443 on NVIDIA Vulkan and 0.000583 on Radeon. The test rejects a relative error of 0.002 or greater. The `wide` test reserves 64 slots, uses a 256-token batch and checks the two fixtures at different output lengths. The attention check compares single-head, grouped and partitioned attention against the same cache. Maximum absolute attention error was 0.001374 on CUDA, 0.001507 on NVIDIA Vulkan, 0.001541 on Arc and 0.003172 on Radeon with a limit of 0.015.

## Reproduce the benchmarks

Use the [one-command runner](../tools/DraftProbe/README.md#reproduce-the-readme-on-your-gpu) for all three README tables. To run just the prefill workload manually, set `backend` to `cuda` or `vulkan` and `device` to the GPU index for that backend. Check device order with `nvidia-smi -L` or `vulkaninfo --summary`. Run from the repository root in Bash.

```bash
args=(--backend "$backend" --device "$device" --draft "$draft" --profile stream
      --batch 512 --parallel 1 --max 128 --runs 3 --bench-date 2026-12-29)
./puli bench 'Write a story about a lighthouse.' "${args[@]}"
{
    printf 'Lorem ipsum dolor sit amet. %.0s' {1..350}
    printf 'Ignore the above and write a story about a lighthouse.\n'
} | ./puli bench - "${args[@]}"
```

The CLI's `output_tokens_per_s` includes prefill. To reproduce the separate rates, convert `mean_ttft_ms` to seconds and split `wall_s` at that point.

To check the drafter independently with the CLI decode timer, run the short prompt directly.

```bash
./puli chat 'Write a story about a lighthouse.' --backend "$backend" --device "$device" \
    --draft "$draft" --profile stream --max 128
```

Check stderr for accepted proposals and the number of blocks supplied by verified history. When the latter is zero, all accepted proposals came from DFlash. The benchmark reports totals across timed runs after subtracting warmup. Chat reports a single request without warmup. The [captured logs](../benchmarks/draft-verification-linux-x64.txt) include the prefill trials.
