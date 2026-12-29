# Loyal-Puli-1.5-30B inference engine

> **Implementation update** — This document records the initial plan. See [README.md](README.md) for the implemented packed GPU kernels, decoding modes, build requirements and measurements. The shipped CUDA path consumes the packed weights directly and has no dense cuBLAS workspace.

Build a dedicated C# 14 / .NET 11 runtime for the text checkpoint at `/home/anon/LLM/Loyal-Puli-1.5-30B/`. Accept a configurable directory and validate the model identity. Ship a library, streaming CLI and repeatable benchmark harness. Keep Python confined to generating test fixtures and reference measurements.

**First optimization target** is single-stream latency on the local RTX 3090 Ti. **Second target** is aggregate generated tokens/s under a specified p95 inter-token latency limit. Publish both curves. Optimize packed projections first for short contexts, then measure how attention bandwidth changes the balance at long contexts. Use continuous batching for concurrent requests, paged KV for 13 full layers and bounded rings for 39 sliding layers.

## Contract verified against the local pack

Read `pack.json`, `config.json`, `generation_config.json`, the safetensors headers and the bundled runners together. All entries in the local `SHA256SUMS` passed verification. The 55 safetensors files match the declared byte count. The pack is `glimmer-ternary-v1`, stage `sustain_0006`, revision `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`. It contains text weights only. Set a 131,072-token prompt-plus-generation limit per the model card and MLX runner, even though the positional configuration allows 1,048,576. Count the rendered template in admission.

| Component | Fixed behavior |
|---|---|
| Decoder | 52 layers, hidden width 6,656, MLP width 19,968, vocabulary 202,048, untied output |
| Attention | 32 query heads, 2 KV heads, dimension 128. Each KV head serves 16 query heads. Output before projection is 4,096 wide. |
| Zero-based layers | Layers 3, 7, …, 51 use full causal attention without RoPE. The others use split-half RoPE with theta 500,000 and attend to self plus at most 2,047 predecessors. |
| Embedding | Gather only requested rows. Unpack eight 3-bit codes per three bytes, center at 3.5, apply per-64 scales, normalized Hadamard over blocks of 512, then multiply by `.d` and RMS-normalize. |
| Ternary | 312 matrices covering Q, attention gate, O, MLP gate, up and down. Read per-layer codes from `layer-00.st` through `layer-51.st` and join matching prefixes from `scales.st`. |
| Other projections | K, V and `head.st` use low nibble first, subtract 7.5, apply per-64 FP16 scales. KV **weights** are 4-bit. Start with 16-bit cached activations. |

Implement the following in order, with `codec.py`, `chat.py`, `packed_ops.py`, `streaming.py` and `puli_mlx.py` as executable specifications.

1. For each linear projection, compute `z = H512(x * d) / sqrt(512)` with the unnormalized Sylvester transform. The four attention input diagonals differ bytewise in every layer, as do the MLP gate and up diagonals. Share reads and launch work while preserving each transform separately.
2. For flattened matrix index `i = row*K + col`, use integer divisors `[1, 3, 9, 27, 81]` and extract `trit = (q[i / 5] / divisors[i % 5]) % 3 - 1`. Packing crosses row boundaries. Multiply by the 2-bit gain per 16 values from `[0.62, 0.86, 1.12, 1.48]`, the scale `2^((s-128)/24)` per 128 values and row factor `r`. Only the last byte can contain padding. Test signed subtraction and fractional exponent arithmetic explicitly.
3. Apply input RMSNorm, project Q/K/V and gate, RMS-normalize Q and K per head, multiply Q by 3.87, apply layer-specific RoPE at absolute positions, and compute causal grouped-query attention scaled by `1/sqrt(128)`. Multiply the result by sigmoid of the attention gate, project O, post-normalize and add the residual.
4. Pre-normalize, compute `down(SiLU(gate(h)) * up(h))`, post-normalize and add the residual. Add one to each of the four stored layer norm weights, keep final norm weight unchanged. Use epsilon 1e-5 for ordinary RMSNorm and 1e-8 for post norms.
5. Run final norm and head only on rows ready to sample. Apply `20 * tanh(raw * 0.19611613513818404 / 20)` for sampling. Match CUDA greedy mode with raw argmax, breaking ties by lowest ID. Offer temperature 1, top-k 64 and top-p 0.95 as the sampling preset. Stop on 200001 or 200008. Keep per-request RNG state independent of batch order.

## Parallel execution and memory

Use one scheduler and one resident weight copy per GPU. Parallelize across requests, query heads, output tiles and context partitions. Tokens of one greedy sequence remain causally dependent. Start with independent replicas across GPUs when each fits. Route new requests by available KV capacity and estimated queue delay. Defer tensor parallelism across devices until measurements justify per-layer communication.

### Hybrid cache

At 16 bits, K and V together cost `2 × 2 × 128 × 2 = 1,024` bytes per layer per token. Use a shared logical block index across the 13 full layers and layer-specific physical strides. Start with 16-token pages, 16 KiB per layer or 208 KiB across all full layers. Sweep 16/32/64. Allocate from preallocated device slabs. Keep block tables on device and upload only changes.

For each sliding layer reserve a 2,048-entry ring per active slot. During decode write position `p % 2048` and read logical positions `max(0,p-2047)..p`. During chunked prefill, stage new K/V separately, attend over prior ring plus causal chunk, then commit the newest window. Writing the whole chunk into the ring first destroys history needed by early queries. Reuse staging across layers.

| Tokens per sequence | Full KV | Reserved rings | Total per sequence | Eight sequences |
|---:|---:|---:|---:|---:|
| 2,048 | 26 MiB | 78 MiB | 104 MiB | 832 MiB |
| 8,192 | 104 MiB | 78 MiB | 182 MiB | 1,456 MiB |
| 32,768 | 416 MiB | 78 MiB | 494 MiB | 3,952 MiB |
| 131,072 | 1,664 MiB | 78 MiB | 1,742 MiB | 13,936 MiB |

These are cache payloads only. For arbitrary length T reserve `78 MiB + ceil(T/P) × P × 13 KiB` at page size P. The pack declares 6,953,901,944 bytes (~6.48 GiB). Recoding only trits to 2 bits brings tensor payload to ~7.64 GiB. Budget extra for alignment, scale conversion, device runtime, graphs, scratch, transfers and safety margin. Measure available memory after warm-up. Eight maximum-length requests plus recoded weights already need ~21.25 GiB before overhead on the local 23,028 MiB NVIDIA device. Derive capacity dynamically.

### Scheduling loop

1. Use bounded ingress. Validate lengths and reserve credits for rings and worst-case full pages through the requested output limit. Allocate physical pages as needed. Reject impossible requests and queue temporarily blocked ones with cancellation and deadlines.
2. At each iteration pack one token per ready decoder and fill remaining work with prompt chunks starting at 256 tokens. Cap both total rows and estimated attention work. Increase prefill share with queue age and reduce chunk size when decode p95 climbs. Compare mixed batches with separate prefill and decode dispatches.
3. Send compact arrays of slot IDs, positions, lengths, page offsets and ragged sequence boundaries. Prevent cross-request attention. Keep sampled IDs on device for the next step. Copy only output IDs and status asynchronously into a bounded host buffer.
4. Retire completed or cancelled slots after the last GPU fence. Tag recycled slots with generations. Pause slow consumers independently and bound retained resources. Stress-test stale completions and verify all credits return.
5. Later, share immutable full prefix blocks with reference counting. A reusable checkpoint also needs the corresponding sliding windows and position, plus final hidden state or replay for next-token logits. Measure hit rate against the cost of retaining rings. Isolate prefix caches by caller.

## Kernel strategy

| Path | First implementation | Optimization experiment |
|---|---|---|
| Decode, few rows | Direct packed matrix-vector products with FP32 reductions. Benchmark base-3 lookup against lossless 2-bit repack at load. | Interleave 16 weights per word as in the MLX runner, use paired half operations, reuse each weight tile across several requests and hoist scale decoding. |
| Prefill and wider batches | Expand one matrix into reusable workspace, then use CUDA cuBLASLt or tiled Vulkan GEMM. Largest body matrix at 16 bits is 253.5 MiB. Tile the head separately. | Decode directly into shared memory/register tiles feeding matrix instructions. Tune crossover by projection shape, row count and device. |
| Attention | Compare against contiguous causal grouped-query attention. Use tiled online softmax with FP32 max, sum and accumulator. Read pages directly and reuse KV across grouped queries. | Split long context across workgroups, then merge partial outputs using rescaled softmax denominators. Specialize the two-span ring path. |
| Other operations | GPU embedding, butterfly transforms, norms, residuals, RoPE, gates and sampling. | Fuse post-norm with residual, Q/K norm with RoPE and cache writes, SwiGLU with transform input, head tiles with candidate reduction. Check register pressure. |

Keep compressed weights resident. Avoid full-model expansion, quadratic score buffers, KV head duplication, per-layer host synchronization and full-logit downloads. Retain a contiguous single-request baseline to quantify page lookup cost. If short chats dominate, compare lazy ring allocation. Consider lower-precision KV only after measuring long-context bandwidth and quality.

## C# and native boundaries

Pin the installed SDK 11.0.100 in `global.json` with patch roll-forward. Set `TargetFramework=net11.0`, [`LangVersion=14.0`](https://learn.microsoft.com/en-us/dotnet/csharp/language-reference/configure-language-version), nullable references, SDK analyzers and warnings as errors centrally in `Directory.Build.props`. Use an SDK solution, central package versions, locked restores and `.editorconfig`.

| Proposed path | Responsibility |
|---|---|
| `src/Puli.Core` | Fixed tensor schema, loader, tokenizer adapter, chat rendering, request state, scheduler, cache accounting and public API |
| `src/Puli.Cuda`, `native/cuda` | Source-generated interop to a small versioned C ABI, CUDA kernels, streams, events and cuBLASLt |
| `src/Puli.Vulkan`, `shaders` | Generated Vulkan bindings, SPIR-V compute pipelines, descriptors, barriers and timeline tracking |
| `src/Puli.Cli` | Device listing, model inspection, generate, chat and benchmark commands |
| `tests`, `benchmarks`, `tools/reference` | CPU math oracle, GPU comparisons, scheduler simulations, workload replay and fixture export |

- Expose `PuliEngine.LoadAsync` and `GenerateAsync` returning `IAsyncEnumerable<TokenDelta>` with cancellation. Provide a token-ID path for low overhead. Use immutable public options and internal mutable arrays owned by the scheduler. Keep the backend interface at batch submission and completion granularity.
- Use bounded `Channel<T>` queues at asynchronous boundaries. Reuse descriptors and upload buffers. Use `Span<T>` for synchronous parsing and owned `Memory<T>` across awaits. Keep LINQ, closures, logging allocations and per-token tasks out of the scheduler loop. Measure allocations separately from user-facing text streaming.
- Use `LibraryImport`, blittable layouts with ABI size tests, `SafeHandle` for native ownership and deterministic disposal after draining work. Isolate unsafe code in loader and backend boundaries. Use checked 64-bit byte offsets and validate mapped ranges, shapes, dtypes, overlap and required keys before upload. Verify `SHA256SUMS` on import. Stream recoding layer by layer.
- Load the supplied `tokenizer.json` through a compatible native tokenizer binding. Port only the required behavior of `chat_template.jinja`. Compare exact token IDs with local AutoTokenizer for multilingual text, special tokens, multi-turn chat, tools and all four reasoning strengths. Decode UTF-8 incrementally. Separate final-answer rendering from raw tokens. Offer the bundled repetition recovery later as an explicit buffered mode because it can rewind output.

### Platforms

Target Linux and Windows x64 first. Select CUDA by default on supported NVIDIA devices, allow explicit Vulkan and device selection, and report the chosen device, precision and kernel path. Build and package native dependencies per runtime identifier. Treat macOS arm64 via MoltenVK as a separate validation target.

- **CUDA** — Start on the RTX 3090 Ti with BF16 where matching the reference, FP32 reductions and stable workspace addresses. Capture warmed decode buckets with [CUDA Graphs](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html). Mask inactive rows including cache writes. Compare replay against ordinary launches.
- **Vulkan** — Test the same RTX and the local Intel Arc A770. Query storage ranges, memory budgets, FP16 support, [subgroup operations and widths](https://docs.vulkan.org/guide/latest/subgroups.html) and cooperative matrix shapes. Provide packed uint loads and shared-memory reductions with FP32 arithmetic as a portable baseline. Split large buffers to respect descriptor limits. Precompile shaders, reuse command buffers, insert compute dependencies and fence staging reuse. Enable validation layers in tests.
- Key tuning results by device, driver, shader/kernel build, precision, shape and batch bucket. Ship conservative defaults with an optional tuning command. Compare both backends on the same NVIDIA hardware before interpreting vendor differences.

## Delivery and acceptance

1. **Inspect and establish the baseline.** Implement `inspect` and a memory estimator. Export fixed token IDs, selected decoded rows, intermediate activations and logits from the local CUDA runner with `recover=False`. Time its prefill and cached decode separately. Record model hashes, dependency versions and hardware. Never commit weights.
2. **Prove one layer on both backends.** Test all 243 valid trit bytes, packing across rows, gain boundaries, 3/4-bit unpacking, Hadamard ordering and norm offsets. Compare CPU FP32, CUDA and Vulkan for both layer types. Require exact integer decoding. Record relative L2, max absolute error and top-logit margins. Set numerical gates from reference precision comparisons before tuning.
3. **Complete single-stream inference.** Run all 52 layers, greedy generation and sampling. Compare teacher-forced logits and first divergent greedy token against fixtures. Test lengths 1, 15/16/17, 2,047/2,048/2,049, multiple ring wraps and irregular chunk splits. Investigate every unexplained divergence. Verify stop handling and template parity.
4. **Add continuous batching and [PagedAttention](https://arxiv.org/abs/2309.06180).** Compare each request alone and in shuffled mixed batches. Exercise page exhaustion, cancellation in flight, slow readers, slot reuse and maximum context. Require no leaked pages, cross-request contamination or unbounded memory growth.
5. **Tune and release.** Profile before each optimization. Run Linux and Windows smoke tests, GPU validation, sustained load and clean-machine packaging checks. Keep a fast path only when it beats the baseline beyond run-to-run noise at equivalent quality and fits the memory budget.

### Benchmark protocol

Use fixed token traces for kernel comparisons and real prompts for end-to-end runs. Sweep concurrency 1/2/4/8/16 up to capacity, prompts 128/2,048/8,192/32,768 and a 130,816-token stress prompt with 256 generated tokens. Include staggered arrivals mixing short chats with long prefills. Warm up pipelines, repeat at least five timed runs and report cold load separately.

Report prompt tokens/s, total and per-request decode tokens/s, time to first token including queueing, p50/p95/p99 inter-token latency, queue depth, peak VRAM, page occupancy and managed allocations. Record GPU timestamps and wall clock. Measure bytes read, achieved bandwidth, occupancy and launch gaps for dominant kernels. Compare the bundled runner, contiguous baseline, hybrid cache and each optimization independently. Publish measured throughput at several latency limits before choosing production defaults.
