# Prefill tuning checklist

Measured against `1bfc75a` with Loyal-Puli-1.5-30B on Linux. ABI 8 passes a workspace offset to both native backends. Rebuild the managed runtime, native libraries and shaders together.

## Results on the RTX 3090 Ti

| Backend, 512 rows | First chunk K/V before → after (ms) | Median time to first token before → after (ms) | Prefill before → after (tokens/s) |
| --- | ---: | ---: | ---: |
| CUDA | 4.329 → 2.597 | 1,151.05 → 1,139.66 | 1,972 → 1,992 |
| Vulkan | 5.758 → 4.770 | 1,158.57 → 1,159.26 | 1,959 → 1,958 |

Vulkan K/V took 17% less time. Full-prompt Vulkan timings differed by less than a millisecond, within the variation between runs.

Run the following on each revision with the same model and CUDA architecture. The benchmark used a warm model, one 2,270-token prompt, five timed runs, one generated token, no draft and no prefix reuse. The first chunk uses diagnostic timestamps during warmup. The table uses the median of the five subsequent TTFT measurements. Small end-to-end differences can vary between runs.

```bash
./build.sh -DCMAKE_CUDA_ARCHITECTURES=86
PULI_PROFILE=1 RUNS=5 tools/benchmark-prefill.sh cuda 0 512
PULI_PROFILE=1 RUNS=5 tools/benchmark-prefill.sh vulkan 1 512
```

## Workspace reuse

All target paths use the same layout, including portable Vulkan and verification with DFlash. Attention stores Q, K, V and gated output in the space that the MLP later uses for its up projection. Split attention and projection reductions finish before the next operation reuses their scratch. The vocabulary head and selection run last and can overwrite both MLP buffers and the reduction area. The residual, rotated inputs, KV cache and persistent draft features stay separate.

For a 512-row batch with four slots and no drafter, the requested workspace sizes below follow from the buffer dimensions in `Forward.cs` and the native allocation bounds. They exclude weights, persistent caches, staging buffers and driver allocation rounding.

| Path | Previous MiB | ABI 8 MiB |
| --- | ---: | ---: |
| CUDA | 199.2 | 164.0 |
| Vulkan with split projection scratch | 189.7 | 162.5 |
| Vulkan without split projection scratch | 183.2 | 158.0 |

## Investigations

- [x] **Matrix throughput.** Ternary projections took 201.5 ms of the first 512-row chunk after tuning. The profiler now totals twice the product of the actual row count, input width and output width of each ternary command. Dividing by elapsed projection time gives 124.6 effective TFLOP/s here. This includes unpacking and reductions. Direct hardware utilization counters were unavailable.
- [x] **Larger tiles.** In a synthetic CUDA sweep at 512 rows, a 64-token × 128-channel tile took 970 µs on the 6,656 × 19,968 projection. Widening to 256 channels took 1,096 µs. Extending to 128 tokens at 128 channels took 1,102 µs and spilled registers. Keep 64 × 128 on large MLP grids and 32 × 128 for Q and its gate.
- [x] **Unpacking overlap.** Explicitly fetching the next packed weights and metadata ahead of the MMA loop left the first chunk around 202 ms for ternary projections. Changing loop unrolling, vectorizing rotation stores and grouping four rotations per block gave no consistent end-to-end win.
- [x] **CUDA partial sums.** The main 512-row ternary projections already write directly to their destinations. Above 160 rows the new policy reduces the previous 16 partial matrices per output. Shorter batches retain their previous schedule. In a warm synthetic 512-row sweep, 4, 5, 6 and 16 splits took about 46, 44, 60 and 76 µs including the merge. Each 32-row tile launches eight blocks per split. Capping the total at 640 blocks gives 5 splits at 512 rows and 10 at 256. This changes FP32 summation order, so bitwise identity across versions is not guaranteed.
- [x] **Vulkan K/V.** NVIDIA's verified matrix path uses a single subgroup for each 32-row × 16-channel tile at 384 rows and above. This removes shared reduction traffic. Short tails keep the original kernel. Arc's 16 subgroups took 12.3 ms against 13.8 ms for eight and 17.0 ms for four, so Arc keeps its original reduction. Both backends can change floating-point summation order.
- [x] **Vulkan ternary layouts.** On the RTX 3090 Ti, forcing 32-row Q and gate tiles increased median TTFT from 1,162 to 1,187 ms. On the Arc A770, 1, 2 and 8 subgroups failed to beat the current 4 on the large grid. Doubling the Arc token tile to 32 also slowed projection time. Keep the existing ternary shaders. No discrete RDNA device was available.
- [x] **Attention fusion.** CUDA grouped attention already combines QK, online softmax, value accumulation and sigmoid gating. It took 6.8 ms in the first chunk. The next projection needs a separate diagonal and a 512-element Hadamard transform spanning four 128-element heads. Folding it into the existing per-head output loop would require additional cross-warp exchange. Kept this boundary after reviewing the data dependencies. Attention costs grow with history.
- [x] **Correctness.** Projection checks include partial tiles at each new split count, compare against a CPU reference and require paired K to match standalone K exactly. CUDA fixture generation and retrieval across positions through 8,192 passed. The 2,270-token retrieval prompt produced identical raw output before and after the change. Compute Sanitizer reported zero memory errors for paired K/V and its merge. Native DFlash, mixed prefill and 64-request bursts passed on CUDA and both Vulkan devices. Vulkan kernel checks also passed with each of `PULI_NO_DIRECT`, `PULI_NO_MATRIX` and `PULI_PORTABLE` on the RTX 3090 Ti and Arc A770.
