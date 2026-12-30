# CUDA DFlash on the RTX 3090 Ti

The same Linux machine ran the pinned G64 v1 checkpoint with greedy decoding, prompt lookup off and prefix reuse off. The worker control used PyTorch 2.14.0+cu130 and CUDA IPC. The native run used commit `a2035f1` with the Python interpreter disabled for inference. Both ran on device 0. [Environment and checkpoint hashes](../dflash-environments.json)

The single-request suite pools generation across eleven tasks and three passes. Parallel figures are aggregate tokens/sec across simultaneous requests, using the median of three passes over eight mixed prompts. End-to-end figures include prefill and the slowest completion. At sixteen requests the verification budget leaves no room for proposals, so that case measures target execution.

| Workload | Worker tok/s | Native tok/s | Change |
|---|---:|---:|---:|
| Target only, control | 85.4 | 85.6 | +0.2% |
| Single, adaptive | 184.7 | 208.2 | +12.7% |
| Single, width 15 | 152.7 | 194.3 | +27.2% |
| 2 requests, generation | 236.2 | 275.0 | +16.4% |
| 2 requests, end to end | 187.8 | 212.9 | +13.4% |
| 4 requests, generation | 360.4 | 432.7 | +20.1% |
| 4 requests, end to end | 263.6 | 306.4 | +16.2% |
| 8 requests, generation | 473.7 | 585.4 | +23.6% |
| 8 requests, end to end | 324.1 | 377.7 | +16.5% |

The worker baseline was collected during development before the final native-only projection tuning. The target and worker use the same kernels in both builds. The drafter can rank candidates differently after rounding, so compare final target IDs as well as proposal counts.

[Reproduce both paths](../../tools/DraftProbe/README.md#read-and-share-results) or regenerate the individual summaries from the repository root.

```bash
python3 tools/DraftProbe/suite_summary.py benchmarks/{cuda-draft-worker/,}dflash-suite-cuda0.jsonl
python3 tools/DraftProbe/parallel_summary.py benchmarks/{cuda-draft-worker/,}dflash-parallel-cuda0.jsonl
```

## When does drafting beat the target alone?

This separate test used the same native kernels with a 512-row batch, a 16-row verification budget and 96 output tokens per request. Each concurrency level runs three bursts with rotating prompts. Throughput includes prefill and divides total output by total burst time. The [raw timings and token checks](summary.csv) compare each request against both a single-request reference and the same burst without DFlash.

| Requests | Target only tok/s | Native DFlash tok/s | Change |
|---:|---:|---:|---:|
| 4 | 233.7 | 304.4 | +30.3% |
| 6 | 312.4 | 342.2 | +9.5% |
| 8 | 376.4 | 400.8 | +6.5% |

All 54 drafted outputs matched both references. Drafting helped through eight active requests on this mix. The earlier worker cutoff at six would skip useful proposals here.

Use the [model paths](../draft-comparison/method.md#reproduction) for `model` and `v1` and a Release build of DraftProbe.

```bash
unset PULI_TREE PULI_PROFILE PULI_DRAFT_DEVICE PULI_DRAFT_EAGER
out=artifacts/native-crossover
mkdir -p "$out"
for mode in 0 1; do
    tools/DraftProbe/bin/Release/net11.0/DraftProbe crossover "$model" cuda 0 "$v1" "$mode" 4 6 8 > "$out/cuda0-$mode.jsonl"
done
python3 tools/DraftProbe/bypass_summary.py "$out" --pair cuda0
```
