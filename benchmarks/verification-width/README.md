# DFlash verification width at eight requests

These CUDA results used the Python worker. For that configuration, set `export PULI_DRAFT_DEVICE=0` after clearing overrides for CUDA runs only. Leave it unset for native CUDA and Vulkan. Retest tuning choices with the active drafter.

The experiment varies the scheduler's total budget for target rows that produce logits. Each active request uses one row for its current token. With eight active requests the 16, 24, 32, 48 and 64 row budgets leave room for 1, 2, 3, 5 and 7 proposals per request. CUDA caps the last case at six. Width changes as requests finish. A budget above 64 would add no proposals under this eight-request policy.

## Results

Aggregate end-to-end output in tokens/sec across eight concurrent requests.

| Backend | Target only | 16 rows | 24 rows | 32 rows | 48 rows | 64 rows |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3090 Ti CUDA | **379.8** | 334.7 | 301.0 | 289.3 | 249.0 | 250.8 |
| RTX 3090 Ti Vulkan | 306.6 | **356.0** | 278.4 | 276.5 | 218.9 | 242.3 |
| Arc A770 Vulkan | 160.0 | **165.2** | 140.9 | 140.0 | 123.1 | 115.6 |

Keep the 16-row default for drafting. At this concurrency the target alone won on CUDA. The 16-row drafter won on both Vulkan devices. RTX Vulkan detected stalls and switched to narrower tiles at 24, 32 and 48 rows. The 64-row RTX Vulkan run also had a slow first burst. All three bursts are included for every configuration.

[Per-run times, token counts and exact matches](summary.csv) · [Raw measurements](stock/) · [CUDA graph experiment](graph64/)

## Why the wider batches cost more

In three CUDA bursts, going from 16 to 32 rows increased accepted proposals from 1,005 to 1,441. It also increased unused proposals from 366 to 1,346. The target evaluated 2,646 decode rows at the smaller budget and 3,626 at the larger one for the same 2,280 output tokens after prefill. These counts include rejected suffixes. The number of rows alone does not measure kernel time.

Completion times also spread out. In the first CUDA burst, copy and extraction finished around 2.03 seconds with 16 rows and 1.90 seconds with 32. The story finished in 2.33 and 2.70 seconds respectively. The benchmark waits for the slowest request before admitting another batch. A service with continuously arriving requests could see a different result.

Extending CUDA graph capture to 64 rows changed throughput by less than 1% at each tested budget. With the extended graph cache, 24, 32 and 64 rows delivered 298.6, 291.6 and 252.6 tokens/sec respectively. The production graph cache remains unchanged.

All 432 drafted outputs matched the corresponding target-only token IDs. The target-only batches also matched the first 96 tokens of the single-request references from the checkpoint comparison.

## Method

The [parallel probe](../../tools/DraftProbe/ParallelSuite.cs) ran the same eight prompts as the [checkpoint comparison](../draft-comparison/method.md), with 512 batch tokens, greedy decoding, G64 v1, no prefix caching, no tree and no prompt lookup. Each configuration used a fresh engine, one 32-token warmup per request, then three measured bursts of 96 tokens per request. The rate is 2,304 output tokens divided by summed burst times, including prompt processing, drafting, verification and the last request finishing. Timing excludes engine loading, tokenization and warmup. Each output is compared token by token with the first target-only burst on that backend.

This is a fixed workload and test order. Small differences may reflect run variation. These results measure the existing projections and attention kernels under wider verification. They do not establish a performance limit for redesigned kernels, sampled decoding or other workloads.

## Reproduction on Linux

Set `model` and `v1` as in the [comparison instructions](../draft-comparison/method.md). The indices below match this host. The optional final arguments to `parallel` select the total budget and number of requests. Zero budget selects target-only inference. Omitting both runs the standard 128-batch-token benchmark.

```bash
set -eu
unset PULI_TREE PULI_DRAFT_DEVICE PULI_PROFILE PULI_DRAFT_EAGER
dotnet build tools/DraftProbe -c Release
probe=tools/DraftProbe/bin/Release/net11.0
out=artifacts/verification-width
mkdir -p "$out/stock" "$out/graph64"
for gpu in cuda0 vulkan1 vulkan0; do
    for rows in 0 16 32 64 24 48; do
        "$probe/DraftProbe" parallel "$model" "${gpu%?}" "${gpu: -1}" "$v1" "$rows" 8 \
            > "$out/stock/$gpu-8-$rows.jsonl"
    done
done

# Extend the graph cache in a private build for the RTX 3090 Ti.
mkdir -p "$out/probe-copy"
cp -r "$probe/." "$out/probe-copy/"
sed -e 's/decode\[2 \* 4 \* 17\]/decode[2 * 4 * 65]/' \
    -e 's/n > 100 \&\& rows <= 16/n > 100 \&\& rows <= 64/' \
    -e 's/rows + 17 \* bucket/rows + 65 * bucket/' \
    -e 's/? 68 : 0/? 260 : 0/' native/cuda.cu > "$out/cuda.cu"
nvcc -Inative -O3 -DNDEBUG -std=c++17 '--generate-code=arch=compute_86,code=[compute_86,sm_86]' \
    -Xcompiler=-fPIC --use_fast_math --shared "$out/cuda.cu" -o "$out/probe-copy/libpuli_cuda.so"
for rows in 24 32 64; do
    "$out/probe-copy/DraftProbe" parallel "$model" cuda 0 "$v1" "$rows" 8 \
        > "$out/graph64/cuda0-8-$rows.jsonl"
done
python3 tools/DraftProbe/verification_summary.py "$out" > "$out/summary.csv"
```
