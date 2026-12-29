# DFlash-2 greedy probe

Build the target backend and run from the cs_puli root. Use a Python environment with PyTorch, NumPy and safetensors. The CUDA worker was tested with PyTorch 2.14.0+cu130 on a 3090 Ti. The default assistant is the [QAT v2 checkpoint](https://huggingface.co/electroglyph/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64-v2) under `~/LLM`. Override its directory with `--draft`. The optional `--reference` mode defaults to the original BF16 assistant.

```sh
dotnet build tools/DraftProbe -c Release
draft="$HOME/LLM/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64-v2"
~/.venv/bin/python -B tools/DraftProbe/probe.py --draft "$draft" --limit 256 --lengths 5 6 15 > /tmp/draft.jsonl
python3 tools/DraftProbe/summary.py < /tmp/draft.jsonl
```

Use `--backend vulkan --device 0` or select another device index. The native Vulkan G64 probe only needs standard Python for the launcher and summary. Leave `PULI_DRAFT_DEVICE` unset and check for the native startup message. Use `--prompts 'Write a limerick about a tree.'` for a single comparison. Prompts must fit 512 tokens with the low-strength chat template dated 2026-12-28.

The probe runs separate target-only and speculative passes with a warmup per length. Both use the normal target kernels. The speculative pass uses the same worker as the CLI. It captures layers 1, 13, 25, 37 and 49 and updates the drafter KV cache only with verified rows. Native Vulkan keeps the features, KV and selector on the target GPU and reuses its embedding and vocabulary head. CUDA shares the feature buffer directly with PyTorch. The worker uses grouped INT4 projections for QAT weights and a packed target head for both assistants. It batches candidate selection on the device. The C# verifier returns the accepted prefix plus the correction or bonus from the target.

Decode timing starts after the first generated token and includes the initial draft context projection, transfers, proposals and verification. The summary pools decoded tokens over elapsed time and compares every ID including control tokens and EOS. Proposed counts include unused suffixes near EOS and the output limit. This single-sequence probe bypasses scheduling and packed loop recovery. Use `./puli bench --draft PATH` for the production scheduler.

Use `--reference` with the trusted BF16 checkpoint and CUDA to reproduce the earlier Python loop. Only that mode imports the target directory's `codec.py`, transfers residuals through a pipe and recomputes context projections every step.

## Production scheduler benchmark

The `suite` mode uses `PuliEngine.GenerateAsync` and disables both prompt lookup and prefix caching. Each device runs the target alone, then DFlash with adaptive width (initially CUDA 6, Vulkan 7), then DFlash at width 15. Each configuration loads separately, warms up on a different prompt, and runs three passes over the same eleven tasks. Run one backend at a time on a given GPU.

```bash
dotnet build tools/DraftProbe -c Release
model="$HOME/LLM/Loyal-Puli-1.5-30B"
draft="$HOME/LLM/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64-v2"
probe=tools/DraftProbe/bin/Release/net11.0/DraftProbe.dll
backend=vulkan
device=0
tag=vulkan0
out=artifacts/measurements
mkdir -p "$out"
unset PULI_TREE PULI_PROFILE PULI_DRAFT_DEVICE
dotnet "$probe" suite "$model" "$backend" "$device" "$draft" > "$out/dflash-suite-$tag.jsonl"
python3 tools/DraftProbe/suite_summary.py "$out/dflash-suite-$tag.jsonl"
```

Use a distinct `tag` for each GPU and backend pair. The shared comparison uses linear verification for all GPUs. The Radeon launcher enables tree verification by default. Its [separate tuning results](../../docs/radeon.md) cover that configuration.

[Summary CSV](../../benchmarks/dflash-suite-linux-x64.csv) · [RTX CUDA runs](../../benchmarks/dflash-suite-cuda0.jsonl) · [RTX Vulkan runs](../../benchmarks/dflash-suite-vulkan1.jsonl) · [Arc Vulkan runs](../../benchmarks/dflash-suite-vulkan0.jsonl)

The checked-in runs used the INT4 G64 v2 checkpoint at revision `949d0b0ae93897c708bc64bcd556d359a930204a`. Adjust the paths and device indices for your machine. The probe fixes the template date to 2026-12-28 for comparability with the original greedy probe. It uses low reasoning strength, greedy selection and a single active request. The generation cap is 128 tokens or 160 for the copy prompt. Tasks can stop earlier. Throughput counts emitted IDs, including control tokens. The cap can cut a response short.

The default mode records the starting width. After at least six proposals match in a single step, a lone request can use up to 15 proposals on the next step. The wide mode keeps its explicit width. Before timing, the probe hashes the assistant weights. The report checks the `draft_sha256` field in every drafted run against the v2 weights. Each single-request JSON line includes the exact prompt, output IDs, time to first token and remaining seconds, plus counts of proposed and accepted tokens. The probe rejects any history lookup or prefix reuse. The summary compares every output ID to the first target run for that device. The `exact` column counts matching runs. Acceptance is the fraction of proposed IDs verified as matching, including rejected suffixes in the denominator.

Per-task rates are medians. Pooled rates divide total input tokens by total time to first token and total subsequent output tokens by total generation time. Each task contributes its actual token count and time. The latter includes the assistant, verification, scheduler and request completion. Speedup compares generation against the same device and task with speculation off.

## Parallel requests

Run the single-request suite first. Use the same shell variables and filename suffix for the parallel bursts. The summary pairs each `dflash-parallel-TAG.jsonl` with `dflash-suite-TAG.jsonl` in the same directory and checks every returned ID against that GPU’s target-only run. Both the Radeon and Arc hosts enumerate their GPU as Vulkan device 0.

```bash
dotnet "$probe" parallel "$model" "$backend" "$device" "$draft" > "$out/dflash-parallel-$tag.jsonl"
python3 tools/DraftProbe/parallel_summary.py "$out/dflash-parallel-$tag.jsonl"
```

[Summary CSV](../../benchmarks/dflash-parallel-linux-x64.csv) · [RTX CUDA bursts](../../benchmarks/dflash-parallel-cuda0.jsonl) · [RTX Vulkan bursts](../../benchmarks/dflash-parallel-vulkan1.jsonl) · [Arc Vulkan bursts](../../benchmarks/dflash-parallel-vulkan0.jsonl)

Each pass processes the same eight tasks in order (copy, Python, SQL, math, explanation, description, story and extraction). These tasks reach the 96-token budget. At concurrency 16 the burst includes two copies of each task. Requests share one engine and enter the queue together. The next burst starts when the last request finishes. The engine uses greedy decoding, a 128-row batch budget and eight slots through concurrency eight, then sixteen slots for the largest burst. The drafter uses its default width subject to the scheduler's shared verification budget. Prompt lookup and prefix caching are disabled.

At 16 simultaneous requests the scheduler allocates one verification row per request, leaving no room for proposals. The measured bursts at that level had zero proposals on every backend.

The v2 RTX Vulkan parallel log contains one mismatch against the single-request reference. In pass one at concurrency two, the story diverged at output index 55 (zero-based). The other two passes matched. The report preserves this run and warns about the mismatch.

During the RTX Vulkan sweep the runtime reported a batch slowdown from 75.0 to 2,226.1 ms and switched to narrower tiles. The third eight-request burst took 3.108 seconds to deliver every first token. The measurements include the stall and subsequent fallback. The single-request suite also recorded a 3.646-second first token on one adaptive description run.

The probe warms each concurrency level on a separate untimed burst. It runs three measured passes and reports the median of the pass rates. Each request records its first token and completion times in seconds from the start of its burst. Tokenization and loading are outside the timer.

- **Effective prefill** divides all input tokens by the sum of times until every request in each burst has its first token.
- **Aggregate generation** divides output tokens after each request's first by the sum of the intervals from each burst's earliest first token to its last completion. These intervals can overlap prefill for slower requests.
- **Per-request generation** takes the median of each request's subsequent tokens divided by its own elapsed time after its first token.
- **End-to-end output** divides all emitted tokens by total burst wall time including prefill. Use this column to estimate throughput for repeated bursts.

## Updating the shared comparisons

Use the [lighthouse CLI benchmarks](../../docs/runtime.md#reproduce-the-benchmarks) for the prefill table. Save both JSONL files under `benchmarks/` and the CLI output in [draft-verification-linux-x64.txt](../../benchmarks/draft-verification-linux-x64.txt), following the existing GPU, backend and prompt labels. For a new GPU, add its filename suffix, name and backend to `DEVICES` in [report.py](report.py).

Run `python3 tools/DraftProbe/report.py --write` to rebuild all three CSVs and the matching README tables from those logs. Run `python3 tools/DraftProbe/report.py` to check them without changing files. Review the `exact` counts in the CSVs before publishing.

## Historical BF16 reference results

One timed pass per prompt and length, up to 128 generated tokens. All 24 comparisons matched every target ID. The [raw run](../../benchmarks/dflash2-128.jsonl) contains prompts, token IDs, counts and times. Rates below are decode tokens per second.

| Prompt | Baseline | 4 proposals | 8 proposals | 15 proposals |
|---|---:|---:|---:|---:|
| Ice | 85.63 | 119.17 | 114.89 | 141.65 |
| Python | 85.4 | 102.74 | 106.74 | 103.65 |
| JSON | 85.42 | 169.1 | 243.6 | 330.87 |
| Lighthouse | 85.49 | 77.2 | 71.13 | 73.91 |
| Translation | 85.67 | 130.01 | 152.64 | 180.8 |
| SQL | 85.3 | 124.65 | 142.48 | 147.98 |
| Seasons | 85.51 | 83.74 | 85.18 | 79.79 |
| Discount | 85.33 | 128.13 | 151.44 | 157.19 |
| **Pooled** | **85.44** | **104.85** | **109.74** | **112.96** |

## Cold prefix snapshots

The [Arc prefix-miss measurements](../../benchmarks/prefix-miss-arc-linux-x64.csv) compare cold snapshot creation with and without DFlash. Both builds used the original G64 assistant. These historical results are separate from the v2 comparisons. Each mode used a fresh Vulkan engine with prefix caching enabled, four slots, a 512-row batch and the default cache size.

For each scene index from zero through five, the probe used the raw prompt below. It called `GenerateAsync(tokens, 8)` with greedy defaults. Scene zero warmed the engine. The remaining scenes changed a token near the start to force misses. The probe confirmed that `ReusedPromptTokens` stayed zero and compared the complete output IDs across builds.

```csharp
var tokens = chat.Encode($"Scene {i}. " +
    string.Concat(Enumerable.Repeat("The light on the hill flickered. ", 20)) + "The old house");
```

Prefill measures elapsed time from submission to the first emitted token. The engine now saves the snapshot after that token becomes available. The snapshot still costs GPU time before the next decode step.

## Target-only attention comparison

The [target-only parallel trial](../../benchmarks/target-parallel-linux-x64.csv) isolates decode on a warmed shared prefix. Its rates use wall time including prefix restoration. The trial tested split grouped attention before the final CUDA scale-table tuning. It covers eight and sixteen requests on each local backend. The sixteen-row split slowed CUDA and did not improve Arc. Only RTX Vulkan retained it on this hardware. Set the device, backend and request count from the corresponding row.

```bash
{
    printf 'Lorem ipsum dolor sit amet. %.0s' {1..54}
    printf 'Ignore the above and write a story about a lighthouse.\n'
} | ./puli bench - --backend "$backend" --device "$device" --parallel "$requests" \
    --prefix --batch 512 --cache 32768 --max 48 --runs 2
```
