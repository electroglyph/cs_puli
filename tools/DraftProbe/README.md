# DFlash-2 greedy probe

## Reproduce the README on your GPU

Run [benchmark.py](benchmark.py) from the repository root with Python 3.10 or newer. It builds the selected backend with `--build`, runs all three README workloads and writes a standalone Markdown report, CSVs, raw logs and environment details. It never edits the repository benchmark tables. The full sweep includes 16 slots and needs more GPU memory than a single chat. A run can take several minutes.

1. Install the [native build prerequisites](../../docs/runtime.md#build-from-source) for CUDA or Vulkan and the [.NET SDK](../../global.json). Native CUDA and Vulkan use only the Python standard library for the benchmark runner. For the optional Python worker, install GPU-compatible PyTorch, NumPy and safetensors. The runner uses `PULI_PYTHON` if set, then `~/.venv/bin/python` if present, then its own interpreter.
2. The reference tables use the [LoyalAI target pack](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B) and [G64 v1 assistant](https://huggingface.co/electroglyph/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64/tree/754662d2bdbd0ae561fa8602b3f3b250dbbffee8). Other checkpoints with the same tensor and configuration structure are accepted. If the reference files are already present, skip the download. Otherwise, with the Hugging Face CLI installed and model access configured, run the following commands in Bash or PowerShell.

```sh
hf download LoyalAI/Loyal-Puli-1.5-30B --local-dir "$HOME/LLM/Loyal-Puli-1.5-30B"
hf download electroglyph/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64 config.json model.safetensors --revision 754662d2bdbd0ae561fa8602b3f3b250dbbffee8 --local-dir "$HOME/LLM/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64"
```

3. Choose **one** command for the backend you want to measure. Check local device numbers with `vulkaninfo --summary` or `nvidia-smi -L`. Use `python` in place of `python3` as needed on Windows. Close other GPU workloads. Run one benchmark at a time on each GPU.

```sh
python3 tools/DraftProbe/benchmark.py --build --backend vulkan --device 0 --out artifacts/my-vulkan
python3 tools/DraftProbe/benchmark.py --build --backend cuda --device 0 --out artifacts/my-cuda
```

Use `--model PATH --draft PATH` for different checkpoint directories. The runner validates the target and assistant structures, records their actual SHA-256 values for run identification and rejects mixed checkpoints within a comparison. It does not require a particular training revision. It clears engine tuning overrides, including tree verification, profiling and draft-device routing. It keeps the normal 16-row budget with draft bypass off. The CLI prefill test fixes the template date to 2026-12-29. The scheduler workloads use 2026-12-28 to match the existing reference prompts.

Omit `--build` to reuse an up-to-date native build and published CLI. The runner still builds DraftProbe in Release mode. Omit `--out` to create a timestamped directory under `artifacts/benchmarks`. An existing destination is rejected to protect previous measurements.

### Read and share results

Open `README.md` in the output directory. The first table combines median prefill at both prompt lengths, pooled adaptive generation across the single-request suite and aggregate generation with eight concurrent requests. Compare concurrency levels within the parallel table because the single-request suite uses a different prompt mix. Check the exact-match counts and the backend, GPU, driver, checkpoint hashes, commit and execution path in `environment.json`. Driver detection is best effort. Inspect `suite.log` and `parallel.log` for kernel fallbacks. The two CLI logs retain the raw time-to-first-token measurements. Timing excludes model loading and tokenization. Use the end-to-end output column to compare concurrent workloads, since generation can overlap prefill.

Copy the entire output directory to share a run. No model files, GPU, .NET SDK or build tools are needed to regenerate the tables from those directories. The Python commands below use the same validators and table renderer as the shared report.

```sh
python3 tools/DraftProbe/benchmark.py --summarize artifacts/my-vulkan
python3 tools/DraftProbe/benchmark.py --compare artifacts/my-vulkan artifacts/my-cuda --out artifacts/comparison
```

To compare the two CUDA paths on one GPU, run the normal CUDA command first. Then run the following commands using the same build and checkpoints.

```sh
python3 tools/DraftProbe/benchmark.py --backend cuda --device 0 --cuda-worker --out artifacts/my-worker
python3 tools/DraftProbe/benchmark.py --compare artifacts/my-cuda artifacts/my-worker --out artifacts/cuda-comparison
```

The comparison accepts distinct combinations of GPU, backend and draft path from different machines. It checks checkpoint hashes, template dates, prompt order, input sizes, repetitions and device consistency. The CSV files include the single-request target-only control, acceptance counts and the full parallel sweep. A token mismatch is reported and retained. Throughput varies with drivers, power limits, clocks and other activity.

## Single-sequence diagnostic probe

Build the target backend and run from the cs_puli root. For BF16 or worker tests use a Python environment with PyTorch, NumPy and safetensors. The CUDA worker was tested with PyTorch 2.14.0+cu130 on a 3090 Ti. The diagnostic probe defaults to G64 v2 under `~/LLM`. The reference mode defaults to the original BF16 model. For the [QAT checkpoint](https://huggingface.co/electroglyph/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64), pass its directory explicitly.

```sh
dotnet build tools/DraftProbe -c Release
draft="$HOME/LLM/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64"
~/.venv/bin/python -B tools/DraftProbe/probe.py --draft "$draft" --limit 256 --lengths 5 6 15 > /tmp/draft.jsonl
python3 tools/DraftProbe/summary.py < /tmp/draft.jsonl
```

Use `--backend vulkan --device 0` or select another device index. The native CUDA or Vulkan G64 probe only needs standard Python for the launcher and summary. Leave `PULI_DRAFT_DEVICE` unset and check for the native startup message. Use `--prompts 'Write a limerick about a tree.'` for a single comparison. Prompts must fit 512 tokens with the low-strength chat template dated 2026-12-28.

The probe runs separate target-only and speculative passes with a warmup per length. Both use the normal target kernels. The speculative pass uses the same drafter as the CLI. It captures layers 1, 13, 25, 37 and 49 and updates the drafter KV cache only with verified rows. Each native backend keeps the features, KV and selector on the target GPU and reuses its embedding and vocabulary head. The optional CUDA worker shares the feature buffer directly with PyTorch. The worker uses grouped INT4 projections for QAT weights and a packed target head for both assistants. It batches candidate selection on the device. The C# verifier returns the accepted prefix plus the correction or bonus from the target.

Decode timing starts after the first generated token and includes the initial draft context projection, transfers, proposals and verification. The summary pools decoded tokens over elapsed time and compares every ID including control tokens and EOS. Proposed counts include unused suffixes near EOS and the output limit. This single-sequence probe bypasses scheduling and packed loop recovery. Use `./puli bench --draft PATH` for the production scheduler.

Use `--reference` with the trusted BF16 checkpoint and CUDA to reproduce the earlier Python loop. Only that mode imports the target directory's `codec.py`, transfers residuals through a pipe and recomputes context projections every step.

## Production scheduler benchmark

The `suite` mode uses `PuliEngine.GenerateAsync` and disables both prompt lookup and prefix caching. Each device runs the target alone, then DFlash with adaptive width (initially CUDA 6, Vulkan 7), then DFlash at width 15. Each configuration loads separately, warms up on a different prompt, and runs three passes over the same eleven tasks. Run one backend at a time on a given GPU.

```bash
dotnet build tools/DraftProbe -c Release
model="$HOME/LLM/Loyal-Puli-1.5-30B"
draft="$HOME/LLM/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64"
probe=tools/DraftProbe/bin/Release/net11.0/DraftProbe.dll
backend=vulkan
device=0
tag=radeon-8060s
out=artifacts/measurements
mkdir -p "$out"
unset PULI_TREE PULI_PROFILE PULI_DRAFT_DEVICE
dotnet "$probe" suite "$model" "$backend" "$device" "$draft" > "$out/dflash-suite-$tag.jsonl"
python3 tools/DraftProbe/suite_summary.py "$out/dflash-suite-$tag.jsonl"
```

Use a distinct `tag` for each GPU and backend pair. The shared comparison uses linear verification for all GPUs. The Radeon launcher enables tree verification by default. Its [separate tuning results](../../docs/radeon.md) cover that configuration.

[Summary CSV](../../benchmarks/dflash-suite-linux-x64.csv) · [RTX CUDA runs](../../benchmarks/dflash-suite-cuda0.jsonl) · [RTX Vulkan runs](../../benchmarks/dflash-suite-vulkan1.jsonl) · [Arc Vulkan runs](../../benchmarks/dflash-suite-vulkan0.jsonl) · [Radeon Vulkan runs](../../benchmarks/dflash-suite-radeon-8060s.jsonl)

The checked-in runs used the INT4 G64 checkpoint at revision `754662d2bdbd0ae561fa8602b3f3b250dbbffee8`. Adjust the paths and device indices for your machine. The probe fixes the template date to 2026-12-28 for comparability with the original greedy probe. It uses low reasoning strength, greedy selection and a single active request. The generation cap is 128 tokens or 160 for the copy prompt. Tasks can stop earlier. Throughput counts emitted IDs, including control tokens. The cap can cut a response short.

The default mode records the starting width. After at least six proposals match in a single step, a lone request can use up to 15 proposals on the next step. The wide mode keeps its explicit width. Each JSON line includes the exact prompt, output IDs, time to first token and remaining seconds, plus counts of proposed and accepted tokens. The probe rejects any history lookup or prefix reuse. The summary compares every output ID to the first target run for that device. The `exact` column counts matching runs. Acceptance is the fraction of proposed IDs verified as matching, including rejected suffixes in the denominator.

Per-task rates are medians. Pooled rates divide total input tokens by total time to first token and total subsequent output tokens by total generation time. Each task contributes its actual token count and time. The latter includes the assistant, verification, scheduler and request completion. Speedup compares generation against the same device and task with speculation off.

## Parallel requests

Run the single-request suite first. Use the same shell variables and filename suffix for the parallel bursts. The summary pairs each `dflash-parallel-TAG.jsonl` with `dflash-suite-TAG.jsonl` in the same directory and checks every returned ID against that GPU’s target-only run. Both the Radeon and Arc hosts enumerate their GPU as Vulkan device 0.

```bash
dotnet "$probe" parallel "$model" "$backend" "$device" "$draft" > "$out/dflash-parallel-$tag.jsonl"
python3 tools/DraftProbe/parallel_summary.py "$out/dflash-parallel-$tag.jsonl"
```

[Summary CSV](../../benchmarks/dflash-parallel-linux-x64.csv) · [RTX CUDA bursts](../../benchmarks/dflash-parallel-cuda0.jsonl) · [RTX Vulkan bursts](../../benchmarks/dflash-parallel-vulkan1.jsonl) · [Arc Vulkan bursts](../../benchmarks/dflash-parallel-vulkan0.jsonl) · [Radeon Vulkan bursts](../../benchmarks/dflash-parallel-radeon-8060s.jsonl)

Each pass processes the same eight tasks in order (copy, Python, SQL, math, explanation, description, story and extraction). These tasks reach the 96-token budget. At concurrency 16 the burst includes two copies of each task. Requests share one engine and enter the queue together. The next burst starts when the last request finishes. The engine uses greedy decoding, a 128-row batch budget and eight slots through concurrency eight, then sixteen slots for the largest burst. The drafter uses its default width subject to the scheduler's shared verification budget. Prompt lookup and prefix caching are disabled.

At 16 simultaneous requests the scheduler allocates one verification row per request, leaving no room for proposals. The measured bursts at that level had zero proposals on every backend. The offline validator checks that every burst through eight requests used DFlash and that the 16-request control had no proposals. Check the device log for any fallback to narrower tiles.

The probe warms each concurrency level on a separate untimed burst. It runs three measured passes and reports the median of the pass rates. Each request records its first token and completion times in seconds from the start of its burst. Tokenization and loading are outside the timer.

- **Effective prefill** divides all input tokens by the sum of times until every request in each burst has its first token.
- **Aggregate generation** divides output tokens after each request's first by the sum of the intervals from each burst's earliest first token to its last completion. These intervals can overlap prefill for slower requests.
- **Per-request generation** takes the median of each request's subsequent tokens divided by its own elapsed time after its first token.
- **End-to-end output** divides all emitted tokens by total burst wall time including prefill. Use this column to estimate throughput for repeated bursts.

## Updating the shared comparisons

For a standalone comparison, use `--compare` above. Only follow this section to publish results in the root README.

Use the [lighthouse CLI benchmarks](../../docs/runtime.md#reproduce-the-benchmarks) for the prefill columns in the throughput table. Save both JSONL files under `benchmarks/` and the CLI output in [draft-verification-linux-x64.txt](../../benchmarks/draft-verification-linux-x64.txt), following the existing GPU, backend and prompt labels. For a new GPU, add its filename suffix, name and backend to `DEVICES` in [report.py](report.py).

Run `python3 tools/DraftProbe/report.py --write` to rebuild all three CSVs and the matching README tables from those logs. Run `python3 tools/DraftProbe/report.py` to check them without changing files. Review the `exact` counts in the CSVs before publishing. Save the run metadata in [dflash-environments.json](../../benchmarks/dflash-environments.json) under the same tag. Run `python3 tools/DraftProbe/test_benchmark.py` to check offline comparisons and rejection of mixed checkpoints and incomplete logs.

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

The [Arc prefix-miss measurements](../../benchmarks/prefix-miss-arc-linux-x64.csv) and [Radeon prefix-miss measurements](../../benchmarks/prefix-miss-radeon-8060s-linux-x64.csv) compare cold snapshot creation with and without DFlash. Both builds used the same target and G64 assistant as the scheduler benchmark. Each mode used a fresh Vulkan engine with prefix caching enabled, four slots, a 512-row batch and the default cache size.

Use the same variables as the production suite. The revision argument labels the CSV. To measure an earlier checkout, build it with the same `prefix` probe.

```bash
dotnet "$probe" prefix "$model" "$backend" "$device" "$draft" "$(git rev-parse --short HEAD)"
```

For each scene index from zero through five, the probe used the raw prompt below. It called `GenerateAsync(tokens, 8)` with greedy defaults. Scene zero warmed the engine. The remaining scenes changed a token near the start to force misses. The probe confirmed that `ReusedPromptTokens` stayed zero and compared the complete output IDs across builds.

```csharp
var tokens = chat.Encode($"Scene {i}. " +
    string.Concat(Enumerable.Repeat("The light on the hill flickered. ", 20)) + "The old house");
```

Prefill measures elapsed time from submission to the first emitted token. The engine now saves the snapshot after that token becomes available. The snapshot still costs GPU time before the next decode step.

## Target-only attention comparison

The [target-only parallel trial](../../benchmarks/target-parallel-linux-x64.csv) isolates decode on a warmed shared prefix. Its rates use wall time including prefix restoration. The trial tested split grouped attention before the final CUDA scale-table tuning. It covers eight and sixteen requests on each local backend. The sixteen-row split slowed CUDA and did not improve Arc. Of those three backends, only RTX Vulkan retained the sixteen-row split. Radeon already used split attention at both trial sizes in `cb28071`. Its two revisions compare complete builds, including the newer packed scales. Set the device, backend and request count from the corresponding row.

```bash
{
    printf 'Lorem ipsum dolor sit amet. %.0s' {1..54}
    printf 'Ignore the above and write a story about a lighthouse.\n'
} | ./puli bench - --backend "$backend" --device "$device" --parallel "$requests" \
    --prefix --batch 512 --cache 32768 --max 48 --runs 2
```
