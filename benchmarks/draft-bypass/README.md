# DFlash crossover under parallel load

These CUDA results used the Python worker. For that configuration, set `export PULI_DRAFT_DEVICE=0` after clearing overrides for CUDA runs only. Leave it unset for native CUDA and Vulkan. See the [native CUDA comparison](../cuda-draft-worker/README.md#when-does-drafting-beat-the-target-alone) before choosing a cutoff.

The engine can keep DFlash resident and stop issuing draft queries when enough requests are active. Set `EngineOptions.DraftBypassAt` in C# or pass `--draft-bypass-at N` with `--draft`. Zero leaves existing behavior intact. Choose a threshold from two through the configured slot count.

At the threshold the scheduler discards queued proposals and skips further draft history and prompt lookup for all active requests. Those requests finish on the target because the assistant no longer has their complete history. Requests admitted after concurrency falls below the threshold can use DFlash immediately, even alongside older target-only requests. The target still captures hidden features, and prefix caching may still populate the assistant snapshot. The assistant remains in GPU memory.

## G64 v1 mixed requests

Aggregate end-to-end output in tokens/sec. The percentage compares the cutoff with normal drafting.

| Backend | Requests | Target only | DFlash | Cutoff | Change |
|---|---:|---:|---:|---:|---:|
| RTX 3090 Ti CUDA | 4 | 234.5 | 256.2 | 254.3 | same policy |
| RTX 3090 Ti CUDA | 5 | 275.5 | 280.3 | 280.2 | same policy |
| RTX 3090 Ti CUDA | 6 | 314.9 | 294.0 | 311.9 | +6.1% |
| RTX 3090 Ti CUDA | 7 | 349.9 | 310.7 | 345.4 | +11.2% |
| RTX 3090 Ti CUDA | 8 | 378.3 | 335.9 | 373.8 | +11.3% |
| RTX 3090 Ti CUDA | 12 | 447.6 | 418.3 | 444.4 | +6.3% |
| RTX 3090 Ti CUDA | 16 | 519.3 | 485.1 | 517.0 | +6.6% |
| RTX 3090 Ti Vulkan | 6 | 257.0 | 297.5 | 309.2 | same policy |
| RTX 3090 Ti Vulkan | 8 | 312.5 | 354.5 | 362.8 | same policy |
| RTX 3090 Ti Vulkan | 12 | 405.9 | 381.6 | 405.5 | +6.3% |
| RTX 3090 Ti Vulkan | 16 | 475.2 | 448.5 | 474.5 | +5.8% |
| Arc A770 Vulkan | 6 | 134.9 | 143.3 | 142.8 | same policy |
| Arc A770 Vulkan | 8 | 158.5 | 168.2 | 165.3 | same policy |
| Arc A770 Vulkan | 12 | 189.0 | 182.0 | 186.8 | +2.7% |
| Arc A770 Vulkan | 16 | 217.3 | 212.1 | 216.7 | +2.2% |

[Measurements and token comparisons](summary.csv) · [Timing and validation code](../../tools/DraftProbe/bypass_summary.py)

The target-only column uses a fresh engine without an assistant. The DFlash column uses the normal scheduler with a 16-row budget. The cutoff column has the same assistant loaded and enables bypass at six active requests on CUDA or nine on Vulkan. Below the cutoff the two DFlash columns run the same policy. Differences there give an indication of timing variation.

At nine or more simultaneous requests, integer division of the 16 verification rows gives each active request one current token and no proposals. The normal scheduler still maintains assistant history so it can resume drafting if the active count falls. The cutoff trades away that opportunity to save work. The Vulkan tests sample eight and twelve requests on either side of that boundary. They do not time nine directly.

## Token checks

Across 135 bursts, 1,270 of 1,278 outputs matched the previous single-request target references. Eight stories first diverged at zero-based index 55, choosing token 12139 instead of 16791. Five occurred with no assistant loaded, one with the normal scheduler and two with the cutoff enabled. All eight occurred in bursts with zero proposals. The precise numerical cause remains unresolved. Of 426 cutoff outputs, 424 matched the single-request reference and 421 matched the corresponding target-only burst.

A separate GPU test crosses the threshold with long requests still active, cancels one, verifies that a new request drafts and checks that the remaining bypassed request finishes with the expected output. It passed on all three backends with prefix caching enabled. After building the tests, run it for each device with the same model and v1 paths.

```bash
dotnet tests/Puli.Tests/bin/Release/net11.0/Puli.Tests.dll "$model" "$backend" "$device" draft "$v1" prefix bypass
```

## Reproduction

Use the checkpoint paths from the [G64 comparison](../draft-comparison/method.md). Run each GPU in isolation from other jobs on that GPU. Each process loads an engine with 16 slots and a 512-row batch. The probe uses the eight mixed prompts, greedy decoding, a fixed template date, no prefix cache, no tree and no prompt lookup. It warms each level with 32 output tokens per request, then runs three bursts of 96 output tokens per request. The prompt list rotates by three places between bursts and cycles for groups larger than eight. The same concurrency and run index always select the same inputs across modes. The task mix can differ between concurrency levels.

Rates pool all generated tokens over total burst duration including prefill and completion of the slowest request. Timing excludes startup, warmup and tokenization. The cutoff trial changes the order of levels to exercise recovery after high concurrency. Three trials on fixed prompts give limited precision, especially for small differences or stalls. This workload does not simulate a steady stream of arrivals.

```bash
set -eu
unset PULI_TREE PULI_PROFILE PULI_DRAFT_DEVICE PULI_DRAFT_EAGER
dotnet build tools/DraftProbe -c Release
probe=tools/DraftProbe/bin/Release/net11.0/DraftProbe
out=artifacts/draft-bypass
mkdir -p "$out"
for gpu in cuda0 vulkan1 vulkan0; do
    backend=${gpu%?}
    device=${gpu: -1}
    levels=(8 12 16 6)
    recovery=(16 12 8 6)
    cutoff=9
    if [[ $backend == cuda ]]; then
        levels=(4 5 6 7 8 12 16)
        recovery=(16 12 8 7 6 5 4)
        cutoff=6
    fi
    for mode in 0 1 "$cutoff"; do
        if [[ $mode == "$cutoff" ]]; then levels=("${recovery[@]}"); fi
        "$probe" crossover "$model" "$backend" "$device" "$v1" "$mode" "${levels[@]}" \
            > "$out/$gpu-$mode.jsonl"
    done
done
python3 tools/DraftProbe/bypass_summary.py "$out" > "$out/summary.csv"
```

Probe mode 0 omits the drafter, mode 1 keeps it enabled and higher numbers set the threshold. These mode numbers are specific to the probe. The CLI uses zero to disable the cutoff.

## G64 v2 CLI check

Eight simultaneous copies of a single prompt used the packaged CLI with the default 128-row parallel batch, greedy stream profile and prompt lookup available. This test deliberately forces bypass at six requests on both devices to measure the cost of bypassing at eight. The mixed Vulkan experiment above keeps drafting at eight. Each command ran four bursts. The rates pool bursts two through four after the first full parallel warmup. The [CLI timings](v2-cli.csv) include all four bursts. The CLI records timings and generated counts without comparing token IDs.

| Device | Prompt | DFlash | Bypass | Change |
|---|---|---:|---:|---:|
| RTX CUDA | story | 321.6 | 371.0 | +15.4% |
| RTX CUDA | copy | 395.0 | 357.7 | -9.4% |
| A770 Vulkan | story | 163.5 | 161.7 | -1.1% |
| A770 Vulkan | copy | 187.7 | 155.7 | -17.0% |

On both GPUs the copy workload accepted 1,440 of 1,600 proposed tokens across four bursts, with 800 blocks supplied by verified history. The story accepted 1,024 of 2,016 proposals on CUDA and 994 of 2,046 on Arc, with no history blocks. A concurrency cutoff can hurt predictable workloads. It is opt-in.

To reproduce with the v2 path from the checkpoint comparison, set `backend` to `cuda` for the RTX or `vulkan` for the A770 on this host.

```bash
for prompt in 'Write a story about a lighthouse.' 'Repeat the phrase "the quick brown fox jumps over the lazy dog" exactly 20 times, one per line.'; do
    for cutoff in 0 6; do
        ./puli bench "$prompt" --backend "$backend" --device 0 --parallel 8 --max 96 \
            --runs 4 --draft "$v2" --draft-bypass-at "$cutoff"
    done
done
```
