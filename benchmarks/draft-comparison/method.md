# Comparing the G64 assistants

These CUDA results used the Python worker. For that configuration, set `export PULI_DRAFT_DEVICE=0` after clearing overrides for CUDA runs only. Leave it unset for native CUDA and Vulkan. Retest tuning choices with the active drafter.

The target is the local Loyal-Puli-1.5-30B sustain pack. Both assistants use the same INT4 group size, the same target tokenizer and the same runtime. The logs identify each assistant by the SHA-256 of its weights. See [the validation script](../../tools/DraftProbe/comparison_summary.py) for the expected digests.

- [v1 checkpoint](https://huggingface.co/electroglyph/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64/tree/754662d2bdbd0ae561fa8602b3f3b250dbbffee8)
- [v2 checkpoint](https://huggingface.co/electroglyph/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64-v2/tree/949d0b0ae93897c708bc64bcd556d359a930204a)

## Reproduction

Build both backends and [the probe](../../tools/DraftProbe). Adjust the model directories and device indices for the host. Run one comparison per device and API in a fresh output directory. The results here use `cuda0` and `vulkan1` for the RTX 3090 Ti and `vulkan0` for the Arc A770. Separate GPUs can run concurrently. Run only one API at a time on the same physical GPU.

```bash
dotnet build tools/DraftProbe -c Release
unset PULI_TREE PULI_DRAFT_DEVICE PULI_PROFILE
model="$HOME/LLM/Loyal-Puli-1.5-30B"
v1="$model-DFlash2-QAT-INT4-G64"
v2="$v1-v2"
backend=cuda
device=0
probe=tools/DraftProbe/bin/Release/net11.0/DraftProbe
out=artifacts/comparison
mkdir -p "$out"
args=("$model" "$backend" "$device" "$v1" "$v2")
ref="$out/compare-$backend$device.jsonl"
"$probe" compare "${args[@]}" > "$ref"
"$probe" anchors "${args[@]}" "$ref" > "$out/anchors-$backend$device.jsonl"
python3 tools/DraftProbe/comparison_summary.py "$out"
```

## Production scheduler

[Comparison.cs](../../tools/DraftProbe/Comparison.cs) extends the [eleven original prompts](../../tools/DraftProbe/Suite.cs) with C#, Hungarian, a Markdown table, arithmetic reasoning and a long story prompt. Each device runs a target-only pass followed by v1, v2, v2, v1. Each pass loads a fresh engine. The second pair reverses the order of tasks and batches, keeping the same prompts together inside each batch. Each concurrency level starts with an untimed warmup of up to 32 output tokens per request.

The target-only pass and both versions use identical engine settings apart from the assistant. The engine uses eight slots, a fixed 512-row budget, greedy decoding, low reasoning strength, the template date 2026-12-28 and adaptive verification. Prefix caching, prompt lookup and tree verification are off. The published README parallel sweep uses a different batch budget. Compare the versions within this experiment.

Single requests stop after 128 tokens, or 160 for the copy task, unless the model finishes sooner. The parallel workload uses the same eight requests as the README, with 96 output tokens each. At each concurrency the next batch starts after all previous requests finish. Time includes scheduling, selection, drafting and verification. It excludes model loading, hashing, tokenization and warmup.

In [performance.csv](performance.csv), version 0 is target-only. The rate columns are tokens per second. Each version pools tokens and elapsed seconds over its passes. The two pass columns show generation rates separately in chronological order.

- Prefill divides all prompt tokens by total time through the last first token of each batch.
- Generation divides output tokens after each request’s first token by total time from the earliest first token to the final completion of each batch. This can overlap prefill.
- End-to-end divides all output tokens by total elapsed batch time.
- The timing columns in milliseconds average the first response in each batch, the last request to receive its first token, and full batch duration, respectively.
- Exact counts compare emitted token IDs with the target-only single request at the same output length. The same-batch count instead compares against the target-only batch at the same concurrency. Batch-dependent floating-point differences can affect greedy output.
- Accepted and proposed count the assistant tokens checked in production. Adaptive width changes the denominator. A rejected proposal changes which positions get proposed next.

## Matched prediction test

[Anchors.cs](../../tools/DraftProbe/Anchors.cs) scores each assistant on the same single-request target output at every position with a known next token. It computes causal target features in chunks and feeds only the verified prefix into the assistant cache. Each step uses the reference token as its anchor, even if the previous proposal was wrong. The probe compares the proposed continuation with the target IDs up to the first mismatch. It repeats this independently at each fixed width. It does not time this replay.

[Prediction.csv](prediction.csv) compares only positions with enough remaining reference tokens for the entire proposal. The mean is the matched prefix length. Wins count positions with a strictly longer matched prefix. Hits count correct first proposals. Round estimates also include the truncated tail. They advance by the matched prefix plus one correction or bonus until the recorded output ends. These estimates exclude any extra stop check and do not predict elapsed time. Production batch shapes and adaptive widths can give different results.

There are two timed passes per assistant, one target-only pass and a small fixed prompt set. Adjacent prediction positions overlap. Treat these as paired measurements of this workload. They cannot establish general model quality.
