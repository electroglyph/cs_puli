#!/usr/bin/env bash
# One request at a time, with the same prefix reuse and warmup for both workloads.
set -euo pipefail
cd "$(dirname "$0")/.."
backend=${1:-cuda}
device=${2:-0}
draft=${3:-"$HOME/LLM/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64-v2"}
args=(--draft "$draft" --backend "$backend" --device "$device" --prefix --runs "${RUNS:-3}" --profile stream)
./puli bench 'Write a story about a lighthouse.' "${args[@]}" --max 128
./puli bench 'Repeat the phrase "the quick brown fox jumps over the lazy dog" exactly 20 times, one per line.' "${args[@]}" --max 160
