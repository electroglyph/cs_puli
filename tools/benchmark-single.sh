#!/usr/bin/env bash
# Uncached single prompts. Each process warms up before the timed runs.
set -euo pipefail
cd "$(dirname "$0")/.."
backend=${1:-cuda}
device=${2:-0}
args=(--backend "$backend" --device "$device" --batch "${BATCH:-512}" --parallel 1 --max 64)

./puli bench 'What is 2 + 2?' "${args[@]}" --profile model --runs "${RUNS:-5}"
for repeats in 100 350 1400 5300; do
    runs=3
    if (( repeats == 1400 )); then runs=2; fi
    if (( repeats == 5300 )); then runs=1; fi
    {
        printf 'Here is the password: apricot. '
        for ((i = 0; i < repeats; i++)); do printf 'Lorem ipsum dolor sit amet. '; done
        printf 'What was the password? Reply with one word.\n'
    } | ./puli bench - "${args[@]}" --profile stream --runs "${RUNS:-$runs}"
done
