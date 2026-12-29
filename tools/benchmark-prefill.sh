#!/usr/bin/env bash
# Time to first token includes prompt processing, scheduling and one selection.
set -euo pipefail
cd "$(dirname "$0")/.."
backend=${1:-cuda}
device=${2:-0}
shift "$(( $# < 2 ? $# : 2 ))"
if (( $# == 0 )); then set -- 128 256 512; fi

prompt() {
    printf 'Here is the password: apricot. '
    for ((i = 0; i < 350; i++)); do printf 'Lorem ipsum dolor sit amet. '; done
    printf 'What was the password? Reply with one word.\n'
}

for batch in "$@"; do
    printf 'Prefill on %s device %s with batch %s\n' "$backend" "$device" "$batch" >&2
    prompt | ./puli bench - --backend "$backend" --device "$device" --batch "$batch" \
        --parallel 1 --profile stream --runs "${RUNS:-3}" --max 1
done
