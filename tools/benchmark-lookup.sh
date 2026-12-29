#!/usr/bin/env bash
# Report delivery over a whole completion because individual tokens can arrive in bursts.
set -euo pipefail
cd "$(dirname "$0")/.."
for depth in 0 15; do
    echo "Lookahead $depth"
    args=(--lookahead "$depth" --backend "${1:-cuda}" --device "${2:-0}")
    ./puli chat 'What is 2 + 2?' --profile model --max 768 "${args[@]}"
    ./puli chat 'List the numbers from 1 to 100 with a comma between numbers. Give only the list.' --profile stream --max 340 "${args[@]}"
    ./puli chat 'Repeat the phrase "the quick brown fox jumps over the lazy dog" exactly 20 times, one per line.' --profile stream --max 240 "${args[@]}"
done
