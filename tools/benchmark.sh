#!/usr/bin/env bash
# Warm up within each process. Each invocation reloads the checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
backend=${1:-cuda}
device=${2:-0}
shift "$(( $# < 2 ? $# : 2 ))"
if (( $# == 0 )); then set -- 1 4 8 16; fi
for n in "$@"; do
    args=(bench "${PROMPT:-What is 2 + 2?}" --backend "$backend" --device "$device"
        --runs "${RUNS:-3}" --parallel "$n" --profile "${PROFILE:-stream}" --max "${MAX_TOKENS:-64}")
    if [[ ${LOOKAHEAD:-0} != 0 ]]; then args+=(--lookahead "$LOOKAHEAD"); fi
    if [[ ${PREFIX:-0} == 1 ]]; then args+=(--prefix --batch "${BATCH:-256}"); else args+=(--batch "${BATCH:-128}"); fi
    printf 'Running ./puli' >&2
    printf ' %q' "${args[@]}" >&2
    printf '\n' >&2
    ./puli "${args[@]}"
done
