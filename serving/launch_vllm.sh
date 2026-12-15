#!/usr/bin/env bash
set -euo pipefail
if (( $# < 2 )); then
    printf 'usage: %s VLLM_VENV CHECKPOINT [vLLM serve options]\n' "$0" >&2
    exit 2
fi
root=$PWD/serving/runtime/rngd
venv=$1
checkpoint=$2
shift 2
export INKLING_RNGD_RUNTIME="$root/runtime"
export VLLM_PLUGINS=inkling_pipeline
export PYTHONPATH="$PWD/serving/plugin:$PWD/serving:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-3}"
exec "$venv/bin/python" "$venv/bin/vllm" serve "$checkpoint" --host 127.0.0.1 --served-model-name inkling-rngd \
    --disable-uvicorn-access-log --enable-prefix-caching --enforce-eager --dtype bfloat16 "$@"
