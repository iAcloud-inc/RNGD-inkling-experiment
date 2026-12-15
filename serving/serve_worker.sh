#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
card=${1:-0}
port=${2:-18491}
[[ "$card" =~ ^[0-7]$ && "$port" =~ ^[0-9]+$ ]] || exit 2
exec 9>"scale/locks/npu$card.lock"
flock -n 9 || exit 3
if furiosa-smi ps | grep -q "npu$card:";then echo "card busy";exit 3;fi
if ss -ltn |grep -q ":$port ";then echo "port busy";exit 4;fi
export INKLING_SERVE_BATCH=4
source env.sh
source scale/profile.sh
export INK_SHARED_POLICY="${INK_SHARED_POLICY:-0}"
export INKLING_SHARED_GQA="$INK_SHARED_POLICY"
if [[ "$INK_SHARED_POLICY" == 0 ]];then export INKLING_BATCH_CACHED_SUFFIX=0;fi
if [[ "${INK_LAST_SINGLE:-0}" == 1 ]];then
    export INKLING_BATCH_FINAL_PROMPT=0 INKLING_MERGE_FINAL_PROMPT=0
fi
export INKLING_PREFILL_WIDTH=${INK_WIDTH:-$INKLING_PREFILL_WIDTH}
export INK_CARD="$card" VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1
export INK_MOE=${INK_MOE:-store} INK_RESIDENT=${INK_RESIDENT:-12} INK_RANK=${INK_RANK:-1}
export INK_GQA=${INK_GQA:-4096x16384} INK_FASTER_PREFILL=${INK_FASTER_PREFILL:-0}
export INKLING_SHARED_KV_BYTES=$(( (${PAGES:-2176}+1)*4194304 ))
export INKLING_LOCAL_PREFIX_SNAPSHOTS=${SNAPSHOTS:-8}
export INK_WARM_LONG=${INK_WARM_LONG:-1}
export INKLING_WARM_GREEDY=${WARM:-1}
export INKLING_MAX_PREFILL_WITH_DECODE=${MIXED:-4}
export RAYON_NUM_THREADS=12
if [[ "${INK_MATCH_RINGS:-1}" == 1 ]];then
    mkdir -p "$PWD/serving/work"
    export INK_RINGS_INDEX="$PWD/serving/work/rings-$port-$$.idx"
fi
extra=()
if [[ "${INK_ENABLE_VISION:-0}" == 1 ]]; then
    extra+=(--middleware vision_renderer61.VisionLeaseMiddleware --limit-mm-per-prompt '{"image":4}')
fi
if [[ "${INK_CHAT:-0}" == 1 ]]; then
    extra+=(--reasoning-parser inkling --enable-auto-tool-choice --tool-call-parser inkling)
fi
if [[ "${INK_COHORT:-1}" == 1 ]]; then
    export PYTHONPATH="$PWD/serving:${PYTHONPATH:-}"
    extra+=(--scheduler-cls schedfair57.ServingScheduler)
fi
python3 serving/runconfig.py "$port" "$$"
exec bash serving/launch_vllm.sh "$PWD/http-env" "$PWD/checkpoint" --port "$port" "${extra[@]}" --max-num-batched-tokens "${BUDGET:-16384}" --long-prefill-token-threshold "${PREFILL_CHUNK:-4096}" --max-num-seqs 4 --max-model-len 131072 --kv-cache-memory-bytes "$INKLING_SHARED_KV_BYTES"
