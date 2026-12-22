#!/usr/bin/env bash
# Qwen3-4B external draft training on 8 Ascend NPUs (4 Actor + 4 rollout).
#   bash scripts/run-qwen3-4B-external-draft-npu.sh dspark
#   bash scripts/run-qwen3-4B-external-draft-npu.sh eagle3
# Override TARGET_MODEL, DRAFT_MODEL and PROMPT_DATA for local checkpoints/data.
# Start a fresh run in an unused OUTPUT_DIR. Override NUM_ROLLOUT or SAVE_INTERVAL as needed.
# Actor TP=4 and rollout TP=4 use separate devices. Each rollout produces 32 x 8 responses.
set -euo pipefail

usage() {
    echo "Usage: $0 {dspark|eagle3} [--dry-run]"
}
if [[ ${1:-} == --help ]]; then usage; exit 0; fi
if (( $# != 1 )) && ! [[ $# == 2 && $2 == --dry-run ]]; then
    usage >&2
    exit 2
fi
algorithm=$1
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/models/qwen3-4B.sh

export VIME_ACCELERATOR=npu
export PYTHONPATH="$PWD:/root/Megatron-LM${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 CUDA_DEVICE_MAX_CONNECTIONS=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export MASTER_ADDR=127.0.0.1
export no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export VLLM_ASCEND_ENABLE_NZ=0 VLLM_USE_AOT_COMPILE=0 DISABLE_L2_CACHE=1

case "$algorithm" in
    dspark)
        DRAFT_MODEL=${DRAFT_MODEL:-/data/weights/dspark_qwen3_4b_block7}
        tokens=7
        algorithm_args=(--draft-dspark-max-anchors 64 --draft-dspark-loss-fn '{"ce":0.1,"tv":0.9}')
        ;;
    eagle3)
        # AngelSlim Qwen3-4B requires eagle_aux_hidden_state_layer_ids [1,17,32].
        DRAFT_MODEL=${DRAFT_MODEL:-/data/weights/Qwen3-4B-eagle3-angelslim}
        tokens=3
        algorithm_args=() # Read feature layers from the checkpoint.
        ;;
    *) usage >&2; exit 2 ;;
esac

TARGET_MODEL=${TARGET_MODEL:-/data/weights/Qwen3-4B}
PROMPT_DATA=${PROMPT_DATA:-/data/datasets/dapo-math-17k/dapo-math-17k.jsonl}
OUTPUT_DIR=${OUTPUT_DIR:-/data/$VIME_ACCELERATOR-$algorithm-output}
DRAFT_CHECKPOINT_PATH=${DRAFT_CHECKPOINT_PATH:-$OUTPUT_DIR/draft}
SAVE_INTERVAL=${SAVE_INTERVAL:-10}
spec_config=$(python3 - "$algorithm" "$DRAFT_MODEL" "$tokens" <<'PY'
import json
import sys

_, method, model, tokens = sys.argv
print(json.dumps(dict(method=method, model=model, num_speculative_tokens=int(tokens))))
PY
)

train_args=(
    --actor-num-nodes 1 --actor-num-gpus-per-node 4 --rollout-num-gpus 4
    "${MODEL_ARGS[@]}"
    --hf-checkpoint "$TARGET_MODEL" --load "$TARGET_MODEL" --ref-load "$TARGET_MODEL" --no-load-optim
    --save "$OUTPUT_DIR/actor" --save-interval "$SAVE_INTERVAL"
    --prompt-data "$PROMPT_DATA" --input-key prompt --label-key label
    --apply-chat-template --apply-chat-template-kwargs '{"enable_thinking":true}'
    --rollout-shuffle --rm-type math
    --num-rollout "${NUM_ROLLOUT:-100}" --rollout-batch-size 32 --n-samples-per-prompt 8
    --rollout-max-response-len 4096 --rollout-temperature 1 --global-batch-size 256 --balance-data
    --tensor-model-parallel-size 4 --pipeline-model-parallel-size 1 --context-parallel-size 1
    --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
    --use-dynamic-batch-size --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU:-8192}" --micro-batch-size 1
    --advantage-estimator grpo --kl-loss-coef 0 --kl-coef 0 --entropy-coef 0
    --eps-clip 0.2 --eps-clip-high 0.28
    --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1
    --adam-beta1 0.9 --adam-beta2 0.98
    --optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer
    --attention-dropout 0 --hidden-dropout 0 --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32 --attention-backend flash --use-flash-attn
    --rollout-num-gpus-per-engine 4 --vllm-gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION:-0.6}"
    --vllm-max-num-seqs 32 --vllm-max-model-len 8192
    --vllm-speculative-config "$spec_config"
    --enable-external-draft-training --draft-algorithm "$algorithm" --draft-model-path "$DRAFT_MODEL"
    --draft-max-samples-per-rollout-per-dp 16 --draft-max-tokens-per-rollout-per-dp 16384
    --draft-hidden-window-tokens 512 --draft-train-steps-per-trigger "${DRAFT_TRAIN_STEPS:-10}"
    --draft-batch-size-per-gpu 4 --draft-checkpoint-path "$DRAFT_CHECKPOINT_PATH"
    --draft-save-interval "$SAVE_INTERVAL" --update-weight-mode full --update-weight-transport nccl
    --vllm-max-num-batched-tokens 16384 --vllm-additional-config '{"weight_nz_mode":0}'
    "${algorithm_args[@]}"
)

port=${RAY_DASHBOARD_PORT:-8265}
start=(ray start --head --num-gpus 0 --resources '{"NPU":8}' --node-ip-address "$MASTER_ADDR" --disable-usage-stats
       --dashboard-host 127.0.0.1 --dashboard-port "$port")
submit=(ray job submit --address="http://127.0.0.1:$port" -- python3 train.py "${train_args[@]}")
if [[ ${2:-} == --dry-run ]]; then
    printf '%q ' "${start[@]}"; echo
    printf '%q ' "${submit[@]}"; echo
    exit 0
fi

for path in "$TARGET_MODEL/config.json" "$DRAFT_MODEL/config.json" "$PROMPT_DATA"; do
    [[ -f "$path" ]] || { echo "Missing file: $path" >&2; exit 1; }
done
if [[ $algorithm == eagle3 ]]; then
    python3 - "$DRAFT_MODEL/config.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as f:
    if not json.load(f).get("eagle_aux_hidden_state_layer_ids"):
        sys.exit("Missing eagle_aux_hidden_state_layer_ids in " + sys.argv[1]
                 + ". For AngelSlim Qwen3-4B use [1, 17, 32].")
PY
fi
"${start[@]}"
"${submit[@]}"
