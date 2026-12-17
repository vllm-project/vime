#!/bin/bash
# Qwen3-4B external Draft training on Ascend, 8 NPUs (4 Actor + 4 rollout).
#
# Select the draft algorithm with DRAFT_ALGORITHM:
#   DRAFT_ALGORITHM=dspark  bash scripts/run-qwen3-4B-npu-external-draft.sh
#   DRAFT_ALGORITHM=eagle3 bash scripts/run-qwen3-4B-npu-external-draft.sh
#
# DSpark and EAGLE3 keep separate default Ray ports/temp dirs and checkpoint
# paths; running both on one host additionally needs distinct
# ASCEND_RT_VISIBLE_DEVICES and HCCL_*_SOCKET_PORT_RANGE settings.

set -ex

export PYTHONUNBUFFERED=1
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050
export HYDRA_FULL_ERROR=1
export DISABLE_L2_CACHE=1
export VLLM_ASCEND_ENABLE_NZ=0
export VLLM_USE_AOT_COMPILE=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONPATH="/root/Megatron-LM/:${PYTHONPATH:-}"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
source "${SCRIPT_DIR}/models/qwen3-4B.sh"

DRAFT_ALGORITHM="${DRAFT_ALGORITHM:-dspark}"
case "${DRAFT_ALGORITHM}" in
  dspark)
    DRAFT_MODEL="${DRAFT_MODEL:-/data/weights/dspark_qwen3_4b_block7}"
    DRAFT_CHECKPOINT_PATH="${DRAFT_CHECKPOINT_PATH:-/data/dspark-output/draft}"
    RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-8865}"
    RAY_GCS_PORT="${RAY_GCS_PORT:-8879}"
    RAY_AGENT_LISTEN_PORT="${RAY_AGENT_LISTEN_PORT:-52577}"
    RAY_TEMP_DIR="${RAY_TEMP_DIR:-/tmp/ray_vime_new_dspark_8c}"
    SPEC_METHOD=dspark
    SPEC_TOKENS=7
    SPEC_EXTRA=""
    DRAFT_ALGORITHM_ARGS=(
      --draft-dspark-loss-fn '{"ce":0.1,"tv":0.9}'
      --draft-dspark-max-anchors "${DSPARK_MAX_ANCHORS:-512}"
    )
    ;;
  eagle3)
    DRAFT_MODEL="${DRAFT_MODEL:-/data/weights/Qwen3-4B-eagle3-angelslim}"
    DRAFT_CHECKPOINT_PATH="${DRAFT_CHECKPOINT_PATH:-/data/eagle3-output/draft}"
    RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-8665}"
    RAY_GCS_PORT="${RAY_GCS_PORT:-8679}"
    RAY_AGENT_LISTEN_PORT="${RAY_AGENT_LISTEN_PORT:-52377}"
    RAY_TEMP_DIR="${RAY_TEMP_DIR:-/tmp/ray_vime_new_eagle3_8c}"
    SPEC_METHOD=eagle3
    SPEC_TOKENS=3
    SPEC_EXTRA=',"disable_eagle_block_drop":true'
    DRAFT_ALGORITHM_ARGS=(
      --draft-feature-layer-ids 1,17,32
    )
    ;;
  *)
    echo "DRAFT_ALGORITHM must be 'dspark' or 'eagle3' (got '${DRAFT_ALGORITHM}')" >&2
    exit 2
    ;;
esac

TARGET_MODEL="${TARGET_MODEL:-/data/weights/Qwen3-4B}"
PROMPT_DATA="${PROMPT_DATA:-/data/datasets/dapo-math-17k/dapo-math-17k.jsonl}"
NUM_ROLLOUT="${NUM_ROLLOUT:-1}"

CKPT_ARGS=(
   --hf-checkpoint "${TARGET_MODEL}/"
   --load "${TARGET_MODEL}/"
   --ref-load "${TARGET_MODEL}/"
)

ROLLOUT_ARGS=(
   --prompt-data "${PROMPT_DATA}"
   --input-key prompt
   --label-key label
   --apply-chat-template
   --rollout-shuffle
   --rm-type math
   --num-rollout "${NUM_ROLLOUT}"
   --rollout-batch-size 32
   --n-samples-per-prompt 8
   --rollout-max-response-len 2048
   --rollout-temperature 1
   --global-batch-size 256
   --balance-data
)

PERF_ARGS=(
   --tensor-model-parallel-size 4
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 1
   --expert-tensor-parallel-size 1
   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1
   --use-dynamic-batch-size
   --max-tokens-per-gpu 8192
)

GRPO_ARGS=(
   --advantage-estimator grpo
   --kl-loss-coef 0.0
   --kl-loss-type low_var_kl
   --kl-coef 0.00
   --entropy-coef 0.0
   --eps-clip 0.2
   --eps-clip-high 0.28
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-6
   --lr-decay-style constant
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98
   --optimizer-cpu-offload
   --overlap-cpu-optimizer-d2h-h2d
   --use-precision-aware-optimizer
)

VLLM_ARGS=(
   --vllm-additional-config '{"weight_nz_mode":0}'
   --rollout-num-gpus-per-engine 4
   --vllm-gpu-memory-utilization 0.6
   --vllm-max-num-seqs 32
   --vllm-max-num-batched-tokens 16384
   --vllm-speculative-config "{\"method\":\"${SPEC_METHOD}\",\"model\":\"${DRAFT_MODEL}\",\"num_speculative_tokens\":${SPEC_TOKENS}${SPEC_EXTRA}}"
)

DRAFT_ARGS=(
   --enable-external-draft-training
   --draft-algorithm "${DRAFT_ALGORITHM}"
   --draft-model-path "${DRAFT_MODEL}"
   "${DRAFT_ALGORITHM_ARGS[@]}"
   --draft-checkpoint-path "${DRAFT_CHECKPOINT_PATH}"
   --draft-save-interval 1
   --update-weight-mode full
   --update-weight-transport nccl
)

MISC_ARGS=(
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
   --micro-batch-size 1
   --use-flash-attn
)

mkdir -p "$(dirname "${DRAFT_CHECKPOINT_PATH}")"

ray start --head --num-gpus 0 --resources '{"NPU": 8}' --node-ip-address 127.0.0.1 --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-agent-listen-port="${RAY_AGENT_LISTEN_PORT}" --dashboard-port="${RAY_DASHBOARD_PORT}" --port="${RAY_GCS_PORT}" --temp-dir="${RAY_TEMP_DIR}"

ray job submit --address="http://127.0.0.1:${RAY_DASHBOARD_PORT}" \
-- python3 train.py \
--actor-num-nodes 1 \
--actor-num-gpus-per-node 4 \
--rollout-num-gpus 4 \
${MODEL_ARGS[@]} \
${CKPT_ARGS[@]} \
${ROLLOUT_ARGS[@]} \
${OPTIMIZER_ARGS[@]} \
${GRPO_ARGS[@]} \
${PERF_ARGS[@]} \
${VLLM_ARGS[@]} \
${DRAFT_ARGS[@]} \
${MISC_ARGS[@]}
