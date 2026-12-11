#!/bin/bash

# Single-turn Qwen3-VL GRPO on geo3k for Ascend NPU.
set -eo pipefail

MODEL_NAME=${VIME_SCRIPT_MODEL_NAME:-Qwen3-VL-8B-Instruct}
DATASET_NAME=${VIME_SCRIPT_DATASET_NAME:-chenhegu/geo3k_imgurl}
NUM_GPUS=${VIME_SCRIPT_NUM_GPUS:-8}
NUM_ROLLOUT=${VIME_SCRIPT_NUM_ROLLOUT:-3000}
DATA_ROOT="${DATA_ROOT:-/root}"
DATASET_PATH="${DATASET_PATH:-${DATA_ROOT}/datasets/$(basename "$DATASET_NAME")}"
MODEL_ROOT="${MODEL_ROOT:-${DATA_ROOT}/models/${MODEL_NAME}}"

if ! [[ "$NUM_GPUS" =~ ^[1-9][0-9]*$ && "$NUM_ROLLOUT" =~ ^[1-9][0-9]*$ ]]; then
   echo "Error: VIME_SCRIPT_NUM_GPUS and VIME_SCRIPT_NUM_ROLLOUT must be positive integers"
   exit 1
fi

VALID_MODELS="
  Qwen3-VL-8B-Instruct
  Qwen3-VL-8B-Thinking
"
if ! echo "$VALID_MODELS" | grep -qw "$MODEL_NAME"; then
   echo "Error: unsupported MODEL_NAME=${MODEL_NAME}"
   exit 1
fi

if (( NUM_GPUS % 4 != 0 )); then
   echo "Error: VIME_SCRIPT_NUM_GPUS must be divisible by the tensor parallel size (4)"
   exit 1
fi

if [ -z "${VIME_SCRIPT_EXTERNAL_RAY:-}" ] || [ "$VIME_SCRIPT_EXTERNAL_RAY" = "0" ]; then
   USE_EXTERNAL_RAY=0
else
   USE_EXTERNAL_RAY=1
fi

export PYTHONUNBUFFERED=1
source "${ASCEND_HOME:-/usr/local/Ascend}/ascend-toolkit/set_env.sh"
export VIME_ACCELERATOR=npu
export PYTHONPATH="/root/Megatron-LM/:${PYTHONPATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export CUDA_DEVICE_MAX_CONNECTIONS=1
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-600}"
export HYDRA_FULL_ERROR=1
export MASTER_PORT=${MASTER_PORT:-$(shuf -i 20000-65000 -n 1)}
export VLLM_USE_AOT_COMPILE=0

IFS=',' read -r -a VISIBLE_NPUS <<<"${ASCEND_RT_VISIBLE_DEVICES}"
REQUIRED_NPUS=$NUM_GPUS
if [ "${#VISIBLE_NPUS[@]}" -lt "$REQUIRED_NPUS" ]; then
   echo "Error: actor and rollout require ${REQUIRED_NPUS} visible NPUs"
   exit 1
fi

mkdir -p "$(dirname "$MODEL_ROOT")" "$(dirname "$DATASET_PATH")"
if [ ! -f "$MODEL_ROOT/config.json" ]; then
   hf download "Qwen/${MODEL_NAME}" --local-dir "$MODEL_ROOT"
fi
if [ ! -f "$DATASET_PATH/train.parquet" ]; then
   hf download --repo-type dataset "$DATASET_NAME" --local-dir "$DATASET_PATH"
fi

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

MODEL_LOAD_ARGS=(
   --hf-checkpoint "$MODEL_ROOT"
   --rotary-base 5000000
)

ROLLOUT_ARGS=(
   --prompt-data "${DATASET_PATH}/train.parquet"
   --input-key problem
   --label-key answer
   --rollout-shuffle
   --rm-type math
   --num-rollout "$NUM_ROLLOUT"
   --rollout-batch-size 64
   --n-samples-per-prompt 8
   --rollout-max-response-len 4096
   --rollout-temperature 1.0
   --global-batch-size 512
)

# Custom multi-turn rollout renders the original messages itself.
if [ "${VIME_SCRIPT_APPLY_CHAT_TEMPLATE:-1}" = "1" ]; then
   ROLLOUT_ARGS+=(--apply-chat-template)
fi

GRPO_ARGS=(
   --advantage-estimator grpo
   --kl-loss-coef 0.00
   --kl-loss-type low_var_kl
   --kl-coef 0.00
   --entropy-coef 0.00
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
)

VLLM_ARGS=(
   --vllm-additional-config '{"weight_nz_mode":0}'
   --rollout-num-gpus-per-engine 1
   --vllm-gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION:-0.8}"
   --vllm-max-model-len 16384
   --vllm-generation-config auto
   --vllm-logprobs-mode processed_logprobs
)

if [ -n "${WANDB_API_KEY:-}" ]; then
   WANDB_ARGS=(
      --use-wandb
      --wandb-project vime-geo3k-vlm
      --wandb-group "${MODEL_NAME,,}-megatron-vllm-${NUM_GPUS}npu"
      --wandb-key "$WANDB_API_KEY"
      --disable-wandb-random-suffix
   )
else
   WANDB_ARGS=()
fi

BACKEND_ARGS=(
   --spec vime_plugins.models.qwen3_vl get_qwen3_vl_model_provider
   --train-backend megatron
   --load "$MODEL_ROOT"
   --tensor-model-parallel-size 4
   --sequence-parallel
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 1
   --expert-tensor-parallel-size 1
   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1
   --use-dynamic-batch-size
   --max-tokens-per-gpu 4096
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
)

MODEL_ARGS_ROTARY_BASE=5000000 source scripts/models/qwen3-8B.sh

export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
export no_proxy="127.0.0.1,${MASTER_ADDR}"
if [ "$USE_EXTERNAL_RAY" = "0" ]; then
   ray start --head --num-gpus 0 --resources "{\"NPU\": ${REQUIRED_NPUS}}" --node-ip-address "$MASTER_ADDR" --disable-usage-stats \
      --dashboard-host=0.0.0.0 --dashboard-port=8265
fi

RUNTIME_ENV_KEYS=(
   VIME_ACCELERATOR
   CUDA_DEVICE_MAX_CONNECTIONS
   RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES
   PYTHONPATH
   VLLM_USE_AOT_COMPILE
   HYDRA_FULL_ERROR
   HCCL_HOST_SOCKET_PORT_RANGE
   HCCL_NPU_SOCKET_PORT_RANGE
   HCCL_CONNECT_TIMEOUT
   no_proxy
   MASTER_ADDR
)
RUNTIME_ENV_JSON=$(python3 - "${RUNTIME_ENV_KEYS[@]}" <<'PY'
import json
import os
import sys

print(json.dumps({"env_vars": {key: os.environ[key] for key in sys.argv[1:]}}))
PY
)

ray job submit --address=http://127.0.0.1:8265 \
   --runtime-env-json="$RUNTIME_ENV_JSON" \
   -- "$(command -v python3)" train.py \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node "$NUM_GPUS" \
   --rollout-num-gpus "$NUM_GPUS" \
   --colocate \
   --multimodal-keys '{"image": "images"}' \
   "${MODEL_ARGS[@]}" \
   "${MODEL_LOAD_ARGS[@]}" \
   "${ROLLOUT_ARGS[@]}" \
   "${GRPO_ARGS[@]}" \
   "${OPTIMIZER_ARGS[@]}" \
   "${VLLM_ARGS[@]}" \
   "${WANDB_ARGS[@]}" \
   "${BACKEND_ARGS[@]}" \
   --no-gradient-accumulation-fusion \
   --use-flash-attn \
   "$@"
