#!/bin/bash
set -eo pipefail
ulimit -u 65535

# Ray connection settings; run on an idle allocation.
export RAY_TMPDIR="${RAY_TMPDIR:-/tmp/ray_vime_npu_retool}"
export RAY_PORT="${RAY_PORT:-6379}"
export RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-8265}"
export RAY_AGENT_PORT="${RAY_AGENT_PORT:-52378}"
unset RAY_ADDRESS RAY_REDIS_ADDRESS

project_name="vime"
exp_name="qwen3-4b-retool-sft"
RAY_DATA_HOME=${RAY_DATA_HOME:-"/root/logs"}
start_time=$(date +"%Y%m%d_%H%M%S")
LOG_DIR=${LOG_DIR:-"${RAY_DATA_HOME}/${project_name}/${exp_name}"}
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/${start_time}.log"

echo "Experiment Log will be saved to: ${LOG_FILE}"
VIME_DIR="${VIME_DIR:-$PWD}"

# NPU environment
source "${ASCEND_HOME:-/usr/local/Ascend}/ascend-toolkit/set_env.sh"
source "${ASCEND_HOME:-/usr/local/Ascend}/nnal/atb/set_env.sh"
export PYTHONPATH="${VIME_DIR}:${VIME_DIR}/examples/retool:/root/Megatron-LM:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export VIME_ACCELERATOR=npu
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
export CUDA_DEVICE_MAX_CONNECTIONS=1
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-600}"
export HCCL_DETERMINISTIC=true
export ASCEND_COREDUMP_SIGNAL=None
export ATB_MATMUL_SHUFFLE_K_ENABLE=0
export ATB_LLM_LCOC_ENABLE=0
export TASK_QUEUE_ENABLE=1
export RAY_DISABLE_SIGINT_OVERRIDE=1
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export VLLM_DISABLE_COMPILE_CACHE=1
export RUST_LOG=vllm_router_rs=warn
export TRANSFORMERS_VERBOSITY=error

NUM_NPUS=16
source "${VIME_DIR}/scripts/models/qwen3-4B-Instruct-2507.sh"

DATA_ROOT="${DATA_ROOT:-/root}"
MODEL_PATH="${MODEL_PATH:-${DATA_ROOT}/models/Qwen3-4B-Instruct-2507}"
DATASET_PATH="${DATASET_PATH:-${DATA_ROOT}/datasets/ReTool-SFT}"
OUTPUT_DIR="${OUTPUT_DIR:-${DATA_ROOT}/outputs/retool-sft}"

CKPT_ARGS=(
   --hf-checkpoint "$MODEL_PATH"
   --load "$MODEL_PATH"
   --ref-load "$MODEL_PATH"
   --save "${OUTPUT_DIR}/torch_dist"
   --save-interval 1000
   --save-hf "${OUTPUT_DIR}/hf"
   --no-load-optim
)

SFT_ARGS=(
   --rollout-function-path vime.rollout.sft_rollout.generate_rollout
   --prompt-data "${DATASET_PATH}/ReTool-SFT.parquet"
   --input-key messages
   --rollout-shuffle
   --num-epoch 3
   --rollout-batch-size 128
   --global-batch-size 128
   --loss-type sft_loss
   --calculate-per-token-loss
   --disable-compute-advantages-and-returns
   --debug-train-only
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

   --micro-batch-size 1
   --use-dynamic-batch-size
   --max-tokens-per-gpu 9216
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-5
   --lr-decay-style cosine
   --min-lr 1e-6
   --lr-warmup-fraction 0.1
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.95
   --optimizer-cpu-offload
   --overlap-cpu-optimizer-d2h-h2d
   --use-precision-aware-optimizer
)

MISC_ARGS=(
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
   --use-flash-attn
)

# launch the master node of ray in container
unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ALL_PROXY all_proxy
ray start --head \
	--temp-dir="${RAY_TMPDIR}" \
	--port="${RAY_PORT}" \
	--dashboard-port="${RAY_DASHBOARD_PORT}" \
	--dashboard-agent-listen-port="${RAY_AGENT_PORT}" \
	--node-ip-address 127.0.0.1 \
	--num-gpus 0 \
	--resources "{\"NPU\": $NUM_NPUS}" \
	--disable-usage-stats \
	--dashboard-host=0.0.0.0

# Build the runtime environment JSON with proper variable substitution
RUNTIME_ENV_JSON=$(cat << EOF
{
  "env_vars": {
    "PYTHONPATH": "${PYTHONPATH}",
    "VIME_ACCELERATOR": "npu",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "HCCL_HOST_SOCKET_PORT_RANGE": "60000-60050",
    "HCCL_NPU_SOCKET_PORT_RANGE": "61000-61050",
    "HCCL_CONNECT_TIMEOUT": "${HCCL_CONNECT_TIMEOUT}",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:False",
    "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES": "1",
    "VLLM_DISABLE_COMPILE_CACHE": "1",
    "TRANSFORMERS_VERBOSITY": "error",
    "RUST_LOG": "vllm_router_rs=warn",
    "LD_LIBRARY_PATH": "${LD_LIBRARY_PATH:-}"
  }
}
EOF
)

ray job submit --address="http://127.0.0.1:${RAY_DASHBOARD_PORT}" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   --working-dir="${VIME_DIR}" \
   -- python3 -u train.py \
   --train-backend megatron \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node 16 \
   "${MODEL_ARGS[@]}" \
   "${CKPT_ARGS[@]}" \
   "${SFT_ARGS[@]}" \
   "${OPTIMIZER_ARGS[@]}" \
   "${PERF_ARGS[@]}" \
   "${MISC_ARGS[@]}" \
   "$@" \
   2>&1 | tee "${LOG_FILE}"
