#!/usr/bin/env bash
# Single-node, colocated GRPO: training and rollout share 8 NPUs.
set -eo pipefail

# Run from the vime repository root.
source "${ASCEND_HOME:-/usr/local/Ascend}/ascend-toolkit/set_env.sh"

DATA_ROOT="${DATA_ROOT:-${HF_HOME:-/root}}"
MODEL_DIR="${MODEL_DIR:-${DATA_ROOT}/models/Qwen3.8-27B}"
DATASET_DIR="${DATASET_DIR:-${DATA_ROOT}/datasets/dapo-math-17k}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${DATA_ROOT}/checkpoints/Qwen3.8-27B_vime_npu}"
LOG_FILE="${LOG_FILE:-${DATA_ROOT}/vime_qwen38_27b_npu.log}"
NUM_ROLLOUT="${NUM_ROLLOUT:-100}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
RAY_PORT_BASE="${RAY_PORT_BASE:-18479}"
if ! [[ "${RAY_PORT_BASE}" =~ ^[1-9][0-9]*$ ]] || ((RAY_PORT_BASE < 1024 || RAY_PORT_BASE > 64000)); then
   echo "RAY_PORT_BASE must be an integer between 1024 and 64000" >&2
   exit 1
fi

for input_file in "${MODEL_DIR}/config.json" "${DATASET_DIR}/dapo-math-17k.jsonl"; do
   if [[ ! -f "${input_file}" ]]; then
      echo "Missing input: ${input_file}. Finish downloading the model and dataset before running." >&2
      exit 1
   fi
done
mkdir -p "${CHECKPOINT_DIR}" "$(dirname -- "${LOG_FILE}")"

export PYTHONUNBUFFERED=1
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-60000-60050}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-61000-61050}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-600}"
export DISABLE_L2_CACHE=1
export VLLM_USE_AOT_COMPILE=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENGINE_ITERATION_TIMEOUT_S=900
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:False"
export PYTHONPATH="${PWD}:/root/Megatron-LM:${PYTHONPATH:-}"

unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export no_proxy="${no_proxy:+${no_proxy},}localhost,127.0.0.1,${MASTER_ADDR}"
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}localhost,127.0.0.1,${MASTER_ADDR}"

# Qwen3.8-27B uses the Qwen3.5 dense hybrid-attention model spec.
source scripts/models/qwen3.5-27B.sh

CKPT_ARGS=(
   --hf-checkpoint "${MODEL_DIR}"
   --load "${MODEL_DIR}"
   --ref-load "${MODEL_DIR}"
   --save "${CHECKPOINT_DIR}"
   --save-interval 25
   --ckpt-format torch_dist
)

ROLLOUT_ARGS=(
   --prompt-data "${DATASET_DIR}/dapo-math-17k.jsonl"
   --input-key prompt
   --label-key label
   --apply-chat-template
   --rollout-shuffle
   --rm-type dapo
   --reward-key score
   --num-rollout "${NUM_ROLLOUT}"
   --rollout-batch-size 32
   --n-samples-per-prompt 8
   --rollout-max-prompt-len 1024
   --rollout-max-response-len 4096
   --rollout-max-context-len 5120
   --rollout-temperature 1
   --global-batch-size 256
   --balance-data
)

PERF_ARGS=(
   --tensor-model-parallel-size 4
   --sequence-parallel
   --pipeline-model-parallel-size 2
   --context-parallel-size 1
   --expert-model-parallel-size 1
   --expert-tensor-parallel-size 1

   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1

   --micro-batch-size 1
   --use-dynamic-batch-size
   --max-tokens-per-gpu 4096
   --log-probs-chunk-size 1024
   --seq-length 5120
)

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
   --optimizer-cpu-offload
   --overlap-cpu-optimizer-d2h-h2d
   --use-precision-aware-optimizer
)

VLLM_ARGS=(
   --rollout-num-gpus-per-engine 4
   --vllm-additional-config '{"weight_nz_mode":0}'
   --vllm-compilation-config '{"cudagraph_mode":"PIECEWISE"}'
   --vllm-cudagraph-capture-sizes 8 16 32 64 96 128
   --vllm-gpu-memory-utilization 0.7
   --vllm-max-model-len 5120
)

MISC_ARGS=(
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
   --loss-mask-type qwen3_5
   --use-flash-attn
   --no-gradient-accumulation-fusion
   --qwen-gdn-backend fla_npu
   --qwen-gdn-implementation fused_tp
)

# Use a separate Ray session and ports, leaving other jobs running.
RAY_TEMP_DIR="$(mktemp -d /tmp/vime-qwen38-ray.XXXXXX)"
ray start --head --node-ip-address "${MASTER_ADDR}" \
   --port "${RAY_PORT_BASE}" --ray-client-server-port "$((RAY_PORT_BASE + 1))" \
   --dashboard-port "$((RAY_PORT_BASE + 2))" \
   --dashboard-agent-listen-port "$((RAY_PORT_BASE + 3))" \
   --dashboard-agent-grpc-port "$((RAY_PORT_BASE + 4))" \
   --runtime-env-agent-port "$((RAY_PORT_BASE + 5))" \
   --node-manager-port "$((RAY_PORT_BASE + 6))" --object-manager-port "$((RAY_PORT_BASE + 7))" \
   --min-worker-port "$((RAY_PORT_BASE + 100))" --max-worker-port "$((RAY_PORT_BASE + 1099))" \
   --temp-dir "${RAY_TEMP_DIR}" --num-gpus 0 --resources '{"NPU":8}' \
   --disable-usage-stats --dashboard-host "${MASTER_ADDR}"

echo "Ray dashboard: http://${MASTER_ADDR}:$((RAY_PORT_BASE + 2))"
echo "Training log: ${LOG_FILE}"
ray job submit --address="http://${MASTER_ADDR}:$((RAY_PORT_BASE + 2))" \
   -- python3 "$PWD/train.py" \
   --train-backend megatron \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node 8 \
   --num-gpus-per-node 8 \
   --rollout-num-gpus 8 \
   --colocate \
   --train-memory-margin-bytes 8589934592 \
   "${MODEL_ARGS[@]}" \
   "${CKPT_ARGS[@]}" \
   "${ROLLOUT_ARGS[@]}" \
   "${OPTIMIZER_ARGS[@]}" \
   "${GRPO_ARGS[@]}" \
   "${PERF_ARGS[@]}" \
   "${VLLM_ARGS[@]}" \
   "${MISC_ARGS[@]}" \
   2>&1 | tee "${LOG_FILE}"
