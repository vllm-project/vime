#!/bin/bash
# Qwen3.8-Flash-Next (GDN + QSA hybrid MoE) GRPO on Ascend NPU, 12-layer slice.
# Mirrors run-qwen3.5-35B-A3B-npu.sh; loads the metamath SFT stage's HF checkpoint.
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
cd "${SCRIPT_DIR}/../.."
DATA_ROOT="${DATA_ROOT:-${HF_HOME:-/root}}"

export PYTHONUNBUFFERED=1
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050
export HYDRA_FULL_ERROR=1
export DISABLE_L2_CACHE=1
export VLLM_ASCEND_ENABLE_NZ=0
export VLLM_USE_AOT_COMPILE=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export HCCL_CONNECT_TIMEOUT=7200
export HCCL_BUFFSIZE=512
export HCCL_BUFFSIZE_EP=512

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

source scripts/models/qwen3.8-flash-next-12layer.sh

CKPT_ARGS=(
   # the metamath SFT stage's saved HF checkpoint (run-qwen3.8-flash-next-12layer-npu-sft.sh)
   --hf-checkpoint "${DATA_ROOT}/checkpoints/Qwen3.8-Flash-Next-12layer-sft-metamath-hf"
   --load "${DATA_ROOT}/checkpoints/Qwen3.8-Flash-Next-12layer-sft-metamath-hf"
   --ref-load "${DATA_ROOT}/checkpoints/Qwen3.8-Flash-Next-12layer-sft-metamath-hf"
   --save "${DATA_ROOT}/checkpoints/Qwen3.8-Flash-Next-12layer_vime_npu/"
   --save-hf "${DATA_ROOT}/checkpoints/Qwen3.8-Flash-Next-12layer_vime_npu_hf/"
   --no-save-optim
   --save-interval 50
)

ROLLOUT_ARGS=(
   --prompt-data "${DATA_ROOT}/datasets/gsm8k/train.parquet"
   --input-key messages
   --label-key label
   --apply-chat-template
   --rollout-shuffle
   --rm-type math
   --num-rollout 200
   --rollout-batch-size 32
   --n-samples-per-prompt 8
   --rollout-max-response-len 2048
   --rollout-temperature 1
   --global-batch-size 256
   --balance-data
   --use-rollout-routing-replay
)

EVAL_ARGS=(
   --eval-interval 50
   --eval-prompt-data gsm8k "${DATA_ROOT}/datasets/gsm8k/test.parquet"@[0:250]
   --eval-input-key messages
   --eval-label-key label
   --n-samples-per-eval-prompt 16
   --eval-max-response-len 16384
   --eval-top-p 1
)

PERF_ARGS=(
   --tensor-model-parallel-size 2
   --sequence-parallel
   --pipeline-model-parallel-size 2
   --context-parallel-size 1
   --expert-model-parallel-size 4
   --expert-tensor-parallel-size 1
   --moe-token-dispatcher-type alltoall

   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1

   --micro-batch-size 1
   --use-dynamic-batch-size
   --max-tokens-per-gpu 9216
   --log-probs-chunk-size 1024
   --data-pad-size-multiplier 1024
)

GRPO_ARGS=(
   --advantage-estimator grpo
   # --use-kl-loss
   --kl-loss-coef 0.00
   --kl-loss-type low_var_kl
   --entropy-coef 0.00
   --eps-clip 0.2
   --eps-clip-high 0.28
   --disable-grpo-std-normalization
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
   --rollout-num-gpus-per-engine 8
   --vllm-gpu-memory-utilization 0.5
   --vllm-cudagraph-capture-sizes 1 2 4 8 $(seq 16 8 256)
   --vllm-enable-expert-parallel
   --vllm-data-parallel-size 2
)

MISC_ARGS=(
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash

   --no-gradient-accumulation-fusion
   # Megatron->HF weight-sync dispatch (also defaults from the HF config class
   # name; explicit here for clarity)
   --model-name qwen4_exp
   # Ascend NPU GDN kernels; fused TP-sharded GDN like Qwen3.5/3.6 on NPU
   --qwen-gdn-implementation fused_tp
   --qwen-gdn-backend fla_npu
)

# An external head must be started with the device environment above.
if [[ -z "${RAY_API_SERVER_ADDRESS:-}" ]]; then
   ray start --head --num-gpus 0 --resources '{"NPU": 16}' --node-ip-address 127.0.0.1 --disable-usage-stats --dashboard-port=8265
fi

ray job submit --address="${RAY_API_SERVER_ADDRESS:-http://127.0.0.1:8265}" \
   -- python3 "$PWD/train.py" \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node 8 \
   --rollout-num-gpus 8 \
   "${MODEL_ARGS[@]}" \
   "${CKPT_ARGS[@]}" \
   "${ROLLOUT_ARGS[@]}" \
   "${OPTIMIZER_ARGS[@]}" \
   "${GRPO_ARGS[@]}" \
   "${PERF_ARGS[@]}" \
   "${EVAL_ARGS[@]}" \
   "${VLLM_ARGS[@]}" \
   "${MISC_ARGS[@]}" \
   2>&1 | tee "${DATA_ROOT}/vime_qwen38_flash_next_npu_12layer.log"
