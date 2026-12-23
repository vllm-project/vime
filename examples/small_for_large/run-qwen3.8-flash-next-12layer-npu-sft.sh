#!/bin/bash
# Qwen3.8-Flash-Next (GDN + QSA hybrid MoE) SFT on Ascend NPU, 12-layer slice.
# SFT_STAGE selects the stage; each stage's --save-hf output feeds the next:
#   - openhermes: cold start from the pretrained 12-layer slice
#   - metamath: continue from the openhermes stage's saved HF checkpoint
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
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:False"
export HCCL_CONNECT_TIMEOUT=7200
export HCCL_BUFFSIZE=512
export HCCL_BUFFSIZE_EP=512

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

source scripts/models/qwen3.8-flash-next-12layer.sh

# Each stage writes its own sft-<stage> save/log names, so one stage's output
# never overwrites another's.
SFT_STAGE="${SFT_STAGE:-openhermes}"
case "${SFT_STAGE}" in
   openhermes)
      SFT_CKPT="${DATA_ROOT}/models/Qwen3.8-Flash-Next-12layer-ple-mtp"
      SFT_DATA="${DATA_ROOT}/datasets/OpenHermes-2.5/openhermes2_5.parquet"
      ;;
   metamath)
      # the openhermes stage's --save-hf output
      SFT_CKPT="${DATA_ROOT}/checkpoints/Qwen3.8-Flash-Next-12layer-sft-openhermes-hf"
      SFT_DATA="${DATA_ROOT}/datasets/metamath_qwen38/train_sft_Qwen3.8-Flash-Next.parquet"
      ;;
   *)
      echo "SFT_STAGE must be openhermes or metamath, got '${SFT_STAGE}'" >&2
      exit 1
      ;;
esac

CKPT_ARGS=(
   --hf-checkpoint "${SFT_CKPT}"
   --ref-load "${SFT_CKPT}"
   --save "${DATA_ROOT}/checkpoints/Qwen3.8-Flash-Next-12layer-sft-${SFT_STAGE}/"
   --save-hf "${DATA_ROOT}/checkpoints/Qwen3.8-Flash-Next-12layer-sft-${SFT_STAGE}-hf/"
   --save-interval 10000
   --no-save-optim
   --no-load-optim
)

SFT_ARGS=(
   --rollout-function-path vime.rollout.sft_rollout.generate_rollout
   --prompt-data "${SFT_DATA}"
   --input-key messages
   --rollout-shuffle
   --num-epoch 1
   --rollout-batch-size 256
   --global-batch-size 256
   --loss-mask-type qwen3_5
   --loss-type sft_loss
   --calculate-per-token-loss
   --disable-compute-advantages-and-returns
   --debug-train-only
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
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-5
   --lr-decay-style cosine
   --min-lr 1e-6
   --lr-warmup-fraction 0.1
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98

   --use-distributed-optimizer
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
   --train-backend megatron \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node 16 \
   ${MODEL_ARGS[@]} \
   ${CKPT_ARGS[@]} \
   ${SFT_ARGS[@]} \
   ${OPTIMIZER_ARGS[@]} \
   ${PERF_ARGS[@]} \
   ${MISC_ARGS[@]} \
   2>&1 | tee "${DATA_ROOT}/vime_qwen38_flash_next_npu_12layer_sft_${SFT_STAGE}.log"
