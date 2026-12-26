#!/bin/bash

# Stop stale processes from a previous run of this job. Do not use a broad
# `pkill -9 python`: other tasks may share the container.
ray stop --force >/dev/null 2>&1 || true
pkill -9 -f 'ray::' >/dev/null 2>&1 || true
pkill -9 -f 'VLLMEngine|APIServer|EngineCore' >/dev/null 2>&1 || true
pkill -9 -f 'spawn_main' >/dev/null 2>&1 || true
pkill -9 -f 'redis-server' >/dev/null 2>&1 || true
sleep 3

set -ex

export PYTHONUNBUFFERED=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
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

TARGET_MODEL="${TARGET_MODEL:-/data/weights/Qwen3-4B}"
DRAFT_MODEL="${DRAFT_MODEL:-/data/weights/Qwen3-4B-speculator.dflash2}"
PROMPT_DATA="${PROMPT_DATA:-/data/datasets/dapo-math-17k/dapo-math-17k.jsonl}"
DRAFT_CHECKPOINT_PATH="${DRAFT_CHECKPOINT_PATH:-/data/dflash2-output/draft}"
ACTOR_CHECKPOINT_PATH="${ACTOR_CHECKPOINT_PATH:-/data/dflash2-output/actor}"
SAVE_INTERVAL="${SAVE_INTERVAL:-5}"
# RESUME=0: fresh run; existing Draft/Actor checkpoints are archived, not deleted.
# RESUME=1: resume from matching Actor and Draft checkpoints.
RESUME="${RESUME:-0}"
RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-8866}"
RAY_GCS_PORT="${RAY_GCS_PORT:-8880}"
RAY_AGENT_LISTEN_PORT="${RAY_AGENT_LISTEN_PORT:-52578}"
RAY_TEMP_DIR="${RAY_TEMP_DIR:-/tmp/ray_vime_dflash2_8c}"
NUM_ROLLOUT="${NUM_ROLLOUT:-1}"

if [[ ! "${SAVE_INTERVAL}" =~ ^[1-9][0-9]*$ ]]; then
   echo "SAVE_INTERVAL must be a positive integer, got '${SAVE_INTERVAL}'" >&2
   exit 1
fi

case "${RESUME}" in
   0|1) ;;
   *)
      echo "RESUME must be 0 (fresh run) or 1 (resume from checkpoint), got '${RESUME}'" >&2
      exit 1
      ;;
esac

mkdir -p "$(dirname "${DRAFT_CHECKPOINT_PATH}")" "$(dirname "${ACTOR_CHECKPOINT_PATH}")"

if [[ "${RESUME}" == "1" ]]; then
   actor_tracker="${ACTOR_CHECKPOINT_PATH}/latest_checkpointed_iteration.txt"
   draft_checkpoint="${DRAFT_CHECKPOINT_PATH}/draft_latest.pt"
   if [[ ! -f "${actor_tracker}" ]]; then
      echo "RESUME=1 requires an Actor checkpoint tracker at ${actor_tracker}" >&2
      exit 1
   fi
   if [[ ! -f "${draft_checkpoint}" ]]; then
      echo "RESUME=1 requires a Draft checkpoint at ${draft_checkpoint}" >&2
      exit 1
   fi
   saved_step="$(<"${actor_tracker}")"
   if [[ ! "${saved_step}" =~ ^[0-9]+$ ]]; then
      echo "Invalid Actor checkpoint step in ${actor_tracker}: '${saved_step}'" >&2
      exit 1
   fi
   next_rollout=$((saved_step + 1))
   if (( NUM_ROLLOUT <= next_rollout )); then
      echo "RESUME=1: Actor checkpoint is at rollout ${saved_step}; NUM_ROLLOUT=${NUM_ROLLOUT} leaves no rollout to run (need at least $((next_rollout + 1)))" >&2
      exit 1
   fi
   # Megatron asserts the optimizer-scheduler total iteration count matches
   # the checkpoint. A resume that extends NUM_ROLLOUT changes that total, so
   # rebuild the scheduler from the current args while still restoring the
   # checkpoint step progress (and optimizer state).
   CKPT_ARGS=(
      --hf-checkpoint "${TARGET_MODEL}/"
      --load "${ACTOR_CHECKPOINT_PATH}/"
      --ref-load "${TARGET_MODEL}/"
      --save "${ACTOR_CHECKPOINT_PATH}"
      --save-interval "${SAVE_INTERVAL}"
      --override-opt-param-scheduler
   )
else
   for checkpoint_dir in "${DRAFT_CHECKPOINT_PATH}" "${ACTOR_CHECKPOINT_PATH}"; do
      if [[ -e "${checkpoint_dir}" ]]; then
         archive_path="${checkpoint_dir}.retired-$(date +%Y%m%d-%H%M%S)-$$"
         echo "Fresh run: preserving existing checkpoint ${checkpoint_dir} at ${archive_path}"
         mv "${checkpoint_dir}" "${archive_path}"
      fi
   done
   mkdir -p "${DRAFT_CHECKPOINT_PATH}" "${ACTOR_CHECKPOINT_PATH}"
   CKPT_ARGS=(
      --hf-checkpoint "${TARGET_MODEL}/"
      --load "${TARGET_MODEL}/"
      --ref-load "${TARGET_MODEL}/"
      --save "${ACTOR_CHECKPOINT_PATH}"
      --save-interval "${SAVE_INTERVAL}"
   )
fi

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
   --vllm-speculative-config "{\"method\":\"dflash\",\"model\":\"${DRAFT_MODEL}\",\"num_speculative_tokens\":7}"
)

DRAFT_ARGS=(
   --enable-external-draft-training
   --draft-algorithm dflash2
   --draft-model-path "${DRAFT_MODEL}"
   --draft-dflash2-loss-fn '{"ce":0.1,"tv":0.9}'
   --draft-dflash2-selector-loss-alpha 0.1
   --draft-checkpoint-path "${DRAFT_CHECKPOINT_PATH}"
   --draft-save-interval "${SAVE_INTERVAL}"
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

ray start --head --num-gpus 0 --resources '{"NPU": 8}' --node-ip-address 127.0.0.1 --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-agent-listen-port="${RAY_AGENT_LISTEN_PORT}" --dashboard-port="${RAY_DASHBOARD_PORT}" --port="${RAY_GCS_PORT}" --temp-dir="${RAY_TEMP_DIR}"

ray job submit --address="http://127.0.0.1:${RAY_DASHBOARD_PORT}" \
-- python3 train.py \
--actor-num-nodes 1 \
--actor-num-gpus-per-node 4 \
--rollout-num-gpus 4 \
"${MODEL_ARGS[@]}" \
"${CKPT_ARGS[@]}" \
"${ROLLOUT_ARGS[@]}" \
"${OPTIMIZER_ARGS[@]}" \
"${GRPO_ARGS[@]}" \
"${PERF_ARGS[@]}" \
"${VLLM_ARGS[@]}" \
"${DRAFT_ARGS[@]}" \
"${MISC_ARGS[@]}"
