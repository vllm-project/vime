# NPU

⚠️ If you encounter problems running vime on Ascend NPU, feel free to open an
issue on [vllm-project/vime](https://github.com/vllm-project/vime/issues).

## Introduction

If you are running vime on Ascend NPU, please refer to the following materials.
This tutorial explains how to set up the runtime environment and provides an
end-to-end example for running GRPO training. It uses the **Megatron** training
backend together with the **vLLM Ascend** rollout backend, synchronizing actor
weights to vLLM through the native HCCL weight-sync path.

The current NPU support targets Ascend **Atlas A2 / A3 / A5** (aarch64) hosts with the
Ascend driver and **CANN 9.2.1** (Toolkit, Kernels, and NNAL/ATB) installed.
Only `python==3.12` is supported.

## Docker

The recommended path for validation is the published vime NPU image.

| Hardware | Release | Latest |
| --- | --- | --- |
| Atlas A2 | `quay.io/ascend/vime:v0.4.0-a2` | `quay.io/ascend/vime:main-a2` |
| Atlas A3 | `quay.io/ascend/vime:v0.4.0-a3` | `quay.io/ascend/vime:main-a3` |
| Atlas A5 | `quay.io/ascend/vime:v0.4.0-a5` | `quay.io/ascend/vime:main-a5` |

The example below uses Atlas A3. For A2 or A5, set `IMAGE` to the corresponding image name from the table.

```bash
export IMAGE=quay.io/ascend/vime:v0.4.0-a3
# To use the latest image, uncomment the next line.
# export IMAGE=quay.io/ascend/vime:main-a3

docker pull "${IMAGE}"
```

For source builds and dependency debugging, the patch list and pinned commits are
documented in [`docker/npu_patch/README.md`](https://github.com/vllm-project/vime/blob/main/docker/npu_patch/README.md).

## Quick Start

### Environment Setup

Start the container, mounting the Ascend devices and driver files. Device names
and driver mount paths vary by host; reuse the mounts from a known working vLLM
Ascend container if the layout differs.

```bash
docker run -d --name vime-npu -it --net=host --shm-size=1024g \
    --privileged=true \
    --cap-add=SYS_PTRACE \
    --device=/dev/davinci_manager \
    --device=/dev/hisi_hdc \
    --device=/dev/devmm_svm \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /usr/local/dcmi:/usr/local/dcmi \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
    -v /usr/local/sbin:/usr/local/sbin \
    -v /home:/home \
    -v /mnt:/mnt \
    -v /tmp:/tmp \
    -v /data:/data \
    -v /usr/share/zoneinfo/Asia/Shanghai:/etc/localtime \
    "${IMAGE}"

docker exec -it vime-npu bash
```

Inside the container, initialize the CANN environment before training:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
```

### Prepare Model and Data

Set `MODEL_ROOT` to a host-visible directory that will hold both the checkpoint
and the dataset, then download the Qwen3-4B checkpoint and the DAPO Math 17K
dataset:

```bash
export MODEL_ROOT=/root
mkdir -p ${MODEL_ROOT}/models ${MODEL_ROOT}/datasets

# hf checkpoint
hf download Qwen/Qwen3-4B \
  --local-dir ${MODEL_ROOT}/models/Qwen3-4B

# train data
hf download --repo-type dataset zhuzilin/dapo-math-17k \
  --local-dir ${MODEL_ROOT}/datasets/dapo-math-17k
```

### Example: Qwen3-4B

We provide an example to run GRPO training with
[Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) on 8 NPUs (4 for the actor,
4 for rollout), please refer to:
[scripts/run-qwen3-4B-npu.sh](../../../scripts/run-qwen3-4B-npu.sh).
Just run:

```bash
cd /root/vime
set -o pipefail

# Source these explicitly if not already initialized by the image.
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

DATA_ROOT="${MODEL_ROOT:-/root}" bash scripts/run-qwen3-4B-npu.sh \
  2>&1 | tee /root/vime/train_qwen3_4b_vllm.log
```

The full log is written to `/root/vime/train_qwen3_4b_vllm.log`.

⚠️ Note: The main difference between the NPU training script and the NVIDIA one
is the Ascend-specific environment variables — `ASCEND_RT_VISIBLE_DEVICES`
selects the NPUs, and `RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1` lets
Ray schedule them correctly. The reference target is an Atlas A3 host with 16
visible NPUs; on an 8-NPU host, set
`ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`.

We show the training script below:

```bash
set -eo pipefail
cd /root/vime
source "${ASCEND_HOME:-/usr/local/Ascend}/ascend-toolkit/set_env.sh"
source "${ASCEND_HOME:-/usr/local/Ascend}/nnal/atb/set_env.sh"
export PYTHONUNBUFFERED=1
export VIME_ACCELERATOR=npu
export PYTHONPATH="/root/Megatron-LM/:/root/MegatronAdaptor:/root/TransformerEngineNPU:$PYTHONPATH"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export CUDA_DEVICE_MAX_CONNECTIONS=1
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-600}"
export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050
export HYDRA_FULL_ERROR=1
export MASTER_PORT=$(shuf -i 20000-65000 -n 1)  # or any free port
export DISABLE_L2_CACHE=1
export VLLM_USE_AOT_COMPILE=0

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

SCRIPT_DIR="/root/vime/scripts/"
source "${SCRIPT_DIR}/models/qwen3-4B.sh"
LOG_FILE="/root/vime/train_qwen3_4b_vllm.log"
MODEL_ROOT="${MODEL_ROOT:-/root}"

export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
if ! ray status >/dev/null 2>&1; then
  ray start --head --num-gpus 0 --resources '{"NPU": 8}' \
    --node-ip-address "$MASTER_ADDR" --disable-usage-stats \
    --dashboard-host=0.0.0.0 --dashboard-port=8265
fi

ray job submit --address="http://${MASTER_ADDR}:8265" \
  -- python3 train.py \
  --train-backend megatron \
  --actor-num-nodes 1 \
  --actor-num-gpus-per-node 4 \
  --rollout-num-gpus 4 \
  --rollout-num-gpus-per-engine 4 \
  "${MODEL_ARGS[@]}" \
  \
  --hf-checkpoint "${MODEL_ROOT}/models/Qwen3-4B/" \
  --ref-load "${MODEL_ROOT}/models/Qwen3-4B/" \
  \
  --prompt-data "${MODEL_ROOT}/datasets/dapo-math-17k/dapo-math-17k.jsonl" \
  --input-key prompt \
  --label-key label \
  --apply-chat-template \
  --rollout-shuffle \
  --rm-type math \
  \
  --vllm-additional-config '{"weight_nz_mode":0}' \
  --vllm-gpu-memory-utilization 0.6 \
  --vllm-enable-sleep-mode \
  --vllm-max-model-len 4096 \
  \
  --num-rollout 200 \
  --rollout-batch-size 32 \
  --n-samples-per-prompt 8 \
  --rollout-max-response-len 2048 \
  --rollout-temperature 1.0 \
  --global-batch-size 256 \
  --balance-data \
  \
  --advantage-estimator grpo \
  --kl-loss-coef 0.0 \
  --kl-loss-type low_var_kl \
  --kl-coef 0.00 \
  --entropy-coef 0.0 \
  --eps-clip 0.2 \
  --eps-clip-high 0.28 \
  \
  --optimizer adam \
  --lr 1e-6 \
  --lr-decay-style constant \
  --weight-decay 0.1 \
  --adam-beta1 0.9 \
  --adam-beta2 0.98 \
  --optimizer-cpu-offload \
  --overlap-cpu-optimizer-d2h-h2d \
  --use-precision-aware-optimizer \
  \
  --tensor-model-parallel-size 4 \
  --pipeline-model-parallel-size 1 \
  --context-parallel-size 1 \
  --expert-model-parallel-size 1 \
  --expert-tensor-parallel-size 1 \
  --recompute-granularity full \
  --recompute-method uniform \
  --recompute-num-layers 1 \
  --use-dynamic-batch-size \
  --max-tokens-per-gpu 8192 \
  --load "${MODEL_ROOT}/models/Qwen3-4B" \
  \
  --attention-dropout 0.0 \
  --hidden-dropout 0.0 \
  --accumulate-allreduce-grads-in-fp32 \
  --attention-softmax-in-fp32 \
  --attention-backend flash \
  --micro-batch-size 1 \
  --use-flash-attn \
  \
  2>&1 | tee -a "$LOG_FILE"
```
