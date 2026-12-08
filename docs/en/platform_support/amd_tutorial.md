# AMD ROCm

<<<<<<< ours
This document will guide you through setting up the environment and getting started with vime on AMD ROCm, covering environment configuration, data preparation, weight conversion, and training startup.

## Basic Environment Setup

### Pull and Start Docker Container

Execute the following commands to pull the latest ROCm image and start a persistent container:

```shell
# Pull the ROCm image
docker pull vllm/vime-rocm

# Start the container
docker run -d --name vime --ulimit nofile=1048576:1048576 \
  --ipc=host --network=host --device=/dev/kfd --device=/dev/dri \
  --security-opt seccomp=unconfined --group-add video --privileged \
  -e WANDB_API_KEY=$wandb_key vllm/vime-rocm
# wandb key is optional if you want to track with WandB

# Enter the container
docker exec -it vime bash
```

## Model and Dataset Download

Download the required model and training dataset using `huggingface_hub`:

```bash
# Download model weights (Qwen3-8B)
hf download Qwen/Qwen3-8B --local-dir /root/Qwen3-8B

# Download training dataset (dapo-math-17k)
hf download zhuzilin/dapo-math-17k --repo-type dataset --local-dir /root/dapo-math-17k
```

## Model Weight Conversion

### HF → Megatron torch_dist ckpt

Use Vime's built-in Hugging Face-to-Megatron loader for conversion. Load the model configuration for Qwen3-8B, then run the conversion with `--use-cpu-initialization` to initialize and save model weights on CPU. Retain the ROCm-specific flags `--no-gradient-accumulation-fusion` and `--attention-backend flash`.

```bash
cd /root/vime && source scripts/models/qwen3-8B.sh

HIP_VISIBLE_DEVICES=0 PYTHONPATH=/root/vime:/root/Megatron-LM \
  torchrun --nproc-per-node=1 tools/convert_hf_to_torch_dist.py "${MODEL_ARGS[@]}" \
  --no-gradient-accumulation-fusion --use-cpu-initialization --attention-backend flash \
  --hf-checkpoint /root/Qwen3-8B --save /root/Qwen3-8B_torch_dist
```

> **Note**: On ROCm, use `HIP_VISIBLE_DEVICES` in place of `CUDA_VISIBLE_DEVICES` to select GPUs. The shared conversion script supports CPU initialization through `--use-cpu-initialization`; retain `--attention-backend flash` and `--no-gradient-accumulation-fusion` when adapting this recipe.

## Training

Run training using the ROCm-specific script. `VISIBLE_GPUS` specifies which GPUs to use, and `NUM_ROLLOUT` controls the total number of sampling→training rounds. The script automatically unsets NVTE environment variables that are not needed on ROCm.

```bash
NUM_ROLLOUT=100 VISIBLE_GPUS=0,1 bash scripts/run-qwen3-8B-amd.sh
```
=======
This tutorial explains how to run slime with the ROCm image.

Supported GPU architectures:

- MI300X / MI325X (gfx942)
- MI350X / MI355X (gfx950)

This tutorial uses gfx942 as the example; the workflow for gfx950 is the same. To use gfx950, set `--build-arg GPU_TARGET` to `gfx950` when building the image, and replace the `_gfx942` suffix of the image tag in the following commands with `_gfx950`.

## Environment Setup

Build the image (run from the root of the slime repository):

```bash
docker build --build-arg GPU_TARGET=gfx942 -t amdagi/slime:rocm7.15_torch2.12_py3.12_gfx942 -f docker/Dockerfile.rocm .
```

Or pull the prebuilt image:

```bash
docker pull amdagi/slime:rocm7.15_torch2.12_py3.12_gfx942
```

Start the container:

```bash
docker run --rm -it \
  --device /dev/dri --device /dev/kfd \
  --group-add video --cap-add SYS_PTRACE \
  --security-opt seccomp=unconfined \
  --ipc=host --shm-size=128g \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  amdagi/slime:rocm7.15_torch2.12_py3.12_gfx942 /bin/bash
```

## Model and Data

```bash
hf download Qwen/Qwen3-4B-Instruct-2507 --local-dir /root/Qwen3-4B-Instruct-2507
hf download --repo-type dataset zhuzilin/dapo-math-17k \
  --local-dir /root/dapo-math-17k
hf download --repo-type dataset zhuzilin/aime-2024 \
  --local-dir /root/aime-2024
```

## Weight Conversion

Before running weight conversion or training, run the following command:

```bash
cat > /root/Megatron-LM/megatron/core/dist_checkpointing/strategies/filesystem_async.py <<'EOF'
import importlib
import sys

sys.modules[__name__] = importlib.import_module("nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async")
EOF
```

Otherwise both weight conversion and training fail with:

```text
ModuleNotFoundError: No module named 'megatron.core.dist_checkpointing.strategies.filesystem_async'
```

On ROCm, the shared conversion script requires `--use-cpu-initialization` so that model weights are initialized and saved on CPU.

```bash
cd /root/slime
source scripts/models/qwen3-4B-Instruct-2507.sh
PYTHONPATH=/workspace/Megatron-LM-amd_version python tools/convert_hf_to_torch_dist.py \
  "${MODEL_ARGS[@]}" \
  --no-gradient-accumulation-fusion \
  --use-cpu-initialization \
  --hf-checkpoint /root/Qwen3-4B-Instruct-2507 \
  --save /root/Qwen3-4B-Instruct-2507_torch_dist
```

Replace `PYTHONPATH` with the actual Megatron-LM install path in the image.

## Training
>>>>>>> theirs

### Configuration Notes

- **VISIBLE_GPUS**
    - Two free GPU indices.
    - Script masks execution to these GPUs, avoids clashes.
    - Uses:
        - TP = 2
        - Single vLLM engine
        - Colocate mode
        - DP = 1
- **NUM_ROLLOUT**
    - Number of training steps.
    - Default is **3** for a smoke test.
- Each run requires approximately **230 GB** across the two selected GPUs.
- Launch only on GPUs with sufficient free memory.

> **Final note**: After finishing the run, if rerunning with a different `NUM_ROLLOUT`, make sure to clear the save directory to avoid mismatch error.
```bash
<<<<<<< ours
rm -rf /root/Qwen3-8B_vime/
=======
cd /root/slime
VIME_DIR=/root MODEL_DIR=/root DATA_DIR=/root \
  bash scripts/run-qwen3-4B-amd.sh
>>>>>>> theirs
```

The script disables gradient-accumulation fusion with `--no-gradient-accumulation-fusion`. Ray GPU visibility is controlled by `RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES` and `HIP_VISIBLE_DEVICES`; keep these settings when modifying the launch script.
