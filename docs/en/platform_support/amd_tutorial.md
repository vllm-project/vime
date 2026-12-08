# AMD ROCm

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
rm -rf /root/Qwen3-8B_vime/
```
## ROCm 7.15 (MI300X / MI325X and MI350X / MI355X)

In addition to the default `vllm/vime-rocm` (`docker/Dockerfile.rocm`) image, Vime provides a parallel ROCm 7.15 build recipe (`docker/Dockerfile.rocm7.15`, based on `rocm/primus:v26.5`) supporting:

- MI300X / MI325X (`gfx942`, default)
- MI350X / MI355X (`gfx950`)

Build from the repository root:

```bash
# MI300X / MI325X (gfx942)
DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile.rocm7.15 \
  --build-arg BUILD_ROCM_ARCH=gfx942 -t vime-rocm715:gfx942 .

# MI350X / MI355X (gfx950)
DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile.rocm7.15 \
  --build-arg BUILD_ROCM_ARCH=gfx950 -t vime-rocm715:gfx950 .
```

Start the container:

```bash
docker run --rm -it \
  --device /dev/dri --device /dev/kfd \
  --group-add video --cap-add SYS_PTRACE \
  --security-opt seccomp=unconfined \
  --ipc=host --shm-size=128g \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  vime-rocm715:gfx942 /bin/bash
```

The container entrypoint clears `NVTE_FLASH_ATTN`, `NVTE_FUSED_ATTN`, and `NVTE_UNFUSED_ATTN` so Megatron honors `--attention-backend`, and pins `GPU_ARCHS` to `BUILD_ROCM_ARCH`. Keep `--no-gradient-accumulation-fusion`, `--use-cpu-initialization` (for weight conversion), `RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES`, and `HIP_VISIBLE_DEVICES` when running training scripts.
