"""Performance guard: Qwen3.5-35B-A3B GRPO on 8 colocated NPUs.

The actor and two 4-NPU rollout engines share the same 8 NPUs.
NUM_ROLLOUT defaults to 20 steps.

Usage:
    python tests/performance/test_qwen3_5_35B_A3B.py
    PERF_UPDATE_BASELINE=1 python tests/performance/test_qwen3_5_35B_A3B.py
"""

import os
import shlex

from perf_utils import run_guarded_training

CASE = "qwen3_5_35B_A3B"
NUM_ROLLOUT = int(os.environ.get("NUM_ROLLOUT", "20"))

DATA_ROOT = os.environ.get("HF_HOME", "/root/.cache/huggingface")
MODEL_NAME = "Qwen3.5-35B-A3B"
MODEL_DIR = f"{DATA_ROOT}/models/{MODEL_NAME}"
DATASET_DIR = f"{DATA_ROOT}/datasets/dapo-math-17k"


def prepare():
    import vime.utils.external_utils.command_utils as U

    models_dir = shlex.quote(f"{DATA_ROOT}/models")
    datasets_dir = shlex.quote(f"{DATA_ROOT}/datasets")
    model_dir = shlex.quote(MODEL_DIR)
    dataset_dir = shlex.quote(DATASET_DIR)
    U.exec_command(f"mkdir -p {models_dir} {datasets_dir}")
    U.exec_command(f"hf download Qwen/{MODEL_NAME} --local-dir {model_dir}")
    U.exec_command(f"hf download --repo-type dataset zhuzilin/dapo-math-17k " f"--local-dir {dataset_dir}")


def execute():
    model_dir = shlex.quote(MODEL_DIR)
    prompt_data = shlex.quote(f"{DATASET_DIR}/dapo-math-17k.jsonl")

    checkpoint_args = "".join(
        (
            f"--hf-checkpoint {model_dir} ",
            f"--ref-load {model_dir} ",
            f"--load {model_dir} ",
        )
    )

    rollout_args = (
        f"--prompt-data {prompt_data} "
        "--input-key prompt "
        "--label-key label "
        "--apply-chat-template "
        "--rollout-shuffle "
        "--rm-type deepscaler "
        f"--num-rollout {NUM_ROLLOUT} "
        "--rollout-batch-size 8 "
        "--n-samples-per-prompt 8 "
        "--rollout-max-response-len 8192 "
        "--rollout-temperature 1 "
        "--global-batch-size 64 "
        "--balance-data "
    )

    parallel_args = (
        "--tensor-model-parallel-size 2 "
        "--sequence-parallel "
        "--pipeline-model-parallel-size 1 "
        "--context-parallel-size 1 "
        "--expert-model-parallel-size 8 "
        "--expert-tensor-parallel-size 1 "
        "--moe-token-dispatcher-type alltoall "
        "--recompute-granularity full "
        "--recompute-method uniform "
        "--recompute-num-layers 1 "
        "--micro-batch-size 1 "
        "--use-dynamic-batch-size "
        "--max-tokens-per-gpu 9216 "
    )

    grpo_args = (
        "--advantage-estimator grpo "
        "--kl-loss-coef 0.00 "
        "--kl-loss-type low_var_kl "
        "--entropy-coef 0.00 "
        "--eps-clip 0.2 "
        "--eps-clip-high 0.28 "
    )

    optimizer_args = (
        "--optimizer adam "
        "--lr 1e-6 "
        "--lr-decay-style constant "
        "--weight-decay 0.1 "
        "--adam-beta1 0.9 "
        "--adam-beta2 0.98 "
        "--optimizer-cpu-offload "
        "--overlap-cpu-optimizer-d2h-h2d "
        "--use-precision-aware-optimizer "
    )

    capture_sizes = " ".join([str(size) for size in [1, 2, 4, 8, *range(16, 257, 8)]])
    vllm_args = (
        "--vllm-additional-config '{\"weight_nz_mode\":0}' "
        "--rollout-num-gpus-per-engine 4 "
        "--vllm-enable-sleep-mode "
        "--vllm-gpu-memory-utilization 0.65 "
        f"--vllm-cudagraph-capture-sizes {capture_sizes} "
        "--vllm-enable-expert-parallel "
        "--vllm-max-model-len 10240 "
    )

    model_args = (
        "--attention-dropout 0.0 "
        "--hidden-dropout 0.0 "
        "--accumulate-allreduce-grads-in-fp32 "
        "--attention-softmax-in-fp32 "
        "--attention-backend flash "
        "--use-flash-attn "
        "--no-gradient-accumulation-fusion "
        "--qwen-gdn-backend fla_npu "
        "--qwen-gdn-implementation fused_tp "
    )

    runtime_args = (
        "--train-backend megatron "
        "--actor-num-nodes 1 "
        "--actor-num-gpus-per-node 8 "
        "--rollout-num-gpus 8 "
        "--colocate "
        "--clear-memory-per-step "
        "--ci-test "
    )

    train_args = (
        checkpoint_args
        + rollout_args
        + parallel_args
        + grpo_args
        + optimizer_args
        + vllm_args
        + model_args
        + runtime_args
    )

    return run_guarded_training(
        case=CASE,
        train_args=train_args,
        num_gpus=8,
        megatron_model_type="qwen3.5-35B-A3B",
        extra_env={
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "VLLM_ASCEND_ENABLE_NZ": "0",
            "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
            "DISABLE_L2_CACHE": "1",
            "VLLM_USE_AOT_COMPILE": "0",
            "HCCL_BUFFSIZE": "512",  # 1024 -> 512
            "HCCL_BUFFSIZE_EP": "2048",
            "TASK_QUEUE_ENABLE": "1",
        },
        num_rollout=NUM_ROLLOUT,
    )


def main():
    if NUM_ROLLOUT <= 0:
        raise ValueError("NUM_ROLLOUT must be positive.")
    prepare()
    for proxy_var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(proxy_var, None)
    raise SystemExit(execute())


if __name__ == "__main__":
    main()
