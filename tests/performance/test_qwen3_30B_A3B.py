"""Performance guard: Qwen3-30B-A3B GRPO on 8 NPUs (colocate), 100 rollout steps.

Parameters match the verified 30B reference (2026-11-28). Step 1 only:
per-build chart with baseline bands + summary table + JSON.

Usage:
    python tests/performance/test_qwen3_30B_A3B.py
    PERF_UPDATE_BASELINE=1 python tests/performance/test_qwen3_30B_A3B.py
"""

import os
import shlex

from perf_utils import run_guarded_training

CASE = "qwen3_30B_A3B"
NUM_ROLLOUT = int(os.environ.get("NUM_ROLLOUT", "20"))

DATA_ROOT = os.environ.get("HF_HOME", "/root/.cache/huggingface")
MODEL_DIR = f"{DATA_ROOT}/models/Qwen3-30B-A3B"
DATASET_DIR = f"{DATA_ROOT}/datasets/dapo-math-17k"


def prepare():
    import vime.utils.external_utils.command_utils as U

    models_dir = shlex.quote(f"{DATA_ROOT}/models")
    datasets_dir = shlex.quote(f"{DATA_ROOT}/datasets")
    model_dir = shlex.quote(MODEL_DIR)
    dataset_dir = shlex.quote(DATASET_DIR)
    U.exec_command(f"mkdir -p {models_dir} {datasets_dir}")
    U.exec_command(f"hf download Qwen/Qwen3-30B-A3B --local-dir {model_dir}")
    U.exec_command(f"hf download --repo-type dataset zhuzilin/dapo-math-17k " f"--local-dir {dataset_dir}")


def execute():
    model_dir = shlex.quote(MODEL_DIR)
    prompt_data = shlex.quote(f"{DATASET_DIR}/dapo-math-17k.jsonl")

    checkpoint_args = "".join(
        (
            f"--hf-checkpoint {model_dir} ",
            f"--load {model_dir} ",
            f"--ref-load {model_dir} ",
            "--no-load-optim ",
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
        "--rollout-batch-size 8 "  # 32 -> 8
        "--n-samples-per-prompt 8 "
        "--rollout-max-response-len 8192 "
        "--rollout-temperature 1 "
        "--global-batch-size 64 "  # 256 -> 64
        "--balance-data "
    )

    parallel_args = (
        "--tensor-model-parallel-size 4 "
        "--sequence-parallel "
        "--pipeline-model-parallel-size 1 "
        "--context-parallel-size 1 "
        "--expert-model-parallel-size 8 "
        "--expert-tensor-parallel-size 1 "
        "--moe-token-dispatcher-type alltoall "
        "--recompute-granularity full "
        "--recompute-method uniform "
        "--recompute-num-layers 1 "
        "--use-dynamic-batch-size "
        "--max-tokens-per-gpu 20480 "
        "--micro-batch-size 1 "
    )

    grpo_args = (
        "--advantage-estimator grpo "
        "--use-kl-loss "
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

    vllm_args = (
        "--vllm-additional-config '{\"weight_nz_mode\":0}' "
        "--rollout-num-gpus-per-engine 4 "
        "--vllm-enable-sleep-mode "
        "--vllm-enable-expert-parallel "
        "--vllm-gpu-memory-utilization 0.7 "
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
    )

    runtime_args = (
        "--train-backend megatron "
        "--actor-num-nodes 1 "
        "--actor-num-gpus-per-node 8 "
        "--rollout-num-gpus 8 "
        "--colocate "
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
        megatron_model_type="qwen3-30B-A3B",
        extra_env={
            "DISABLE_L2_CACHE": "1",
            "VLLM_USE_AOT_COMPILE": "0",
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
