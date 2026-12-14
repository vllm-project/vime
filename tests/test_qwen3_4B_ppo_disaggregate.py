"""Disaggregated Qwen3-4B PPO on eight GPUs, or four GPUs with --sparse-ppo."""

import argparse
import os
import tempfile

import vime.utils.external_utils.command_utils as U


ENABLE_EVAL = bool(int(os.environ.get("VIME_TEST_ENABLE_EVAL", "1")))

MODEL_NAME = "Qwen3-4B"
MODEL_TYPE = "qwen3-4B"
MODEL_DIR = f"/root/models/{MODEL_NAME}"
NUM_GPUS = 8


def prepare(*, sparse_ppo=False):
    U.exec_command("mkdir -p /root/models /root/datasets")
    U.exec_command(f"hf download Qwen/{MODEL_NAME} --local-dir {MODEL_DIR}")
    U.hf_download_dataset("zhuzilin/dapo-math-17k")
    if not sparse_ppo:
        if ENABLE_EVAL:
            U.hf_download_dataset("zhuzilin/aime-2024")
        U.convert_checkpoint(model_name=MODEL_NAME, megatron_model_type=MODEL_TYPE, num_gpus_per_node=NUM_GPUS)


def execute(*, sparse_ppo=False):
    if sparse_ppo:
        # TP2 Actor and Critic alternate on two GPUs. The TP2 rollout engine owns the other two.
        num_gpus = 4
        mode_args = (
            f"--load {MODEL_DIR} --ref-load {MODEL_DIR} --no-load-optim "
            "--update-weight-mode delta --update-weight-transport sparse "
            "--context-parallel-size 1 "
            "--num-rollout 3 --rollout-max-response-len 128 --rollout-data-transport object-store "
            # Short completions can all score zero. Keep an entropy gradient for the Actor.
            "--entropy-coef 0.001 "
            "--vllm-gpu-memory-utilization 0.6 --vllm-max-num-seqs 16 "
            "--vllm-enforce-eager --vllm-enable-scale-out "
        )
    else:
        num_gpus = NUM_GPUS
        mode_args = (
            f"--ref-load /root/{MODEL_NAME}_torch_dist "
            "--context-parallel-size 2 "
            "--num-rollout 2 --rollout-max-response-len 8192 --rollout-data-transport nixl "
            "--use-kl-loss --entropy-coef 0.00 "
            "--vllm-gpu-memory-utilization 0.8 --vllm-max-num-seqs 512 --vllm-max-cudagraph-capture-size 16 "
        )

    rollout_args = (
        "--prompt-data /root/datasets/dapo-math-17k/dapo-math-17k.jsonl "
        "--input-key prompt "
        "--label-key label "
        "--apply-chat-template "
        "--rollout-shuffle "
        "--rm-type deepscaler "
        "--rollout-batch-size 4 "
        "--n-samples-per-prompt 4 "
        "--rollout-temperature 0.8 "
        "--global-batch-size 16 "
        "--balance-data "
    )

    eval_args = ""
    if ENABLE_EVAL and not sparse_ppo:
        eval_args = (
            "--eval-interval 20 "
            "--eval-prompt-data aime24 /root/datasets/aime-2024/aime-2024.jsonl "
            "--n-samples-per-eval-prompt 1 "
            "--eval-max-response-len 16384 "
            "--eval-top-k 1 "
        )

    perf_args = (
        "--tensor-model-parallel-size 2 "
        "--sequence-parallel "
        "--pipeline-model-parallel-size 1 "
        "--recompute-granularity full "
        "--recompute-method uniform "
        "--recompute-num-layers 1 "
        "--use-dynamic-batch-size "
        "--max-tokens-per-gpu 16384 "
    )

    ppo_args = (
        "--advantage-estimator ppo "
        "--kl-loss-coef 0.00 "
        "--kl-loss-type k1 "
        "--kl-coef 0.00 "
        "--eps-clip 4e-4 "
        "--num-critic-only-steps 1 "
        "--normalize-advantages "
    )

    optimizer_args = (
        "--optimizer adam "
        "--lr 1e-6 "
        "--lr-decay-style constant "
        "--weight-decay 0.1 "
        "--adam-beta1 0.9 "
        "--adam-beta2 0.98 "
    )

    misc_args = (
        # default dropout in megatron is 0.1
        "--attention-dropout 0.0 "
        "--hidden-dropout 0.0 "
        # should be good for model performance
        "--accumulate-allreduce-grads-in-fp32 "
        "--attention-softmax-in-fp32 "
        # need to comment this when using model with MLA
        "--attention-backend flash "
        "--actor-num-nodes 1 "
        f"--num-gpus-per-node {num_gpus} "
        f"--actor-num-gpus-per-node {num_gpus // 2} "
        f"--rollout-num-gpus {num_gpus // 2} "
        "--rollout-num-gpus-per-engine 2 "
        "--ci-test "
    )

    train_args = (
        f"--hf-checkpoint {MODEL_DIR}/ "
        f"{mode_args} "
        f"{rollout_args} "
        f"{optimizer_args} "
        f"{ppo_args} "
        f"{U.get_default_wandb_args(__file__)} "
        f"{perf_args} "
        f"{eval_args} "
        f"{misc_args} "
    )

    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as config:
        config.write(
            """\
megatron:
  - name: default
    role: critic
    overrides:
      lr: 0.00001
  - name: default
    role: actor
    overrides:
      lr: 0.000001
"""
        )
        config.flush()
        U.execute_train(
            train_args=f"--megatron-config-path {config.name} {train_args}",
            num_gpus_per_node=num_gpus,
            megatron_model_type=MODEL_TYPE,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sparse-ppo", action="store_true", help="Run four-GPU PPO with sparse NCCL updates")
    args = parser.parse_args()
    prepare(sparse_ppo=args.sparse_ppo)
    for proxy_var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(proxy_var, None)
    execute(sparse_ppo=args.sparse_ppo)
