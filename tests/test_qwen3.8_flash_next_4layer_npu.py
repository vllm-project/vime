import os
import shlex
import sys
import tempfile
from pathlib import Path

import vime.utils.external_utils.command_utils as U


TEST_ROOT = os.environ.get("HF_HOME") or "/root"
MODEL_NAME = "Qwen3.8-Flash-Next-4layer"
MODEL_ORG = "CharyZeng"
MODEL_TYPE = "qwen3.8-flash-next-4layer"
MODEL_DIR = f"{TEST_ROOT}/models/{MODEL_NAME}"
DATASET_DIR = f"{TEST_ROOT}/datasets/dapo-math-17k"


def prepare(checkpoint_root, torch_dist_ref_load=True):
    models_dir = shlex.quote(f"{TEST_ROOT}/models")
    datasets_dir = shlex.quote(f"{TEST_ROOT}/datasets")
    model_dir = shlex.quote(MODEL_DIR)
    dataset_dir = shlex.quote(DATASET_DIR)

    U.exec_command(f"mkdir -p {models_dir} {datasets_dir}")
    U.exec_command(f"hf download {MODEL_ORG}/{MODEL_NAME} --local-dir {model_dir}")
    U.exec_command("hf download --repo-type dataset zhuzilin/dapo-math-17k " f"--local-dir {dataset_dir}")
    if not torch_dist_ref_load:
        return None

    checkpoint_path = Path(checkpoint_root)
    checkpoint_dir = shlex.quote(str(checkpoint_path))
    # PP must be <= 2: PLE layer 1 hashes input token ids and must stay on the
    # first pipeline stage (embedding lives there). The converter derives PP
    # from world_size; the trainer re-shards under TP 2 / PP 2 at load time.
    U.exec_command(
        "source scripts/models/qwen3.8-flash-next-4layer.sh && "
        "TRANSFORMERS_VERBOSITY=error "
        f"VIME_PLATFORM=npu PYTHONPATH={shlex.quote(str(U.repo_base_dir))}:/root/Megatron-LM:${{PYTHONPATH:-}} "
        f"{shlex.quote(sys.executable)} -m torch.distributed.run --nproc-per-node 2 "
        "tools/convert_hf_to_torch_dist.py "
        "${MODEL_ARGS[@]} "
        "--qwen-gdn-backend fla_npu "
        "--qwen-gdn-implementation fused_tp "
        f"--hf-checkpoint {model_dir} --save {checkpoint_dir}"
    )

    tracker = checkpoint_path / "latest_checkpointed_iteration.txt"
    assert tracker.read_text().strip() == "release"
    weight_files = [
        path
        for path in checkpoint_path.rglob("*")
        if path.is_file() and path.name != "latest_checkpointed_iteration.txt"
    ]
    assert weight_files, f"No checkpoint weights found under {checkpoint_path}"
    return str(checkpoint_path)


def execute(torch_dist_checkpoint=None):
    model_dir = shlex.quote(MODEL_DIR)
    prompt_data = shlex.quote(f"{DATASET_DIR}/dapo-math-17k.jsonl")

    checkpoint_args = f"--hf-checkpoint {model_dir} --load {model_dir} --ref-load {model_dir} --no-load-optim "
    if torch_dist_checkpoint is not None:
        checkpoint_args = (
            f"--hf-checkpoint {model_dir} --ref-load {shlex.quote(torch_dist_checkpoint)} --no-load-optim "
        )

    # Smoke-scaled rollout (num-rollout/batch/n-samples trimmed like
    # test_qwen3_30B_A3B_npu). Routing replay keeps the first-step train/rollout
    # logprob diff inside the --ci-test threshold on this 4-layer slice.
    rollout_args = (
        f"--prompt-data {prompt_data} "
        "--input-key prompt "
        "--label-key label "
        "--apply-chat-template "
        "--rollout-shuffle "
        "--rm-type deepscaler "
        "--num-rollout 2 "
        "--rollout-batch-size 4 "
        "--n-samples-per-prompt 4 "
        "--rollout-max-response-len 1024 "
        "--rollout-max-prompt-len 2048 "
        "--rollout-temperature 1 "
        "--global-batch-size 16 "
        "--balance-data "
        "--use-rollout-routing-replay "
    )

    # 4 layers under TP 2 / PP 2 (2 layers per pipeline stage), EP 4 for the
    # 512 experts, matching examples/small_for_large/run-qwen3.8-flash-next-12layer-npu.sh.
    parallel_args = (
        "--tensor-model-parallel-size 2 "
        "--sequence-parallel "
        "--pipeline-model-parallel-size 2 "
        "--context-parallel-size 1 "
        "--expert-model-parallel-size 4 "
        "--expert-tensor-parallel-size 1 "
        "--moe-token-dispatcher-type alltoall "
        "--recompute-granularity full "
        "--recompute-method uniform "
        "--recompute-num-layers 1 "
        "--max-tokens-per-gpu 9216 "
        "--micro-batch-size 1 "
        "--use-dynamic-batch-size "
        "--data-pad-size-multiplier 1024 "
    )

    grpo_args = (
        "--advantage-estimator grpo "
        "--kl-loss-coef 0.00 "
        "--kl-loss-type low_var_kl "
        "--entropy-coef 0.00 "
        "--eps-clip 0.2 "
        "--eps-clip-high 0.28 "
        "--disable-grpo-std-normalization "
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

    # Non-colocate rollout: 8 GPUs for serving, DP 2 / expert-parallel so the
    # 512 experts shard across replicas. weight_nz_mode=0 matches the verified
    # run in the example script.
    vllm_args = (
        "--vllm-additional-config '{\"weight_nz_mode\":0}' "
        "--rollout-num-gpus-per-engine 8 "
        "--vllm-gpu-memory-utilization 0.5 "
        "--vllm-cudagraph-capture-sizes 1 2 4 8 $(seq 16 8 256) "
        "--vllm-enable-expert-parallel "
        "--vllm-data-parallel-size 2 "
        "--vllm-max-model-len 16384 "
    )

    model_args = (
        "--attention-dropout 0.0 "
        "--hidden-dropout 0.0 "
        "--accumulate-allreduce-grads-in-fp32 "
        "--attention-softmax-in-fp32 "
        "--attention-backend flash "
        "--no-gradient-accumulation-fusion "
        "--model-name qwen4_exp "
        "--qwen-gdn-backend fla_npu "
        "--qwen-gdn-implementation fused_tp "
    )

    runtime_args = (
        "--train-backend megatron "
        "--actor-num-nodes 1 "
        "--actor-num-gpus-per-node 8 "
        "--rollout-num-gpus 8 "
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
    U.execute_train(
        train_args=train_args,
        num_gpus_per_node=16,
        megatron_model_type=MODEL_TYPE,
        extra_env_vars={
            "DISABLE_L2_CACHE": "1",
            "VLLM_USE_AOT_COMPILE": "0",
            "VLLM_ASCEND_ENABLE_NZ": "0",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
            "HCCL_BUFFSIZE": "512",
            "HCCL_BUFFSIZE_EP": "512",
            "HCCL_CONNECT_TIMEOUT": "7200",
        },
    )


def main():
    checkpoint_tmp_root = Path(TEST_ROOT) / "tmp"
    checkpoint_tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"{MODEL_NAME}_torch_dist_", dir=checkpoint_tmp_root) as checkpoint_root:
        checkpoint = prepare(
            checkpoint_root,
            torch_dist_ref_load=os.environ.get("VIME_TEST_TORCH_DIST_REF_LOAD", "1") == "1",
        )
        for proxy_var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
            os.environ.pop(proxy_var, None)
        execute(checkpoint)


if __name__ == "__main__":
    main()
