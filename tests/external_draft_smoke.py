"""Shared body of the Qwen3-4B external-draft E2E smokes (DSpark and EAGLE3).

The CUDA and Ascend entries differ only in the output directory, the Ascend NZ
vLLM config and one Ascend environment variable. The DSpark and EAGLE3 entries
differ only in the draft checkpoint, the speculative budget, the acceptance
floor, the vLLM memory utilization and the draft-specific training arguments.
Everything that decides what is trained and asserted lives here so the variants
cannot drift apart.
"""

import json
import os
import shlex
import shutil

import draft_update_checks

import vime.utils.external_utils.command_utils as U

TEST_ROOT = os.environ.get("HF_HOME") or "/root"
MODEL_DIR = f"{TEST_ROOT}/models/Qwen3-4B"
DATASET_DIR = f"{TEST_ROOT}/datasets/dapo-math-17k"

# Post-run evidence-check thresholds (tests/draft_update_checks.py): the
# acceptance-collapse failure mode sits near ~1.0 while every other signal stays
# green, so the per-round acceptance floor is what actually detects it. Each
# algorithm's floor splits its healthy rounds from the collapsed ones.
NUM_ROLLOUT = 3

# Only the platform-specific settings live here.
PLATFORMS = {
    "cuda": {
        "output_suffix": "-cuda",
        "vllm_extra_args": "",
        "extra_env_vars": {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"},
    },
    "npu": {
        "output_suffix": "",
        # Ascend keeps the NZ layout off, matching VLLM_ASCEND_ENABLE_NZ below.
        "vllm_extra_args": "--vllm-additional-config '{\"weight_nz_mode\":0}' ",
        "extra_env_vars": {
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "VLLM_ASCEND_ENABLE_NZ": "0",
        },
    },
}

# Only the algorithm-specific settings live here.
ALGORITHMS = {
    "dspark": {
        "draft_model_dir": f"{TEST_ROOT}/models/dspark_qwen3_4b_block7",
        "hf_repo": "deepseek-ai/dspark_qwen3_4b_block7",
        "speculative_config": {"method": "dspark", "num_speculative_tokens": 7},
        # Healthy rounds measured 2.44-3.64.
        "min_accept_length": 2.0,
        # The block-7 DSpark draft with 512 anchors needs a larger CUDA-graph
        # workspace than the EAGLE-3 run; 0.6 and 0.5 both OOM during PIECEWISE
        # capture, 0.4 leaves the capture pool enough headroom.
        "vllm_gpu_memory_utilization": "0.4",
        # Layer ids are omitted on purpose: the checkpoint's target_layer_ids
        # [1, 9, 17, 25, 33] declaration drives both the vLLM serving hooks and
        # (translated to the captured hidden states) the training-side
        # collector, keeping the two sides on the same layers by construction.
        "draft_args": '--draft-dspark-loss-fn \'{"ce":0.1,"tv":0.9}\' ',
        "config_patch": None,
    },
    "eagle3": {
        "draft_model_dir": f"{TEST_ROOT}/models/Qwen3-4B-eagle3-angelslim",
        "hf_repo": "AngelSlim/Qwen3-4B_eagle3",
        "speculative_config": {"method": "eagle3", "num_speculative_tokens": 3},
        # Healthy rounds measured 1.46-1.99 (single-rollout E2E acceptance
        # ~1.7), the acceptance-collapse failure mode sits at ~1.0. 1.3 splits
        # the two.
        "min_accept_length": 1.3,
        "vllm_gpu_memory_utilization": "0.6",
        "draft_args": "--draft-feature-layer-ids 1,17,32 ",
        # AngelSlim ships no eagle_aux_hidden_state_layer_ids; vLLM would fall
        # back to [2, num_layers // 2, num_layers - 3] and feed the fc layer
        # hidden states it was never trained on (silent acceptance drop). The
        # draft was trained with AngelSlim's default formula
        # [1, total // 2 - 1, total - 4] = [1, 17, 32] on the 36-layer Qwen3-4B.
        "config_patch": {"eagle_aux_hidden_state_layer_ids": [1, 17, 32]},
    },
}


def _settings(platform, algorithm):
    if platform not in PLATFORMS:
        raise ValueError(f"unknown platform {platform!r}; expected one of {sorted(PLATFORMS)}")
    if algorithm not in ALGORITHMS:
        raise ValueError(f"unknown draft algorithm {algorithm!r}; expected one of {sorted(ALGORITHMS)}")
    return PLATFORMS[platform], ALGORITHMS[algorithm]


def draft_checkpoint_dir(platform, algorithm):
    return f"{TEST_ROOT}/{algorithm}{PLATFORMS[platform]['output_suffix']}-draft-smoke-output/draft"


def job_log_path(platform, algorithm):
    return f"{TEST_ROOT}/{algorithm}{PLATFORMS[platform]['output_suffix']}-draft-smoke-output/job.log"


def prepare(platform, algorithm):
    _, algorithm_settings = _settings(platform, algorithm)
    models_dir = shlex.quote(f"{TEST_ROOT}/models")
    datasets_dir = shlex.quote(f"{TEST_ROOT}/datasets")
    model_dir = shlex.quote(MODEL_DIR)
    draft_model_dir = shlex.quote(algorithm_settings["draft_model_dir"])
    dataset_dir = shlex.quote(DATASET_DIR)

    U.exec_command(f"mkdir -p {models_dir} {datasets_dir}")
    U.exec_command(f"hf download Qwen/Qwen3-4B --local-dir {model_dir}")
    U.exec_command(f"hf download {algorithm_settings['hf_repo']} --local-dir {draft_model_dir}")
    U.exec_command("hf download --repo-type dataset zhuzilin/dapo-math-17k " f"--local-dir {dataset_dir}")

    config_patch = algorithm_settings["config_patch"]
    if config_patch:
        config_path = f"{algorithm_settings['draft_model_dir']}/config.json"
        with open(config_path) as f:
            config = json.load(f)
        config.update(config_patch)
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)
            f.write("\n")

    # A leftover draft checkpoint remembers its next rollout while a fresh
    # actor always restarts at 0 -- the draft/actor alignment guard in
    # create_draft_model rejects the run before training starts.
    shutil.rmtree(draft_checkpoint_dir(platform, algorithm), ignore_errors=True)


def build_train_args(platform, algorithm):
    platform_settings, algorithm_settings = _settings(platform, algorithm)
    model_dir = shlex.quote(MODEL_DIR)
    draft_model_dir = shlex.quote(algorithm_settings["draft_model_dir"])
    draft_checkpoint = shlex.quote(draft_checkpoint_dir(platform, algorithm))
    prompt_data = shlex.quote(f"{DATASET_DIR}/dapo-math-17k.jsonl")

    # No spaces inside: launch_commands forwards train_args as one shell
    # string, and the speculative config must stay a single shell word.
    speculative_config = json.dumps(
        {
            "method": algorithm_settings["speculative_config"]["method"],
            "model": algorithm_settings["draft_model_dir"],
            "num_speculative_tokens": algorithm_settings["speculative_config"]["num_speculative_tokens"],
        },
        separators=(",", ":"),
    )

    checkpoint_args = f"--hf-checkpoint {model_dir} --ref-load {model_dir} --load {model_dir} --no-load-optim "

    rollout_args = (
        f"--prompt-data {prompt_data} "
        "--input-key prompt "
        "--label-key label "
        "--apply-chat-template "
        "--rollout-shuffle "
        "--rm-type math "
        f"--num-rollout {NUM_ROLLOUT} "
        "--rollout-batch-size 4 "
        "--n-samples-per-prompt 4 "
        "--rollout-max-response-len 2048 "
        "--rollout-temperature 1 "
        "--global-batch-size 16 "
        "--balance-data "
    )

    parallel_args = (
        "--tensor-model-parallel-size 4 "
        "--pipeline-model-parallel-size 1 "
        "--context-parallel-size 1 "
        "--expert-model-parallel-size 1 "
        "--expert-tensor-parallel-size 1 "
        "--recompute-granularity full "
        "--recompute-method uniform "
        "--recompute-num-layers 1 "
        "--use-dynamic-batch-size "
        "--max-tokens-per-gpu 8192 "
    )

    grpo_args = (
        "--advantage-estimator grpo "
        "--kl-loss-coef 0.0 "
        "--kl-loss-type low_var_kl "
        "--kl-coef 0.00 "
        "--entropy-coef 0.0 "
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
        platform_settings["vllm_extra_args"]
        + "--rollout-num-gpus-per-engine 4 "
        + f"--vllm-gpu-memory-utilization {algorithm_settings['vllm_gpu_memory_utilization']} "
        + "--vllm-max-model-len 4096 "
        + f"--vllm-speculative-config '{speculative_config}' "
    )

    draft_args = (
        "--enable-external-draft-training "
        f"--draft-algorithm {algorithm} "
        f"--draft-model-path {draft_model_dir} "
        + algorithm_settings["draft_args"]
        + "--draft-hidden-window-tokens 64 "
        "--draft-max-samples-per-rollout-per-dp 2 "
        "--draft-max-tokens-per-rollout-per-dp 256 "
        "--draft-collect-interval 1 "
        "--draft-train-interval 1 "
        "--draft-publish-interval 1 "
        "--draft-train-steps-per-trigger 1 "
        "--draft-batch-size-per-gpu 1 "
        f"--draft-checkpoint-path {draft_checkpoint} "
        "--draft-save-interval 1 "
        "--update-weight-mode full "
        "--update-weight-transport nccl "
    )

    model_args = (
        "--attention-dropout 0.0 "
        "--hidden-dropout 0.0 "
        "--accumulate-allreduce-grads-in-fp32 "
        "--attention-softmax-in-fp32 "
        "--attention-backend flash "
        "--micro-batch-size 1 "
        "--use-flash-attn "
    )

    runtime_args = (
        "--train-backend megatron "
        "--actor-num-nodes 1 "
        "--actor-num-gpus-per-node 4 "
        "--rollout-num-gpus 4 "
        "--ci-test "
        # Draft verification records engine logprobs on a different kernel path
        # than the Megatron re-forward, so the bit-exact first-step ppo_kl==0
        # checker does not apply with a draft in the loop; the abs-diff checker
        # (threshold 0.1) stays on.
        "--ci-disable-kl-checker "
    )

    return (
        checkpoint_args
        + rollout_args
        + parallel_args
        + grpo_args
        + optimizer_args
        + vllm_args
        + draft_args
        + model_args
        + runtime_args
    )


def execute(platform, algorithm):
    platform_settings, _ = _settings(platform, algorithm)
    U.execute_train(
        train_args=build_train_args(platform, algorithm),
        num_gpus_per_node=8,
        megatron_model_type="qwen3-4B",
        # The drafter form relies on spawn so engine workers do not inherit
        # a device table built from the wide job env.
        extra_env_vars=dict(platform_settings["extra_env_vars"]),
    )


def run(platform, algorithm):
    _, algorithm_settings = _settings(platform, algorithm)
    log_path = job_log_path(platform, algorithm)
    prepare(platform, algorithm)
    for proxy_var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(proxy_var, None)
    # exec_command lets the ray job write straight to this process's fd 1,
    # so the job log is captured at the descriptor level (tee_output).
    with draft_update_checks.tee_output(log_path):
        execute(platform, algorithm)
    draft_update_checks.check_draft_update_evidence(
        log_path,
        num_rollouts=NUM_ROLLOUT,
        min_accept_length=algorithm_settings["min_accept_length"],
    )
