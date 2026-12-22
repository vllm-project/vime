"""Qwen3-4B external-draft (EAGLE3 / DSpark) E2E smoke on CUDA and Ascend.

One entry point serves the four CI jobs, selected by two positional arguments:
``platform`` (``cuda`` or ``npu``) and ``algorithm`` (``eagle3`` or ``dspark``).
The platform settings differ only in the output directory, the Ascend NZ vLLM
config, one Ascend environment variable and the draft feature window/token
budget (512/1024 on CUDA, 64/256 on Ascend); the algorithm settings differ only
in the draft checkpoint, the speculative budget, the acceptance floor, the vLLM
memory utilization and the draft-specific training arguments.

The post-run evidence checks prove that every rollout trained and published a
new draft and that acceptance stayed above the per-algorithm floor.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import vime.utils.external_utils.command_utils as U

# Configuration
TEST_ROOT = os.environ.get("HF_HOME") or "/root"
MODEL_DIR = f"{TEST_ROOT}/models/Qwen3-4B"
DATASET_DIR = f"{TEST_ROOT}/datasets/dapo-math-17k"

# Post-run evidence-check thresholds: the acceptance-collapse failure mode sits
# near ~1.0 while every other signal stays green, so the per-round acceptance
# floor is what actually detects it. Each algorithm's floor splits its healthy
# rounds from the collapsed ones.
NUM_ROLLOUT = 3

# Only the platform-specific settings live here.
PLATFORMS = {
    "cuda": {
        "output_suffix": "-cuda",
        "vllm_extra_args": "",
        "extra_env_vars": {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"},
        # The GPU smoke copied the NPU 64-token window, which hits PyTorch's
        # FlexAttention GQA short-query bug (BLOCK_M=256 vs SPARSE_Q_BLOCK_SIZE=128).
        # Keep the production default on GPU; the NPU leg stays at 64.
        "draft_hidden_window_tokens": 512,
        # Leave room for two complete 512-token samples per rollout.
        "draft_max_tokens_per_rollout_per_dp": 1024,
    },
    "npu": {
        "output_suffix": "",
        # Ascend keeps the NZ layout off, matching VLLM_ASCEND_ENABLE_NZ below.
        "vllm_extra_args": "--vllm-additional-config '{\"weight_nz_mode\":0}' ",
        "extra_env_vars": {
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "VLLM_ASCEND_ENABLE_NZ": "0",
        },
        "draft_hidden_window_tokens": 64,
        "draft_max_tokens_per_rollout_per_dp": 256,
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


# Evidence checks
_DRAFT_TRAIN_MARKER = "External Draft training: "
_SPEC_ACCEPT_KEY = "rollout/spec_accept_length"
_POST_LINE_RE = re.compile(r'"POST (/[\w]+) HTTP/[\d.]+" (\d{3})')
_ROLLOUT_PERF_RE = re.compile(r"perf \d+: (\{.*\})\s*$")

# Only the draft session uses start_draft_weight_update; the update/finish
# endpoints are shared with the target weight-update session.
_DRAFT_CHAIN = ("/start_draft_weight_update", "/update_weights", "/finish_weight_update")


@contextlib.contextmanager
def tee_output(log_path):
    """Mirror this process's fd 1 and 2 into ``log_path`` while it runs.

    Console output keeps streaming through ``tee``, so long smokes remain
    watchable. Descriptor-level capture is required because the submitted
    ray job inherits fd 1/2 directly.
    """
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    tee = subprocess.Popen(["tee", str(log_path)], stdin=subprocess.PIPE)
    saved_out = os.dup(1)
    saved_err = os.dup(2)
    pipe = tee.stdin.fileno()
    os.dup2(pipe, 1)
    os.dup2(pipe, 2)
    try:
        yield log_path
    finally:
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except (OSError, ValueError):
                pass
        os.dup2(saved_out, 1)
        os.dup2(saved_err, 2)
        os.close(saved_out)
        os.close(saved_err)
        tee.stdin.close()
        tee.wait()


def check_draft_update_evidence(
    log_path,
    *,
    num_rollouts,
    min_accept_length,
    last_round_ratio=0.7,
):
    """Assert every rollout trained and published a draft, then kept accepting.

    The checks are indirect on purpose: they prove a training round happened, its
    publication session completed with 200 responses, and the rollouts afterwards
    held an acceptable length. They do not prove which draft version a given
    rollout served - that needs the engine's served-version log.

    Four conditions, all against the captured job log:

    1. one draft training per rollout, ``draft_version`` incrementing
       1..num_rollouts (a silently skipped round fails here);
    2. one complete draft publish session per rollout: the draft-only
       start_draft_weight_update -> update_weights -> finish_weight_update
       chain, every link answering 200;
    3. every round's rollout spec_accept_length >= min_accept_length —
       the acceptance-collapse failure mode leaves job exit, publishing
       and train metrics green, so this floor is the actual detector;
    4. last round >= first round * last_round_ratio (slow-drift guard).
    """
    with open(log_path, errors="replace") as handle:
        lines = handle.read().splitlines()
    errors = []

    train_events = _draft_train_events(lines)
    versions = [event["draft_version"] for event in train_events]
    expected_versions = list(range(1, num_rollouts + 1))
    if versions != expected_versions:
        errors.append(
            "condition 1 (draft trained every round): expected draft_version"
            f" sequence {expected_versions}, got {versions}"
        )

    sessions = _draft_publish_sessions(_post_events(lines))
    broken = [
        session
        for session in sessions
        if [endpoint for endpoint, _ in session] != list(_DRAFT_CHAIN) or any(status != 200 for _, status in session)
    ]
    if len(sessions) != num_rollouts or broken:
        described = " ".join(
            "[" + " ".join(f"{endpoint}:{status}" for endpoint, status in session) + "]" for session in sessions
        )
        errors.append(
            f"condition 2 (draft publish session all-200): expected"
            f" {num_rollouts} sessions of {list(_DRAFT_CHAIN)}, got"
            f" {len(sessions)}: {described or 'none'}"
        )

    accept = _rollout_accept_lengths(lines)
    if len(accept) != num_rollouts:
        errors.append(
            "condition 3 (per-round acceptance floor): expected"
            f" {num_rollouts} rollout metrics lines, got {len(accept)}"
        )
    below = [round(value, 3) for value in accept if value < min_accept_length]
    if below:
        errors.append(
            f"condition 3 (per-round acceptance floor): rounds below"
            f" {min_accept_length}: {below}, all rounds:"
            f" {[round(value, 3) for value in accept]}"
        )
    if accept and accept[-1] < accept[0] * last_round_ratio:
        errors.append(
            f"condition 4 (no slow degradation): last round {accept[-1]:.3f}"
            f" < first round {accept[0]:.3f} x {last_round_ratio}"
        )

    summary = (
        f"draft_versions={versions} draft_sessions={len(sessions)}"
        f" spec_accept_length={[round(value, 3) for value in accept]}"
    )
    if errors:
        raise AssertionError(
            "post-run draft-update evidence check failed:\n  - "
            + "\n  - ".join(errors)
            + f"\n  evidence: {summary}\n  log: {log_path}"
        )
    print(f"[draft-update-check] OK: {summary}")


def _draft_train_events(lines):
    """Parsed payloads of the per-round "External Draft training" log lines."""
    events = []
    for line in lines:
        _, separator, payload = line.partition(_DRAFT_TRAIN_MARKER)
        if not separator:
            continue
        try:
            data = ast.literal_eval(payload.strip())
        except (ValueError, SyntaxError):
            continue
        if isinstance(data, dict) and "draft_version" in data:
            events.append(data)
    return events


def _post_events(lines):
    """(endpoint, status) pairs of the engine's POST access-log lines, in order."""
    events = []
    for line in lines:
        match = _POST_LINE_RE.search(line)
        if match:
            events.append((match.group(1), int(match.group(2))))
    return events


def _draft_publish_sessions(post_events):
    """Group draft publish chains: start_draft -> update -> finish, in order.

    A draft session is exactly three consecutive POSTs (see _DRAFT_CHAIN);
    a session cut short by a crash yields a short or mismatched group.
    """
    sessions = []
    index = 0
    while index < len(post_events):
        if post_events[index][0] == _DRAFT_CHAIN[0]:
            sessions.append(post_events[index : index + 3])
            index += 3
        else:
            index += 1
    return sessions


def _rollout_accept_lengths(lines):
    """Per-round rollout spec_accept_length values, in rollout order.

    Two loggers emit "perf N: {...}" lines (rollout_metrics from the
    RolloutManager, train_metric_utils from the train actor); only the
    rollout one carries the spec acceptance keys.
    """
    values = []
    for line in lines:
        if _SPEC_ACCEPT_KEY not in line:
            continue
        match = _ROLLOUT_PERF_RE.search(line)
        if match is None:
            continue
        try:
            data = ast.literal_eval(match.group(1))
        except (ValueError, SyntaxError):
            continue
        if isinstance(data, dict) and _SPEC_ACCEPT_KEY in data:
            values.append(float(data[_SPEC_ACCEPT_KEY]))
    return values


# E2E workflow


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

    # Install optional draft-training dependencies without changing
    # the core packages pinned by the GPU and NPU images.
    if importlib.util.find_spec("speculators") is None or importlib.util.find_spec("hs_connectors") is None:
        U.exec_command(
            f"{shlex.quote(sys.executable)} -m pip install --no-deps --break-system-packages "
            "speculators==0.9.0 hs-connectors==0.9.0"
        )

    U.exec_command(f"mkdir -p {models_dir} {datasets_dir}")
    U.exec_command(f"hf download Qwen/Qwen3-4B --local-dir {model_dir}")
    U.exec_command(f"hf download {algorithm_settings['hf_repo']} --local-dir {draft_model_dir}")
    U.exec_command(f"hf download --repo-type dataset zhuzilin/dapo-math-17k --local-dir {dataset_dir}")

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
        + f"--draft-hidden-window-tokens {platform_settings['draft_hidden_window_tokens']} "
        "--draft-max-samples-per-rollout-per-dp 2 "
        + f"--draft-max-tokens-per-rollout-per-dp {platform_settings['draft_max_tokens_per_rollout_per_dp']} "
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
    with tee_output(log_path):
        execute(platform, algorithm)
    check_draft_update_evidence(
        log_path,
        num_rollouts=NUM_ROLLOUT,
        min_accept_length=algorithm_settings["min_accept_length"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("platform", choices=sorted(PLATFORMS))
    parser.add_argument("algorithm", choices=sorted(ALGORITHMS))
    args = parser.parse_args()
    run(args.platform, args.algorithm)
