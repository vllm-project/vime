#!/usr/bin/env python3
"""Emit Buildkite steps for the GPU suites selected at the gpu-gate block step.

Piped into `buildkite-agent pipeline upload` by the gpu-suites-upload step in
pipeline.yml. The suites and their env-var combinations are defined here.

GPU jobs run on the shared `mithril-h100-pool` queue the same way vllm-omni
uses it: one Kubernetes pod per job via the agent-stack-k8s `kubernetes`
plugin, GPUs allocated with `nvidia.com/gpu` limits on isolated H100 nodes,
memory-backed /dev/shm, and a per-job emptyDir mounted as HF_HOME. Tests
download their models at startup; the shared host cache is not mounted.

The selection is read from the block step's multi-select field (newline-
separated values in the `gpu-suites` build meta-data key). For local testing,
set GPU_SUITES=short,ckpt instead of having a buildkite-agent on PATH.

stdlib only — runs with the agent host's python3.
"""

import json
import os
import shlex
import subprocess

EXTERNAL_DRAFT_TESTS = {"test_qwen3_4B_eagle3.py", "test_qwen3_4B_dspark.py"}

GPU_QUEUE = "mithril-h100-pool"
CI_IMAGE = os.environ.get("VIME_CI_IMAGE", "vllm/vime:latest")
HF_HOME = "/root/.cache/huggingface"

# (test_file, num_gpus, extra_args, env overrides)
SUITES = {
    "short": [
        ("test_qwen3.5_0.8B_gsm8k_short.py", 4, "", {}),
        ("test_qwen2.5_0.5B_fully_async_short.py", 4, "", {}),
    ],
    "vllm-config": [
        ("test_qwen2.5_0.5B_vllm_config.py", 8, "", {}),
        ("test_qwen2.5_0.5B_vllm_config_distributed.py", 8, "", {}),
        ("test_vllm_config_mixed_offload.py", 8, "", {}),
        ("test_vllm_config_mixed_offload_ft.py", 8, "", {}),
    ],
    "megatron": [
        ("test_full_disk_weight_update.py", 4, "", {}),
        ("test_quick_start_glm4_9B.py", 8, "", {"ENABLE_EVAL": "0"}),
        ("test_glm4.7_30B_A3B_pd_mooncake.py", 8, "", {}),
        ("test_mooncake_memory_reregister.py", 2, "", {}),
        ("test_nemotron35_super_vl_proxy_e2e.py", 8, "", {}),
        (
            "test_qwen3_30B_A3B.py",
            8,
            "",
            {"USE_DEEPEP": "1", "USE_FP8_ROLLOUT": "1", "ENABLE_EVAL": "0"},
        ),
        ("test_qwen3.6_35B_A3B_pd_mooncake.py", 8, "", {"USE_DEEPEP": "1"}),
        ("test_qwen3_30B_A3B_r3.py", 8, "", {"USE_DEEPEP": "1", "USE_FP8_ROLLOUT": "1", "ENABLE_EVAL": "0"}),
        ("test_qwen3_30B_A3B_r3.py", 8, "", {"ENABLE_EVAL": "0"}),
        ("test_qwen3_4B_ppo.py", 8, "", {"ENABLE_EVAL": "0"}),
        ("test_qwen3_4B_ppo_disaggregate.py", 8, "", {"ENABLE_EVAL": "0"}),
        ("test_qwen3_4B_ppo_train_critic_only.py", 8, "", {"ENABLE_EVAL": "0"}),
        ("test_ppo_logprob_entropy_gpu.py", 2, "", {}),
        ("test_vllm_top_p_copy.py", 1, "", {}),
        ("test_glm5_next_gpu.py", 1, "", {}),
        ("test_glm5_next_cp.py", 4, "", {}),
        ("test_release_train.py", 4, "", {}),
        ("test_qwen3_4B_streaming_partial_rollout.py", 8, "", {}),
        ("test_moonlight_16B_A3B.py", 8, "", {"ENABLE_EVAL": "0"}),
        ("test_moonlight_16B_A3B_r3.py", 8, "", {"ENABLE_EVAL": "0"}),
        ("test_mimo_7B_mtp_only_grad.py", 8, "", {}),
        # Online external draft training.
        ("test_qwen3_4B_eagle3.py", 8, "", {}),
        ("test_qwen3_4B_dspark.py", 8, "", {}),
        ("test_qwen2.5_0.5B_debug_rollout_then_train.py", 8, "", {}),
        ("test_straw_checkpoint_rewind.py", 4, "", {}),
        ("test_qwen2.5_0.5B_opd_vllm.py", 8, "", {}),
        ("test_qwen2.5_0.5B_fanout_short.py", 4, "", {}),
        ("test_qwen2.5_0.5B_pipeline_rl.py", 4, "--transport nccl", {}),
        ("test_qwen2.5_0.5B_pipeline_rl.py", 4, "--transport disk", {}),
        ("test_qwen2.5_0.5B_rollout_health.py", 4, "--crash-mode server", {}),
        ("test_qwen2.5_0.5B_rollout_health.py", 4, "--crash-mode actor", {}),
        (
            "test_qwen2.5_0.5B_training_recovery.py",
            4,
            "--mode straw --failure-rollout 1 --save-interval 3 --no-fault-tolerance",
            {},
        ),
        (
            "test_qwen2.5_0.5B_training_recovery.py",
            4,
            "--mode straw --failure-rollout 1 --save-interval 3 --kill-manager --no-fault-tolerance",
            {},
        ),
        (
            "test_qwen2.5_0.5B_training_recovery.py",
            4,
            "--mode straw --failure-rollout 1 --role-config --kill-manager --manager-crash-phase training",
            {},
        ),
        (
            "test_qwen2.5_0.5B_training_recovery.py",
            4,
            "--mode debug --failure-rollout 1 --save-interval 3 --kill-manager --no-fault-tolerance",
            {},
        ),
        (
            "test_qwen2.5_0.5B_training_recovery.py",
            4,
            "--mode straw --failure-rollout 1 --save-interval 1 --weight-sync disk-delta --kill-manager",
            {},
        ),
        (
            "test_qwen2.5_0.5B_training_recovery.py",
            4,
            "--mode straw --failure-rollout 1 --pd --wedge-engine --kill-manager",
            {},
        ),
        ("test_qwen3_30B_A3B_training_recovery.py", 8, "", {}),
        ("test_qwen2.5_0.5B_pipeline_rl.py", 4, "--transport nccl --flush-cache-interval 2", {}),
        ("test_qwen2.5_0.5B_score_centering.py", 2, "", {}),
        ("test_qwen2.5_0.5B_debug_train_dump_e2e.py", 8, "", {}),
        ("test_qwen3_4B_external_pd.py", 6, "", {"VIME_TEST_UPDATE_MODE": "delta"}),
    ],
    "vime-customized": [
        ("test_qwen2_5_0_5B_non_colocate_pp.py", 4, "", {}),
        ("test_geo3k_vlm_multi_turn_e2e.py", 1, "", {}),
        ("test_qwen2.5_vl_3B_ep_disaggregation.py", 3, "", {}),
        ("test_moonlight_16B_A3B_non_colocate_nccl.py", 8, "", {}),
        ("test_qwen3_5_0_8B_top_p_cp2.py", 4, "", {}),
    ],
    "precision": [
        ("test_qwen3_0.6B_parallel_check.py", 8, "", {}),
    ],
    "ckpt": [
        ("test_qwen3_4B_ckpt.py", 8, "--save-optimizer gpu --load-optimizer gpu", {}),
        ("test_qwen3_4B_ckpt.py", 8, "--save-optimizer gpu --load-optimizer cpu", {}),
        ("test_qwen3_4B_ckpt.py", 8, "--save-optimizer cpu --load-optimizer cpu", {}),
        ("test_qwen3_4B_ckpt.py", 8, "--save-optimizer cpu --load-optimizer gpu", {}),
        ("test_qwen3_4B_ckpt.py", 8, "--async-save", {}),
    ],
    # Opt-in: requires a privileged or user-namespace-enabled cluster queue
    # (rejected by h100-isolated Pod Security Admission).
    "agent-e2e": [
        ("test_agent_sunabako_codex_e2e.py", 8, "", {}),
    ],
}


def selected_suites() -> list:
    raw = os.environ.get("GPU_SUITES")
    if raw is None:
        raw = subprocess.run(
            ["buildkite-agent", "meta-data", "get", "gpu-suites"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    # multi-select meta-data is newline-separated; accept commas too
    values = [v.strip() for v in raw.replace(",", "\n").splitlines()]
    unknown = [v for v in values if v and v not in SUITES]
    if unknown:
        raise SystemExit(f"unknown suite(s) {unknown}; expected {sorted(SUITES)}")
    return [s for s in SUITES if s in values]


def gpu_step(suite: str, test_file: str, num_gpus: int, extra_args: str, env: dict) -> dict:
    agent_e2e = test_file == "test_agent_sunabako_codex_e2e.py"
    vime_flags = {k: v for k, v in env.items() if k in ("USE_DEEPEP", "USE_FP8_ROLLOUT", "ENABLE_EVAL")}
    pod_env = [
        {"name": "HF_HOME", "value": HF_HOME},
        {"name": "VIME_TEST_ENABLE_INFINITE_RUN", "value": "false"},
        {"name": "VIME_TEST_USE_DEEPEP", "value": vime_flags.get("USE_DEEPEP", "0")},
        {"name": "VIME_TEST_USE_FP8_ROLLOUT", "value": vime_flags.get("USE_FP8_ROLLOUT", "0")},
        {"name": "VIME_TEST_ENABLE_EVAL", "value": vime_flags.get("ENABLE_EVAL", "1")},
        {"name": "NCCL_NVLS_ENABLE", "value": env.get("NCCL_NVLS_ENABLE", "0")},
        {
            "name": "HF_TOKEN",
            "valueFrom": {
                "secretKeyRef": {
                    "name": "hf-readonly-token",
                    "key": "token",
                    "optional": True,
                }
            },
        },
    ]
    # anything else in env is passed to the pod verbatim (e.g. allocator knobs)
    pod_env += [{"name": k, "value": v} for k, v in env.items() if k not in vime_flags and k != "NCCL_NVLS_ENABLE"]
    # Set a stable commit identifier for downstream tooling.
    command = "\n".join(
        [
            'PR="${BUILDKITE_PULL_REQUEST:-false}"',
            '[ "$PR" = "false" ] && PR="non-pr"',
            'export GITHUB_COMMIT_NAME="${BUILDKITE_COMMIT}_${PR}"',
            'ulimit -n "$(ulimit -Hn)"',
            'echo "RLIMIT_NOFILE=$(ulimit -Sn)/$(ulimit -Hn)"',
            "pip install -e . --no-deps --break-system-packages",
            # External draft training imports speculators/hs-connectors; only
            # the draft E2E jobs need them, pinned to requirements.txt.
            *(
                [
                    """python3 -c "import importlib.metadata as m, importlib.util as u, sys; sys.exit(0 if u.find_spec('speculators') and u.find_spec('hs_connectors') and m.version('speculators') == '0.9.0' and m.version('hs-connectors') == '0.9.0' else 1)" 2>/dev/null"""
                    " || pip install --no-deps --break-system-packages 'speculators==0.9.0' 'hs-connectors==0.9.0'"
                    " || pip install --no-deps 'speculators==0.9.0' 'hs-connectors==0.9.0'"
                ]
                if test_file in EXTERNAL_DRAFT_TESTS
                else []
            ),
            *(
                ["export VIME_AGENT_TEST_CACHE=$HF_HOME/agent-e2e/cache", "source tests/ci/setup_agent_e2e.sh"]
                if agent_e2e
                else []
            ),
            f"python tests/ci/gpu_lock_exec.py --count {num_gpus} -- "
            f"python tests/{test_file}{' ' + extra_args if extra_args else ''}",
        ]
    )
    label = f":fire: {suite}: {test_file}{' ' + extra_args if extra_args else ''}"
    flag_note = ",".join(f"{k.lower()}={v}" for k, v in vime_flags.items())
    if flag_note:
        label += f" ({flag_note})"
    step = {
        "label": label,
        "command": command,
        "agents": {"queue": GPU_QUEUE},
        "timeout_in_minutes": 360,
        "retry": {
            "automatic": [
                {"exit_status": -1, "limit": 2},
                {"exit_status": 1, "limit": 2},
            ]
        },
        "plugins": [
            {
                "kubernetes": {
                    "podSpec": {
                        "runtimeClassName": "nvidia",
                        "hostNetwork": False,
                        "dnsPolicy": "ClusterFirst",
                        "automountServiceAccountToken": False,
                        "serviceAccountName": "h100-job",
                        "securityContext": {"seccompProfile": {"type": "RuntimeDefault"}},
                        "containers": [
                            {
                                "image": CI_IMAGE,
                                "securityContext": {
                                    "allowPrivilegeEscalation": False,
                                    "capabilities": {"drop": ["ALL"], "add": ["IPC_LOCK", "SYS_RESOURCE"]},
                                },
                                "resources": {"limits": {"nvidia.com/gpu": num_gpus}},
                                "volumeMounts": [
                                    {"name": "devshm", "mountPath": "/dev/shm"},
                                    {"name": "hf-cache", "mountPath": HF_HOME},
                                ],
                                "env": pod_env,
                            }
                        ],
                        "nodeSelector": {"vllm.ai/ci-pool": "h100-isolated"},
                        "volumes": [
                            {"name": "devshm", "emptyDir": {"medium": "Memory"}},
                            {"name": "hf-cache", "emptyDir": {"medium": "Memory"}},
                        ],
                    }
                }
            }
        ],
    }
    if test_file == "test_mooncake_memory_reregister.py":
        step["command"] = (
            "ls -l /dev/infiniband /sys/class/infiniband || true\n"
            "grep -E '^(Cap|Seccomp|NoNewPrivs)' /proc/self/status\n" + step["command"]
        )
    if test_file == "test_nemotron35_super_vl_proxy_e2e.py":
        step["timeout_in_minutes"] = 45
    if agent_e2e:
        step["command"] = "bash -c " + shlex.quote(command)
        step["timeout_in_minutes"] = 35
        step["artifact_paths"] = [
            f".agent-e2e/run/{directory}*.{suffix}"
            for directory in ("", "agents/**/", "sandboxes/**/")
            for suffix in ("json", "jsonl", "log", "pt")
        ] + [
            ".agent-e2e/run/node/*/supervisor.log",
            ".agent-e2e/run/node/.trash/*/supervisor.log",
        ]
        step["plugins"][0]["kubernetes"]["podSpec"]["containers"][0]["securityContext"] = {"privileged": True}
    return step


def main() -> None:
    test_files = set(os.environ.get("VIME_CI_TESTS", "").split())
    steps = [
        gpu_step(suite, *entry)
        for suite in selected_suites()
        for entry in SUITES[suite]
        if not test_files or entry[0] in test_files
    ]
    if not steps:
        raise SystemExit("no GPU suites selected")
    print(json.dumps({"steps": steps}, indent=2))


if __name__ == "__main__":
    main()
