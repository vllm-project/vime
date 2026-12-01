"""Upload CPU checks, suite selection, or selected hardware jobs for a PR."""

import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

CONFIG = Path(__file__).resolve().parents[1]
# Buildkite runs this trusted checkout with Python -I.
sys.path[:0] = [str(CONFIG / "scripts"), str(CONFIG)]
import pr_build


def cpu_test_steps():
    steps = [
        s
        for s in yaml.safe_load((CONFIG / "pipeline.yml").read_text())["steps"]
        if s.get("key") in pr_build.CPU_STEP_KEYS
    ]
    if len(steps) != len(pr_build.CPU_STEP_KEYS) or {s["key"] for s in steps} != pr_build.CPU_STEP_KEYS:
        raise ValueError("Missing or duplicated CPU check")
    return steps


def set_metadata(key, value):
    subprocess.run(["buildkite-agent", "meta-data", "set", key, value], check=True)


def read_metadata(key):
    return subprocess.check_output(["buildkite-agent", "meta-data", "get", key], text=True).strip()


def suite_options(build):
    if build.pipeline == "vime-ci":
        gate = next(
            s for s in yaml.safe_load((CONFIG / "pipeline.yml").read_text())["steps"] if s.get("key") == "gpu-gate"
        )
        return gate["fields"][0]["options"]
    if build.pipeline == "vime-amd-ci":
        return [
            {"label": "ROCm short (4 GPUs per job)", "value": "short"},
            {"label": "ROCm vLLM config (8 GPUs per job)", "value": "vllm-config"},
        ]
    from npu_pipeline import suite_options as npu_suite_options

    return npu_suite_options(build)


def control_step(phase):
    step = yaml.safe_load((CONFIG / "pipeline-pr.yml").read_text())["steps"][0]
    revision = subprocess.check_output(["git", "-C", CONFIG, "rev-parse", "HEAD"], text=True).strip()
    step.update(
        key="pr-" + phase,
        label="Validate and upload " + phase,
        env={"VIME_PR_PHASE": phase, "VIME_PR_CONTROL_REV": revision},
    )
    return step


def initial_steps(build, pr, event):
    if build.manual:
        pr_build.validate_pull_request(build, pr)
        cpu_event = build.pipeline == pr_build.CPU_PIPELINE
    else:
        cpu_event = pr_build.validate_event(build, event)
    steps = []
    if cpu_event:
        set_metadata("vime-cpu-source", f"{build.number}:{build.base_branch}:{pr['head']['repo']['full_name']}")
        steps.append(
            {
                "group": "Required CPU checks",
                "key": "pr-cpu",
                "notify": [{"github_commit_status": {"context": "vime/cpu"}}],
                "steps": [pin_worker_checkout(s, build) for s in cpu_test_steps()],
            }
        )
    if build.manual or {"ready", build.platform_label} <= {label["name"] for label in pr["labels"]}:
        offer = control_step("offer")
        # Waiting for a different build must never occupy the CPU bootstrap queue.
        offer["agents"] = {"queue": "vime-pr-admit"}
        if cpu_event:
            offer["depends_on"] = sorted(pr_build.CPU_STEP_KEYS)
        if build.pipeline == pr_build.CPU_PIPELINE:
            offer.update(
                concurrency=1, concurrency_group=f"vime/cuda-offer/{build.number}/{build.base_branch}/{build.commit}"
            )
        steps.append(offer)
    return steps


def suite_selection_steps(build):
    gate = {
        "block": f"Choose {build.platform_label} suites · PR #{build.number} · {build.commit[:12]}",
        "prompt": f"Run only the selected suites on {build.commit}.",
        "key": "pr-suites",
        "blocked_state": "running",
        "fields": [
            {
                "select": "Test suites",
                "key": "pr-suite-selection",
                "required": True,
                "multiple": build.pipeline != "vime-npu-ci",
                "options": suite_options(build),
            }
        ],
    }
    release = control_step("release")
    release["depends_on"] = gate["key"]
    return [gate, release]


def selected_test_steps(build, selected):
    if build.pipeline == "vime-npu-ci" and len(selected) != 1:
        raise ValueError("Select one NPU suite")
    if not selected or not set(selected) <= {o["value"] for o in suite_options(build)}:
        raise ValueError("Invalid suite selection")
    if build.pipeline == "vime-ci":
        import gpu_suites

        steps = [
            gpu_suites.gpu_step(suite, *entry)
            for suite, entries in gpu_suites.SUITES.items()
            if suite in selected
            for entry in entries
        ]
    elif build.pipeline == "vime-amd-ci":
        pipeline = yaml.safe_load((CONFIG / "pipeline-rocm.yaml").read_text())
        steps = []
        for group in pipeline["steps"]:
            for step in group.get("steps", []):
                suite = "short" if step["key"].endswith("-short") else "vllm-config"
                if suite in selected:
                    step["env"] = {**pipeline["env"], **step["env"]}
                    steps.append(step)
    else:
        from npu_pipeline import image_build_step, prebuilt_smoke_steps

        if selected == ["image-build"]:
            image = pin_worker_checkout(image_build_step(build), build)
            followup = control_step("candidate-smoke")
            followup["depends_on"] = image["key"]
            return [image, followup]
        steps = prebuilt_smoke_steps(build)
        return [pin_worker_checkout(step, build, "/workspace/build/buildkite") for step in steps]
    if not steps:
        raise ValueError("Empty test suite")
    return [pin_worker_checkout(step, build) for step in steps]


def pin_worker_checkout(step, build, cwd=None):
    # Templates escaped dollars for pipeline upload. We upload with --no-interpolation
    # so worker commands expand on the executing worker, never on the trusted uploader.
    guard = f'test "$(git -c safe.directory="$PWD" rev-parse HEAD)" = "{build.commit}" || exit 1'
    prefix = f"cd {cwd} || exit 1\n" if cwd else ""
    step["command"] = (
        prefix + guard + f"\nexport BUILDKITE_PULL_REQUEST={build.number}\n" + step["command"].replace("$$", "$")
    )
    return step


def main():
    build = pr_build.PullRequestBuild.from_environment()
    if build.manual:
        pull_request = pr_build.read_pull_request(build)
        event = None
    else:
        event = json.loads(read_metadata("buildkite:webhook"))
        pr_build.validate_event(build, event)
        pull_request = event["pull_request"]

    phase = os.environ.get("VIME_PR_PHASE", "prepare")
    if phase == "prepare":
        steps = initial_steps(build, pull_request, event)
    else:
        scope = pr_build.wait_for_cpu_checks(build, wait=phase == "offer")
        if phase == "offer":
            if build.pipeline == pr_build.CPU_PIPELINE:
                if not build.manual and pr_build.cuda_picker_exists(build, scope):
                    return
                set_metadata("vime-pr-cuda-picker", scope)
            steps = suite_selection_steps(build)
        elif phase == "release":
            steps = selected_test_steps(build, read_metadata("pr-suite-selection").splitlines())
            if build.pipeline == pr_build.CPU_PIPELINE:
                steps = [
                    {
                        "group": "Selected CUDA tests",
                        "key": "pr-cuda-tests",
                        "steps": steps,
                        "notify": [{"github_commit_status": {"context": "vime/cuda"}}],
                    }
                ]
        elif phase == "candidate-smoke" and build.pipeline == "vime-npu-ci":
            from npu_pipeline import candidate_smoke_steps

            steps = [
                pin_worker_checkout(step, build, "/workspace/build/buildkite")
                for step in candidate_smoke_steps(build, read_metadata("pr-image-digest"))
            ]
        else:
            raise ValueError("Unexpected control phase")

    subprocess.run(
        ["buildkite-agent", "pipeline", "upload", "--no-interpolation"],
        input=json.dumps({"steps": steps}),
        text=True,
        check=True,
    )


if __name__ == "__main__":
    main()
