"""Trusted Buildkite PR controller. Run only from the upstream checkout."""

import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import yaml

CONFIG = Path(__file__).resolve().parent
REPO = "vllm-project/vime"
CPU_PIPELINE = "vime-ci"
CPU_KEYS = {
    "pre-commit",
    "docs-lab-generator",
    "docs-lab-browser",
    "plugin-contracts",
    "agent-adapter",
    "upstream-sync-cpu",
    "utils",
}
LABELS = {"vime-ci": "cuda-test", "vime-amd-ci": "amd-test", "vime-npu-ci": "npu-test"}
CPU_API = "https://api.buildkite.com/v2/organizations/vllm/pipelines/vime-ci/builds"


@dataclass(frozen=True)
class Build:
    pipeline: str
    pr: str
    sha: str
    base: str

    @property
    def label(self):
        return LABELS[self.pipeline]


def load_yaml(name):
    return yaml.safe_load((CONFIG / name).read_text())


def cpu_steps():
    steps = [s for s in load_yaml("pipeline.yml")["steps"] if s.get("key") in CPU_KEYS]
    if len(steps) != len(CPU_KEYS) or {s["key"] for s in steps} != CPU_KEYS:
        raise ValueError("Missing or duplicated CPU check")
    return steps


def check_pr(build, pr, *, require_labels=True):
    if (
        pr["state"] != "open"
        or str(pr["number"]) != build.pr
        or pr["head"]["sha"] != build.sha
        or pr["base"]["ref"] != build.base
        or pr["base"]["repo"]["full_name"] != REPO
        or not pr["head"]["repo"]
        or pr["head"]["repo"]["full_name"].casefold() == REPO
    ):
        raise ValueError("PR changed or closed")
    if require_labels and not {"ready", build.label} <= {label["name"] for label in pr["labels"]}:
        raise ValueError("Platform selection withdrawn or incomplete")


def check_event(build, event):
    cpu_event = build.pipeline == CPU_PIPELINE and event["action"] in {"opened", "reopened", "synchronize"}
    check_pr(build, event["pull_request"], require_labels=not cpu_event)
    if cpu_event or event["action"] == "synchronize":
        return cpu_event
    if event["action"] == "labeled" and event["label"]["name"] in {"ready", build.label}:
        return False
    raise ValueError("Unexpected PR event")


def get_json(url, token):
    headers = {"Authorization": "Bearer " + token} if token else {}
    with urlopen(Request(url, headers=headers), timeout=20) as response:
        return json.load(response)


def cpu_passed(cpu):
    # The build can be blocked on CUDA, or CUDA can already have failed.
    passed = set()
    for job in cpu["jobs"]:
        key = job.get("step_key")
        if key not in CPU_KEYS or job.get("retried"):
            continue
        if job["state"] == "passed" and str(job.get("exit_status")) == "0":
            passed.add(key)
        elif job["state"] not in {"waiting", "scheduled", "assigned", "accepted", "running", "pending"}:
            raise ValueError(f"Required CPU check {key} did not pass: {job['state']}")
    if passed == CPU_KEYS:
        return True
    if cpu["state"] in {"failed", "passed", "canceled", "skipped", "not_run"}:
        raise ValueError("Completed build lacks seven successful CPU jobs")
    return False


def matching_builds(build, marker, scope, *, jobs=False):
    query = urlencode(
        {
            "commit": build.sha,
            "branch": os.environ["BUILDKITE_BRANCH"],
            "meta_data[" + marker + "]": scope,
            "per_page": 100,
            "exclude_jobs": "false" if jobs else "true",
        }
    )
    rows = get_json(f"{CPU_API}?{query}", os.environ["VIME_CPU_READ_TOKEN"])
    return [
        row
        for row in rows
        if row["commit"] == build.sha
        and row["source"] == "webhook"
        and str((row.get("pull_request") or {}).get("id")) == build.pr
        and row.get("meta_data", {}).get(marker) == scope
    ]


def pr_scope(build, pr):
    return f"{build.pr}:{build.base}:{pr['head']['repo']['full_name']}"


def check_live_pr(build):
    url = f"https://api.github.com/repos/{REPO}/pulls/{build.pr}"
    pr = get_json(url, os.getenv("VIME_GITHUB_READ_TOKEN"))
    check_pr(build, pr)
    return pr


def check_admission(build, wait):
    deadline = time.monotonic() + (90 * 60 if wait else 0)
    while True:
        live = check_live_pr(build)
        scope = pr_scope(build, live)
        rows = matching_builds(build, "vime-cpu-source", scope)
        if rows:
            number = max(int(row["number"]) for row in rows)
            result = get_json(f"{CPU_API}/{number}", os.environ["VIME_CPU_READ_TOKEN"])
            if result.get("meta_data", {}).get("vime-cpu-source") != scope:
                raise ValueError("CPU build is from a different PR source or target")
            if cpu_passed(result):
                check_live_pr(build)
                print(f"Verified seven CPU jobs on {CPU_PIPELINE} #{number} for {build.sha}", flush=True)
                return scope
        if time.monotonic() >= deadline:
            raise ValueError(f"No successful CPU group for {build.sha}; retry after CPU completion")
        time.sleep(30)


def set_metadata(key, value):
    subprocess.run(["buildkite-agent", "meta-data", "set", key, value], check=True)


def metadata(key):
    return subprocess.check_output(["buildkite-agent", "meta-data", "get", key], text=True).strip()


def options(build):
    if build.pipeline == "vime-ci":
        gate = next(s for s in load_yaml("pipeline.yml")["steps"] if s.get("key") == "gpu-gate")
        return gate["fields"][0]["options"]
    if build.pipeline == "vime-amd-ci":
        return [
            {"label": "ROCm short (4 GPUs per job)", "value": "short"},
            {"label": "ROCm vLLM config (8 GPUs per job)", "value": "vllm-config"},
        ]
    from pr_npu import npu_options

    return npu_options(build)


def controller_step(phase):
    step = load_yaml("pr-bootstrap.yml")["steps"][0]
    revision = subprocess.check_output(["git", "-C", CONFIG, "rev-parse", "HEAD"], text=True).strip()
    step.update(
        key="pr-" + phase,
        label="Validate and upload " + phase,
        env={"VIME_PR_PHASE": phase, "VIME_PR_CONTROL_REV": revision},
    )
    return step


def prepare_steps(build, event):
    cpu_event = check_event(build, event)
    pr = event["pull_request"]
    steps = []
    if cpu_event:
        set_metadata("vime-cpu-source", pr_scope(build, pr))
        steps.append(
            {
                "group": "Required CPU checks",
                "key": "pr-cpu",
                "notify": [{"github_commit_status": {"context": "vime/cpu"}}],
                "steps": [guard_worker(s, build.sha) for s in cpu_steps()],
            }
        )
    if {"ready", build.label} <= {label["name"] for label in pr["labels"]}:
        offer = controller_step("offer")
        # Waiting for a different build must never occupy the CPU bootstrap queue.
        offer["agents"] = {"queue": "vime-pr-admit"}
        if cpu_event:
            offer["depends_on"] = sorted(CPU_KEYS)
        if build.pipeline == CPU_PIPELINE:
            offer.update(concurrency=1, concurrency_group=f"vime/cuda-offer/{build.pr}/{build.base}/{build.sha}")
        steps.append(offer)
    return steps


def cuda_menu_exists(build, scope):
    # Look only at builds that actually uploaded a picker. A control failure
    # before the upload must leave room for another label delivery to recover.
    for row in matching_builds(build, "vime-pr-cuda-picker", scope, jobs=True):
        if row["state"] not in {"failed", "canceled", "skipped", "not_run"} and any(
            j.get("step_key") == "pr-suites" for j in row["jobs"]
        ):
            print(f"CUDA picker already exists on {CPU_PIPELINE} #{row['number']}", flush=True)
            return True
    return False


def gate_steps(build):
    gate = {
        "block": f"Choose {build.label} suites · PR #{build.pr} · {build.sha[:12]}",
        "prompt": f"Run only the selected suites on {build.sha}.",
        "key": "pr-suites",
        "blocked_state": "running",
        "fields": [
            {
                "select": "Test suites",
                "key": "pr-suite-selection",
                "required": True,
                "multiple": build.pipeline != "vime-npu-ci",
                "options": options(build),
            }
        ],
    }
    release = controller_step("release")
    release["depends_on"] = gate["key"]
    return [gate, release]


def suite_steps(build, selected):
    if not selected or not set(selected) <= {o["value"] for o in options(build)}:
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
        pipeline = load_yaml("pipeline-rocm.yaml")
        steps = []
        for group in pipeline["steps"]:
            for step in group.get("steps", []):
                suite = "short" if step["key"].endswith("-short") else "vllm-config"
                if suite in selected:
                    step["env"] = {**pipeline["env"], **step["env"]}
                    steps.append(step)
    else:
        from pr_npu import npu_steps

        return npu_steps(build, selected)
    if not steps:
        raise ValueError("Empty test suite")
    return [guard_worker(step, build.sha) for step in steps]


def guard_worker(step, sha, cwd=None):
    # Templates escaped dollars for pipeline upload. We upload with --no-interpolation
    # so worker commands expand on the executing worker, never on the trusted uploader.
    guard = f'test "$(git -c safe.directory="$PWD" rev-parse HEAD)" = "{sha}" || exit 1'
    prefix = f"cd {cwd} || exit 1\n" if cwd else ""
    step["command"] = prefix + guard + "\n" + step["command"].replace("$$", "$")
    return step


def main():
    env = os.environ
    build = Build(
        env["BUILDKITE_PIPELINE_SLUG"],
        env["BUILDKITE_PULL_REQUEST"],
        env["BUILDKITE_COMMIT"],
        env["BUILDKITE_PULL_REQUEST_BASE_BRANCH"],
    )
    if (
        env["BUILDKITE_SOURCE"] != "webhook"
        or env["BUILDKITE_ORGANIZATION_SLUG"] != "vllm"
        or not re.fullmatch(r"[1-9][0-9]*", build.pr)
        or not re.fullmatch(r"[a-f0-9]{40}", build.sha)
    ):
        raise ValueError("Expected native webhook for a pinned vime PR")
    event = json.loads(metadata("buildkite:webhook"))
    phase = env.get("VIME_PR_PHASE", "prepare")
    if phase == "prepare":
        steps = prepare_steps(build, event)
    else:
        check_event(build, event)
        scope = check_admission(build, wait=phase == "offer")
        if phase == "offer":
            if build.pipeline == CPU_PIPELINE:
                if cuda_menu_exists(build, scope):
                    return
                set_metadata("vime-pr-cuda-picker", scope)
            steps = gate_steps(build)
        elif phase == "release":
            steps = suite_steps(build, metadata("pr-suite-selection").splitlines())
            if build.pipeline == CPU_PIPELINE:
                steps = [
                    {
                        "group": "Selected CUDA tests",
                        "key": "pr-cuda-tests",
                        "steps": steps,
                        "notify": [{"github_commit_status": {"context": "vime/cuda"}}],
                    }
                ]
        elif phase == "candidate-smoke" and build.pipeline == "vime-npu-ci":
            from pr_npu import candidate_smoke

            steps = candidate_smoke(build)
        else:
            raise ValueError("Unexpected control phase")
    subprocess.run(
        ["buildkite-agent", "pipeline", "upload", "--no-interpolation"],
        input=json.dumps({"steps": steps}),
        text=True,
        check=True,
    )


if __name__ == "__main__":
    sys.path.insert(0, str(CONFIG))  # -I excludes even this trusted script's directory.
    main()
