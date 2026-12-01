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
CPU = "vime-pr-cpu"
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
CPU_API = "https://api.buildkite.com/v2/organizations/vllm/pipelines/vime-pr-cpu/builds"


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


def check_pr(build, pr):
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
    if build.pipeline != CPU and not {"ready", build.label} <= {label["name"] for label in pr["labels"]}:
        raise ValueError("Platform selection withdrawn or incomplete")


def check_event(build, event):
    check_pr(build, event["pull_request"])
    if build.pipeline == CPU and event["action"] in {"opened", "reopened", "synchronize"}:
        return
    if build.pipeline != CPU:
        if event["action"] == "synchronize":
            return
        if event["action"] == "labeled" and event["label"]["name"] in {"ready", build.label}:
            return
    raise ValueError("Unexpected PR event")


def get_json(url, token):
    headers = {"Authorization": "Bearer " + token} if token else {}
    with urlopen(Request(url, headers=headers), timeout=20) as response:
        return json.load(response)


def require_cpu_pass(cpu):
    jobs = {j["step_key"]: j for j in cpu["jobs"] if j.get("step_key") in CPU_KEYS and not j.get("retried")}
    if (
        cpu["state"] != "passed"
        or cpu.get("blocked") is not False
        or jobs.keys() != CPU_KEYS
        or any(j["state"] != "passed" or str(j.get("exit_status")) != "0" for j in jobs.values())
    ):
        raise ValueError("The seven required CPU jobs have not passed")


def check_live_pr(build):
    url = f"https://api.github.com/repos/{REPO}/pulls/{build.pr}"
    pr = get_json(url, os.getenv("VIME_GITHUB_READ_TOKEN"))
    check_pr(build, pr)
    return pr


def check_admission(build, wait):
    token = os.environ["VIME_CPU_READ_TOKEN"]
    deadline = time.monotonic() + (90 * 60 if wait else 0)
    query = urlencode(
        {"commit": build.sha, "branch": os.environ["BUILDKITE_BRANCH"], "per_page": 100, "exclude_jobs": "true"}
    )
    while True:
        live = check_live_pr(build)
        builds = get_json(f"{CPU_API}?{query}", token)
        cpu = next(
            (
                row
                for row in builds
                if row["commit"] == build.sha
                and row["source"] == "webhook"
                and str((row.get("pull_request") or {}).get("id")) == build.pr
            ),
            None,
        )
        if cpu and cpu["state"] not in {"creating", "scheduled", "running"}:
            result = get_json(f"{CPU_API}/{int(cpu['number'])}", token)
            provenance = result.get("meta_data", {})
            if (
                provenance.get("vime-pr-base") != build.base
                or provenance.get("vime-pr-fork") != live["head"]["repo"]["full_name"]
            ):
                raise ValueError("CPU build is from a different PR source or target")
            require_cpu_pass(result)
            check_live_pr(build)
            print(f"Verified {CPU} #{cpu['number']} for {build.sha}", flush=True)
            return
        if time.monotonic() >= deadline:
            raise ValueError(f"No completed {CPU} for {build.sha}; retry after CPU completion")
        time.sleep(30)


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
    check_event(build, event)
    phase = env.get("VIME_PR_PHASE", "prepare")
    if build.pipeline == CPU and phase == "prepare":
        for key, value in {
            "vime-pr-base": build.base,
            "vime-pr-fork": event["pull_request"]["head"]["repo"]["full_name"],
        }.items():
            subprocess.run(["buildkite-agent", "meta-data", "set", key, value], check=True)
        steps = [guard_worker(s, build.sha) for s in cpu_steps()]
    elif build.pipeline in LABELS:
        check_admission(build, wait=phase == "prepare")
        if phase == "prepare":
            steps = gate_steps(build)
        elif phase == "release":
            steps = suite_steps(build, metadata("pr-suite-selection").splitlines())
        elif phase == "candidate-smoke" and build.pipeline == "vime-npu-ci":
            from pr_npu import candidate_smoke

            steps = candidate_smoke(build)
        else:
            raise ValueError("Unexpected control phase")
    else:
        raise ValueError("Unexpected pipeline")
    subprocess.run(
        ["buildkite-agent", "pipeline", "upload", "--no-interpolation"],
        input=json.dumps({"steps": steps}),
        text=True,
        check=True,
    )


if __name__ == "__main__":
    sys.path.insert(0, str(CONFIG))  # -I excludes even this trusted script's directory.
    main()
