"""PR identity, source validation and CPU build results for trusted CI jobs."""

import json
import os
import re
import time
from dataclasses import dataclass
from urllib.parse import urlencode
from urllib.request import Request, urlopen

REPOSITORY = "vllm-project/vime"
CPU_PIPELINE = "vime-ci"
CPU_STEP_KEYS = {
    "pre-commit",
    "docs-lab-generator",
    "docs-lab-browser",
    "plugin-contracts",
    "agent-adapter",
    "upstream-sync-cpu",
    "utils",
}
PLATFORM_LABELS = {"vime-ci": "cuda-test", "vime-amd-ci": "amd-test", "vime-npu-ci": "npu-test"}
CPU_BUILDS_URL = "https://api.buildkite.com/v2/organizations/vllm/pipelines/vime-ci/builds"


@dataclass(frozen=True)
class PullRequestBuild:
    pipeline: str
    number: str
    commit: str
    base_branch: str
    manual: bool = False

    @property
    def platform_label(self):
        return PLATFORM_LABELS[self.pipeline]

    @classmethod
    def from_environment(cls):
        env = os.environ
        source = env["BUILDKITE_SOURCE"]
        build = cls(
            env["BUILDKITE_PIPELINE_SLUG"],
            env["VIME_PR_NUMBER"],
            env["BUILDKITE_COMMIT"],
            env["VIME_PR_BASE"],
            source in {"ui", "api"} or bool(env.get("BUILDKITE_REBUILT_FROM_BUILD_ID")),
        )
        if (
            env["BUILDKITE_ORGANIZATION_SLUG"] != "vllm"
            or build.pipeline not in PLATFORM_LABELS
            or source not in {"webhook", "ui", "api"}
            or build.base_branch not in {"main", "ascend"}
            or not re.fullmatch(r"[1-9][0-9]*", build.number)
            or not re.fullmatch(r"[a-f0-9]{40}", build.commit)
        ):
            raise ValueError("Expected a vime PR with a full commit SHA and a supported build source")
        return build


def validate_pull_request(build, pr, *, require_labels=True):
    if (
        pr["state"] != "open"
        or str(pr["number"]) != build.number
        or pr["head"]["sha"] != build.commit
        or pr["base"]["ref"] != build.base_branch
        or pr["base"]["repo"]["full_name"] != REPOSITORY
        or not pr["head"]["repo"]
        or (not build.manual and pr["head"]["repo"]["full_name"].casefold() == REPOSITORY)
    ):
        raise ValueError("PR changed or closed")
    if (
        require_labels
        and not build.manual
        and not {"ready", build.platform_label} <= {label["name"] for label in pr["labels"]}
    ):
        raise ValueError("Platform selection withdrawn or incomplete")


def validate_event(build, event):
    cpu_event = build.pipeline == CPU_PIPELINE and event["action"] in {"opened", "reopened", "synchronize"}
    validate_pull_request(build, event["pull_request"], require_labels=not cpu_event)
    if cpu_event or event["action"] == "synchronize":
        return cpu_event
    if event["action"] == "labeled" and event["label"]["name"] in {"ready", build.platform_label}:
        return False
    raise ValueError("Unexpected PR event")


def get_json(url, token):
    headers = {"Authorization": "Bearer " + token} if token else {}
    with urlopen(Request(url, headers=headers), timeout=20) as response:
        return json.load(response)


def cpu_jobs_passed(cpu):
    # The build can be blocked on CUDA, or CUDA can already have failed.
    passed = set()
    for job in cpu["jobs"]:
        key = job.get("step_key")
        if key not in CPU_STEP_KEYS or job.get("retried"):
            continue
        if job["state"] == "passed" and str(job.get("exit_status")) == "0":
            passed.add(key)
        elif job["state"] not in {"waiting", "scheduled", "assigned", "accepted", "running", "pending"}:
            raise ValueError(f"Required CPU check {key} did not pass: {job['state']}")
    if passed == CPU_STEP_KEYS:
        return True
    if cpu["state"] in {"failed", "passed", "canceled", "skipped", "not_run"}:
        raise ValueError("Completed build lacks seven successful CPU jobs")
    return False


def list_matching_builds(build, marker, scope, *, jobs=False):
    query = urlencode(
        {
            "commit": build.commit,
            "meta_data[" + marker + "]": scope,
            "per_page": 100,
            "exclude_jobs": "false" if jobs else "true",
        }
    )
    rows = get_json(f"{CPU_BUILDS_URL}?{query}", os.environ["VIME_CPU_READ_TOKEN"])
    return [
        row
        for row in rows
        if row["commit"] == build.commit
        and row["source"] in {"webhook", "ui", "api"}
        and str((row.get("pull_request") or {}).get("id", build.number)) == build.number
        and row.get("meta_data", {}).get(marker) == scope
    ]


def read_pull_request(build):
    url = f"https://api.github.com/repos/{REPOSITORY}/pulls/{build.number}"
    pr = get_json(url, os.getenv("VIME_GITHUB_READ_TOKEN"))
    validate_pull_request(build, pr)
    return pr


def wait_for_cpu_checks(build, wait):
    deadline = time.monotonic() + (90 * 60 if wait else 0)
    while True:
        live = read_pull_request(build)
        scope = f"{build.number}:{build.base_branch}:{live['head']['repo']['full_name']}"
        rows = list_matching_builds(build, "vime-cpu-source", scope)
        if rows:
            number = max(int(row["number"]) for row in rows)
            result = get_json(f"{CPU_BUILDS_URL}/{number}", os.environ["VIME_CPU_READ_TOKEN"])
            if result.get("meta_data", {}).get("vime-cpu-source") != scope:
                raise ValueError("CPU build is from a different PR source or target")
            if cpu_jobs_passed(result):
                read_pull_request(build)
                print(f"Verified seven CPU jobs on {CPU_PIPELINE} #{number} for {build.commit}", flush=True)
                return scope
        if time.monotonic() >= deadline:
            raise ValueError(f"No successful CPU group for {build.commit}; retry after CPU completion")
        time.sleep(30)


def cuda_picker_exists(build, scope):
    # Look only at builds that actually uploaded a picker. A control failure
    # before the upload must leave room for another label delivery to recover.
    for row in list_matching_builds(build, "vime-pr-cuda-picker", scope, jobs=True):
        if row["state"] not in {"failed", "canceled", "skipped", "not_run"} and any(
            j.get("step_key") == "pr-suites" for j in row["jobs"]
        ):
            print(f"CUDA picker already exists on {CPU_PIPELINE} #{row['number']}", flush=True)
            return True
    return False
