"""Ascend PR suite choices. The trusted controller imports this from upstream ascend."""

import os
import re

import npu_suites
import pr_ci as ci


def candidate_repository():
    repo = os.environ.get("VIME_NPU_PR_REPOSITORY", "")
    if repo and not re.fullmatch(r"[a-z0-9.-]+(?::[0-9]+)?(?:/[a-z0-9._-]+)+", repo):
        raise ValueError("Invalid operator-configured PR image repository")
    return repo


def npu_options(build):
    scope = "A3 smoke (up to 16 NPUs/job)" if build.base == "ascend" else "A3 Qwen3-4B smoke (8 NPUs)"
    choices = [{"label": scope + " on the prebuilt image", "value": "smk"}]
    if candidate_repository():
        choices.append({"label": "Build a candidate image and run " + scope, "value": "image-build"})
    return choices


def smoke(build, image):
    steps = []
    for entry in npu_suites.SUITES["smk"]:
        if build.base == "main" and entry[0] != "test_qwen3_4B_npu.py":
            continue
        job = npu_suites.npu_step("smk", *entry, image=image)
        del job["depends_on"]
        job["env"].pop("HF_TOKEN", None)
        job["env"].update(BUILDKITE_COMMIT=build.sha, BUILDKITE_PULL_REQUEST=build.pr)
        steps.append(ci.guard_worker(job, build.sha, "/workspace/build/buildkite"))
    if not steps:
        raise ValueError("No NPU smoke cases configured for this base")
    return steps


def candidate_smoke(build):
    digest = ci.metadata("pr-image-digest")
    repo = candidate_repository()
    if not repo or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise ValueError("Expected the candidate builder's immutable digest")
    return smoke(build, f"{repo}@{digest}")


def npu_steps(build, selected):
    if selected == ["smk"]:
        return smoke(build, npu_suites.DEFAULT_CI_IMAGE)
    if selected != ["image-build"] or not candidate_repository():
        raise ValueError("Select one enabled NPU suite")

    image = {
        "label": "Build PR-scoped A3 image",
        "key": "pr-image-build",
        "agents": {"queue": "vime-npu-pr-image"},
        "timeout_in_minutes": 240,
        "env": {"PR_IMAGE": f"{candidate_repository()}:pr-{build.pr}-{build.sha}"},
        # The isolated builder gets push rights ONLY for the candidate repository.
        # Do not forward registry credentials as secrets to the PR's Dockerfile.
        "command": """set -eu
meta=$(mktemp)
trap 'rm -f "$meta"' EXIT
buildctl build --frontend dockerfile.v0 --local context=. --local dockerfile=docker \\
  --opt filename=Dockerfile.npu --opt "build-arg:VIME_COMMIT=$BUILDKITE_COMMIT" \\
  --metadata-file "$meta" --output "type=image,name=$PR_IMAGE,push=true"
digest=$(jq -er '."containerimage.digest" | select(test("^sha256:[a-f0-9]{64}$"))' "$meta")
buildkite-agent meta-data set pr-image-digest "$digest"
""",
    }
    next_step = ci.controller_step("candidate-smoke")
    next_step["depends_on"] = image["key"]
    return [ci.guard_worker(image, build.sha), next_step]
