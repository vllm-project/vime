"""Ascend PR suite choices. The trusted controller imports this from upstream ascend."""

import os
import re

import npu_suites


def candidate_repository():
    repo = os.environ.get("VIME_NPU_PR_REPOSITORY", "")
    if repo and not re.fullmatch(r"[a-z0-9.-]+(?::[0-9]+)?(?:/[a-z0-9._-]+)+", repo):
        raise ValueError("Invalid operator-configured PR image repository")
    return repo


def suite_options(build):
    scope = "A3 smoke (up to 16 NPUs/job)" if build.base_branch == "ascend" else "A3 Qwen3-4B smoke (8 NPUs)"
    choices = [{"label": scope + " on the prebuilt image", "value": "smk"}]
    if candidate_repository():
        choices.append({"label": "Build a candidate image and run " + scope, "value": "image-build"})
    return choices


def smoke_steps(build, image):
    steps = []
    for entry in npu_suites.SUITES["smk"]:
        if build.base_branch == "main" and entry[0] != "test_qwen3_4B_npu.py":
            continue
        job = npu_suites.npu_step("smk", *entry, image=image)
        del job["depends_on"]
        job["env"].pop("HF_TOKEN", None)
        job["env"].update(BUILDKITE_COMMIT=build.commit, BUILDKITE_PULL_REQUEST=build.number)
        steps.append(job)
    if not steps:
        raise ValueError("No NPU smoke cases configured for this base")
    return steps


def candidate_smoke_steps(build, digest):
    repo = candidate_repository()
    if not repo or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise ValueError("Expected the candidate builder's immutable digest")
    return smoke_steps(build, f"{repo}@{digest}")


def prebuilt_smoke_steps(build):
    return smoke_steps(build, npu_suites.DEFAULT_CI_IMAGE)


def image_build_step(build):
    if not candidate_repository():
        raise ValueError("Configure a candidate image repository first")
    image = {
        "label": "Build PR-scoped A3 image",
        "key": "pr-image-build",
        "agents": {"queue": "vime-npu-pr-image"},
        "timeout_in_minutes": 240,
        "env": {"PR_IMAGE": f"{candidate_repository()}:pr-{build.number}-{build.commit}"},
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
    return image
