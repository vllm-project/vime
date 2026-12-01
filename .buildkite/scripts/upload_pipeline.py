"""Upload existing platform pipelines and suites from a trusted checkout."""

import argparse
import json
import os
import runpy
import subprocess
from pathlib import Path

import yaml

CONFIG = Path(__file__).resolve().parents[1]
SUITE_UPLOAD_KEYS = {
    "pipeline.yml": "gpu-suites-upload",
    "pipeline-rocm.yaml": "rocm-suites-upload",
    "pipeline-npu.yaml": "upload-npu-suites",
}


def worker_values(value):
    """Defer shell expansion to workers when uploading with --no-interpolation."""
    if isinstance(value, str):
        return value.replace("$$", "$").replace(
            "${BUILDKITE_COMMIT}", os.environ.get("BUILDKITE_COMMIT", "${BUILDKITE_COMMIT}")
        )
    if isinstance(value, list):
        return [worker_values(item) for item in value]
    if isinstance(value, dict):
        # HF credentials belong on test workers, not in generated upload output.
        return {
            key: worker_values(item)
            for key, item in value.items()
            if not (key == "HF_TOKEN" and item == "${HF_TOKEN}")
        }
    return value


def initial_pipeline(filename):
    if filename not in SUITE_UPLOAD_KEYS:
        raise ValueError("Unknown platform pipeline")
    pipeline = yaml.safe_load((CONFIG / filename).read_text())
    revision = subprocess.check_output(["git", "-C", str(CONFIG), "rev-parse", "HEAD"], text=True).strip()
    for step in pipeline["steps"]:
        for job in step.get("steps", [step]):
            if job.get("key") == SUITE_UPLOAD_KEYS[filename]:
                bootstrap = yaml.safe_load((CONFIG / "bootstrap.yml").read_text())["steps"][0]
                job.update(
                    command=bootstrap["command"],
                    checkout=bootstrap["checkout"],
                    agents=bootstrap["agents"],
                    env={"VIME_CI_CONFIG_COMMIT": revision, "VIME_CI_UPLOAD_SUITES": "1"},
                )
    if filename == "pipeline-rocm.yaml":
        # The group remains the manifest for selected_pipeline; upload it only
        # after the operator has selected suites.
        pipeline["steps"] = [step for step in pipeline["steps"] if "group" not in step]
    return worker_values(pipeline)


def selected_pipeline(filename):
    if filename == "pipeline.yml":
        suites = runpy.run_path(str(CONFIG / "gpu_suites.py"))
        steps = [
            suites["gpu_step"](suite, *entry)
            for suite in suites["selected_suites"]()
            for entry in suites["SUITES"][suite]
        ]
        if not steps:
            raise ValueError("No GPU suites selected")
        return worker_values({"steps": steps})
    if filename == "pipeline-rocm.yaml":
        raw = os.getenv("ROCM_SUITES")
        if raw is None:
            raw = subprocess.check_output(["buildkite-agent", "meta-data", "get", "rocm-suites"], text=True)
        selected = {name.strip() for name in raw.replace(",", "\n").splitlines() if name.strip()}
        if not selected or not selected <= {"short", "vllm-config"}:
            raise ValueError("Select ROCm short and/or vllm-config")
        pipeline = yaml.safe_load((CONFIG / filename).read_text())
        steps = [
            step
            for group in pipeline["steps"]
            for step in group.get("steps", [])
            if ("short" if step["key"].endswith("-short") else "vllm-config") in selected
        ]
        return worker_values({"env": pipeline["env"], "steps": steps})
    if filename == "pipeline-npu.yaml":
        suites = runpy.run_path(str(CONFIG / "npu_suites.py"))
        values = suites["_read_suite_values"]()
        image = yaml.safe_load((CONFIG / "pipeline-npu-image.yaml").read_text())["steps"][0]
        image["skip"] = "image-build" not in values and os.getenv("BUILDKITE_SOURCE") != "schedule"
        steps = [
            suites["npu_step"](suite, *entry)
            for suite in suites["selected_suites"]()
            for entry in suites["SUITES"][suite]
        ]
        return worker_values({"steps": [image, *steps]})
    raise ValueError("Unknown platform pipeline")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pipeline", choices=SUITE_UPLOAD_KEYS)
    parser.add_argument("--suites", action="store_true")
    args = parser.parse_args()
    pipeline = selected_pipeline(args.pipeline) if args.suites else initial_pipeline(args.pipeline)
    subprocess.run(
        ["buildkite-agent", "pipeline", "upload", "--no-interpolation"],
        input=json.dumps(pipeline),
        text=True,
        check=True,
    )
