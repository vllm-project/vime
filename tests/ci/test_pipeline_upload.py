"""CPU regressions for the trusted platform uploader."""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

CONFIG = Path(__file__).resolve().parents[2] / ".buildkite"
sys.path[:0] = [str(CONFIG / "scripts"), str(CONFIG)]
import upload_pipeline

NUM_GPUS = 0


class PipelineUpload(unittest.TestCase):
    def test_cuda_keeps_precommit_checks_and_suite_selection(self):
        pipeline = upload_pipeline.initial_pipeline("pipeline.yml")
        steps = {step["key"]: step for step in pipeline["steps"]}
        self.assertIn("pre-commit", steps)
        self.assertEqual(steps["gpu-gate"]["depends_on"], "pre-commit")
        uploader = steps["gpu-suites-upload"]
        self.assertEqual(uploader["checkout"], {"skip": True})
        self.assertIn("git", uploader["command"])
        self.assertEqual(uploader["agents"], {"queue": "vime-pr-upload"})
        self.assertEqual(uploader["depends_on"], "gpu-gate")
        self.assertRegex(uploader["env"]["VIME_CI_CONFIG_COMMIT"], r"^[a-f0-9]{40}$")

    def test_cuda_suites_use_existing_manifest(self):
        with patch.dict(os.environ, {"GPU_SUITES": "short,ckpt"}):
            pipeline = upload_pipeline.selected_pipeline("pipeline.yml")
        self.assertEqual(len(pipeline["steps"]), 7)
        for step in pipeline["steps"]:
            self.assertIn("gpu_lock_exec.py", step["command"])

    def test_rejects_unrecognized_pipeline(self):
        with self.assertRaises(ValueError):
            upload_pipeline.initial_pipeline("../untrusted.yml")

    @unittest.skipUnless((CONFIG / "pipeline-rocm.yaml").exists(), "ROCm manifest is on main")
    def test_rocm_selection_preserves_existing_resources(self):
        initial = upload_pipeline.initial_pipeline("pipeline-rocm.yaml")
        self.assertEqual(initial["steps"][0]["fields"][0]["key"], "rocm-suites")
        self.assertEqual(len(initial["steps"]), 2)
        self.assertEqual(initial["steps"][1]["key"], "rocm-suites-upload")
        self.assertEqual(initial["steps"][1]["checkout"], {"skip": True})
        with patch.dict(os.environ, {"ROCM_SUITES": "short"}):
            steps = upload_pipeline.selected_pipeline("pipeline-rocm.yaml")["steps"]
        self.assertEqual(len(steps), 3)
        self.assertEqual(sum(step["soft_fail"] for step in steps), 2)
        self.assertTrue(all(step["agents"]["queue"] == "amd_mi355_vime_rl" for step in steps))
        with patch.dict(os.environ, {"ROCM_SUITES": "vllm-config"}):
            self.assertEqual(len(upload_pipeline.selected_pipeline("pipeline-rocm.yaml")["steps"]), 4)
        with patch.dict(os.environ, {"ROCM_SUITES": "unrecognized"}), self.assertRaises(ValueError):
            upload_pipeline.selected_pipeline("pipeline-rocm.yaml")

    @unittest.skipUnless((CONFIG / "npu_suites.py").exists(), "NPU manifest is on ascend")
    def test_npu_precommit_and_selected_image_path(self):
        initial = upload_pipeline.initial_pipeline("pipeline-npu.yaml")
        steps = {s["key"]: s for s in initial["steps"][0]["steps"]}
        self.assertIn("pre-commit-npu", steps)
        self.assertEqual(steps["npu-gate"]["depends_on"], "pre-commit-npu")
        self.assertEqual(steps["upload-npu-suites"]["checkout"], {"skip": True})
        with patch.dict(os.environ, {"NPU_SUITES": "smk", "BUILDKITE_SOURCE": "webhook"}):
            steps = upload_pipeline.selected_pipeline("pipeline-npu.yaml")["steps"]
        self.assertEqual(len(steps), 11)
        self.assertTrue(steps[0]["skip"])
        self.assertTrue(all(step["depends_on"] == "image-build-npu" for step in steps[1:]))
        with patch.dict(
            os.environ, {"NPU_SUITES": "image-build", "BUILDKITE_SOURCE": "webhook", "BUILDKITE_COMMIT": "a" * 40}
        ):
            steps = upload_pipeline.selected_pipeline("pipeline-npu.yaml")["steps"]
        self.assertFalse(steps[0]["skip"])
        self.assertTrue(all(":a" in step["image"] for step in steps[1:]))

    def test_bootstrap_loads_upstream_config_for_automatic_and_manual_runs(self):
        command = yaml.safe_load((CONFIG / "bootstrap.yml").read_text())["steps"][0]["command"]
        program = command.split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
        for slug, branch, filename in [
            ("vime-ci", "ascend", "pipeline.yml"),
            ("vime-amd-ci", "main", "pipeline-rocm.yaml"),
            ("vime-npu-ci", "ascend", "pipeline-npu.yaml"),
        ]:
            for source in ("webhook", "ui", "api"):
                for suites in ("", "1"):
                    env = {
                        "BUILDKITE_PIPELINE_SLUG": slug,
                        "BUILDKITE_SOURCE": source,
                        "BUILDKITE_PULL_REQUEST_BASE_BRANCH": "ascend",
                        "VIME_CI_UPLOAD_SUITES": suites,
                    }
                    with patch.dict(os.environ, env, clear=True), patch("subprocess.run") as execute:
                        exec(compile(program, "<trusted-bootstrap>", "exec"), {})
                        fetch = execute.call_args_list[1].args[0]
                        self.assertEqual(
                            fetch[-2:], ["https://github.com/vllm-project/vime.git", "refs/heads/" + branch]
                        )
                        args = execute.call_args.args[0]
                        self.assertIn(filename, args)
                        self.assertEqual("--suites" in args, suites == "1")
        with patch.dict(
            os.environ,
            {"BUILDKITE_PIPELINE_SLUG": "vime-ci", "BUILDKITE_PULL_REQUEST_BASE_BRANCH": "user-branch"},
            clear=True,
        ):
            with self.assertRaises(SystemExit), patch("subprocess.run") as execute:
                exec(compile(program, "<trusted-bootstrap>", "exec"), {})
            execute.assert_not_called()

    def test_worker_dollars_are_not_expanded_on_uploader(self):
        command = 'echo "$$HOME" "$BUILDKITE_COMMIT"'
        self.assertEqual(
            upload_pipeline.worker_values({"command": command}), {"command": 'echo "$HOME" "$BUILDKITE_COMMIT"'}
        )


if __name__ == "__main__":
    unittest.main()
