import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

BUILD_KITE_DIR = Path(__file__).resolve().parents[2] / ".buildkite"
sys.path[:0] = [str(BUILD_KITE_DIR / "scripts"), str(BUILD_KITE_DIR)]
import npu_pipeline
import pr_build
import upload_pr_pipeline as pipeline

NUM_GPUS = 0

BUILD = pr_build.PullRequestBuild("vime-npu-ci", "536", "a" * 40, "ascend")
REPO = "registry.example.org/pr-images/vime"


class NpuSelection(unittest.TestCase):
    def test_prebuilt_and_empty_nightly(self):
        with patch.dict(os.environ, {"VIME_NPU_PR_REPOSITORY": ""}):
            self.assertEqual([o["value"] for o in pipeline.suite_options(BUILD)], ["smk"])
            jobs = pipeline.selected_test_steps(BUILD, ["smk"])
            self.assertTrue(jobs)
            for job in jobs:
                self.assertNotIn("depends_on", job)
                self.assertNotIn("HF_TOKEN", job["env"])
                self.assertEqual(job["env"]["BUILDKITE_COMMIT"], BUILD.commit)

    def test_main_pr_uses_the_portable_qwen_smoke(self):
        build = pr_build.PullRequestBuild("vime-npu-ci", "536", BUILD.commit, "main")
        with patch.dict(os.environ, {"VIME_NPU_PR_REPOSITORY": ""}):
            (job,) = pipeline.selected_test_steps(build, ["smk"])
        self.assertIn("test_qwen3_4B_npu.py", job["command"])

    def test_candidate_then_smoke(self):
        with patch.dict(os.environ, {"VIME_NPU_PR_REPOSITORY": REPO}):
            with patch.object(pipeline, "control_step", return_value={"key": "pr-candidate-smoke"}):
                image, later = pipeline.selected_test_steps(BUILD, ["image-build"])
            self.assertEqual(later["depends_on"], image["key"])
            self.assertNotIn("--secret", image["command"])
            self.assertIn("--metadata-file", image["command"])
            self.assertIn(BUILD.commit, image["command"])
            digest = "sha256:" + "b" * 64
            jobs = npu_pipeline.candidate_smoke_steps(BUILD, digest)
            self.assertTrue(all(job["image"] == REPO + "@" + digest for job in jobs))
            with self.assertRaises(ValueError):
                npu_pipeline.candidate_smoke_steps(BUILD, "latest")
            with self.assertRaises(ValueError):
                pipeline.selected_test_steps(BUILD, ["smk", "image-build"])


if __name__ == "__main__":
    unittest.main()
