import os
import unittest
from unittest.mock import patch

import pr_ci as ci
import pr_npu

BUILD = ci.Build("vime-npu-ci", "536", "a" * 40, "ascend")
REPO = "registry.example.org/pr-images/vime"


class NpuSelection(unittest.TestCase):
    def test_prebuilt_and_empty_nightly(self):
        with patch.dict(os.environ, {"VIME_NPU_PR_REPOSITORY": ""}):
            self.assertEqual([o["value"] for o in ci.options(BUILD)], ["smk"])
            jobs = ci.suite_steps(BUILD, ["smk"])
            self.assertTrue(jobs)
            for job in jobs:
                self.assertNotIn("depends_on", job)
                self.assertNotIn("HF_TOKEN", job["env"])
                self.assertEqual(job["env"]["BUILDKITE_COMMIT"], BUILD.sha)

    def test_main_pr_uses_the_portable_qwen_smoke(self):
        build = ci.Build("vime-npu-ci", "536", BUILD.sha, "main")
        with patch.dict(os.environ, {"VIME_NPU_PR_REPOSITORY": ""}):
            (job,) = ci.suite_steps(build, ["smk"])
        self.assertIn("test_qwen3_4B_npu.py", job["command"])

    def test_candidate_then_smoke(self):
        with patch.dict(os.environ, {"VIME_NPU_PR_REPOSITORY": REPO}):
            with patch.object(ci, "controller_step", return_value={"key": "pr-candidate-smoke"}):
                image, later = ci.suite_steps(BUILD, ["image-build"])
            self.assertEqual(later["depends_on"], image["key"])
            self.assertNotIn("--secret", image["command"])
            self.assertIn("--metadata-file", image["command"])
            self.assertIn(BUILD.sha, image["command"])
            digest = "sha256:" + "b" * 64
            with patch.object(ci, "metadata", return_value=digest):
                jobs = pr_npu.candidate_smoke(BUILD)
            self.assertTrue(all(job["image"] == REPO + "@" + digest for job in jobs))
            with patch.object(ci, "metadata", return_value="latest"), self.assertRaises(ValueError):
                pr_npu.candidate_smoke(BUILD)
            with self.assertRaises(ValueError):
                ci.suite_steps(BUILD, ["smk", "image-build"])


if __name__ == "__main__":
    unittest.main()
