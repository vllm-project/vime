"""Temporary PR #645 checks for the CUDA setup that runs before each GPU test."""

import tempfile
import unittest
import zlib
from importlib.metadata import version
from pathlib import Path

NUM_GPUS = 1


class TestCudaEnvironment(unittest.TestCase):
    def test_requirement_and_core_versions(self):
        import roman

        self.assertEqual(version("roman"), "5.1")
        self.assertEqual(roman.toRoman(645), "DCXLV")
        constraints = Path("/opt/vime/constraints.txt").read_text().splitlines()
        for package in ("torch", "vllm", "transformers"):
            self.assertIn(f"{package}=={version(package)}", constraints)

    def test_vllm_patch(self):
        from vllm.utils import local_checkpoint

        # Only the PR's replacement patch provides this alias.
        hasher = local_checkpoint._new_hasher("vime-ci-645")
        hasher.update(b"vime")
        self.assertEqual(hasher.hexdigest(), f"{zlib.adler32(b'vime'):08x}")

    def test_megatron_patch(self):
        import torch
        from megatron.core.dist_checkpointing.strategies import common

        self.assertEqual(common.VIME_CI_PROBE, "pr-645")
        with tempfile.TemporaryDirectory() as directory:
            torch.save({"step": torch.tensor(645, device="cuda")}, Path(directory) / common.COMMON_STATE_FNAME)
            step = common.load_common(directory)["step"]
            self.assertEqual(step.device.type, "cpu")
            self.assertEqual(step.item(), 645)


if __name__ == "__main__":
    unittest.main(verbosity=2)
