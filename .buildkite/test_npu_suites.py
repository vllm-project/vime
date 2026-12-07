import hashlib
import subprocess
import unittest
from unittest.mock import patch

import npu_suites

MIRROR = "swr.cn-southwest-2.myhuaweicloud.com/base_image/ascend-ci/vime/vime"


class TestSmokeImages(unittest.TestCase):
    def test_smoke_pins_each_variant_to_its_mirrored_manifest(self):
        manifests = {
            "ascend-a3": b'{"schemaVersion":2,"mediaType":"application/vnd.oci.image.index.v1+json","manifests":[]}\n',
            "ascend-a5": b'{"schemaVersion":2,"mediaType":"application/vnd.docker.distribution.manifest.list.v2+json","manifests":[]}',
        }
        for hardware in npu_suites.HARDWARE.values():
            self.assertEqual(hardware.default_image, f"{MIRROR}:{hardware.queue}")

        def inspect(command, **kwargs):
            self.assertEqual(command[:-1], ["docker", "buildx", "imagetools", "inspect", "--raw"])
            repository, tag = command[-1].rsplit(":", 1)
            self.assertEqual(repository, MIRROR)
            return manifests[tag]

        with patch.object(npu_suites, "BUILDKITE_SOURCE", "ui"), patch(
            "subprocess.check_output", side_effect=inspect
        ) as lookup:
            steps = npu_suites.generate_steps(["smk"], include_builds=True)

        self.assertEqual(lookup.call_count, len(manifests))
        self.assertEqual({step["agents"]["queue"] for step in steps}, set(manifests))
        for step in steps:
            digest = hashlib.sha256(manifests[step["agents"]["queue"]]).hexdigest()
            self.assertEqual(step["image"], f"{MIRROR}@sha256:{digest}")

    def test_failed_lookup_stops_pipeline_generation(self):
        with patch.object(npu_suites, "BUILDKITE_SOURCE", "ui"), patch(
            "subprocess.check_output", side_effect=subprocess.CalledProcessError(1, "docker")
        ), self.assertRaisesRegex(SystemExit, "ascend-a3"):
            npu_suites.generate_steps(["smk"], include_builds=True)

    def test_fresh_builds_use_the_matching_commit_image(self):
        for source, suites in (("ui", ["image-build"]), ("schedule", ["smk"])):
            with self.subTest(source=source), patch.object(npu_suites, "BUILDKITE_SOURCE", source), patch.object(
                npu_suites, "VIME_IMAGE_TAG", "abc123"
            ), patch("subprocess.check_output", side_effect=AssertionError("unexpected registry lookup")):
                steps = npu_suites.generate_steps(suites, include_builds=True)
                build_keys = {step["key"] for step in steps if "key" in step}
                self.assertEqual(build_keys, {"image-build-npu", "image-build-npu-a5"})
                for step in steps:
                    if "image" in step:
                        suffix = "-a5" if step["agents"]["queue"] == "ascend-a5" else ""
                        self.assertEqual(step["image"], f"{npu_suites.IMAGE_REGISTRY}/vime-ci-npu:abc123{suffix}")
                        self.assertEqual(step["depends_on"], f"image-build-npu{suffix}")
