"""CPU-only regression coverage for Buildkite PR admission and generated steps."""

import io
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

BUILD_KITE_DIR = Path(__file__).resolve().parents[2] / ".buildkite"
sys.path[:0] = [str(BUILD_KITE_DIR / "scripts"), str(BUILD_KITE_DIR)]
import pr_build
import upload_pr_pipeline as pipeline

NUM_GPUS = 0
SHA = "a" * 40
PR = {
    "number": 536,
    "state": "open",
    "base": {"repo": {"full_name": "vllm-project/vime"}, "ref": "main"},
    "head": {"sha": SHA, "repo": {"full_name": "user/vime"}},
    "labels": [{"name": "ready"}, {"name": "cuda-test"}],
}


def build(slug="vime-ci", manual=False):
    return pr_build.PullRequestBuild(slug, "536", SHA, "main", manual)


class PullRequestAdmission(unittest.TestCase):
    def test_manual_sources_and_rebuilds_are_recognized(self):
        env = {
            "BUILDKITE_ORGANIZATION_SLUG": "vllm",
            "BUILDKITE_PIPELINE_SLUG": "vime-ci",
            "VIME_PR_NUMBER": "536",
            "VIME_PR_BASE": "main",
            "BUILDKITE_COMMIT": SHA,
        }
        for source, rebuilt, manual in [
            ("ui", "", True),
            ("api", "", True),
            ("webhook", "", False),
            ("webhook", "original-id", True),
        ]:
            with patch.dict(
                os.environ, {**env, "BUILDKITE_SOURCE": source, "BUILDKITE_REBUILT_FROM_BUILD_ID": rebuilt}, clear=True
            ):
                self.assertEqual(pr_build.PullRequestBuild.from_environment().manual, manual)
        for change in [{"BUILDKITE_SOURCE": "schedule"}, {"BUILDKITE_COMMIT": "HEAD"}, {"VIME_PR_BASE": "untrusted"}]:
            with patch.dict(os.environ, {**env, "BUILDKITE_SOURCE": "ui", **change}, clear=True):
                with self.assertRaises(ValueError):
                    pr_build.PullRequestBuild.from_environment()

    def test_manual_pr_needs_no_labels_but_must_match_current_commit(self):
        pr_build.validate_pull_request(build(manual=True), {**PR, "labels": []})
        for change in [{"state": "closed"}, {"head": {**PR["head"], "sha": "b" * 40}}, {"number": 535}]:
            with self.assertRaises(ValueError):
                pr_build.validate_pull_request(build(manual=True), {**PR, **change})
        with self.assertRaises(ValueError):
            pr_build.validate_pull_request(build(), {**PR, "labels": []})

    def prepare(self, action="synchronize", labels=(), slug="vime-ci", manual=False, changed=None):
        pr = {**PR, "labels": [{"name": name} for name in labels]}
        event = {"action": action, "pull_request": pr, "label": {"name": changed}}
        with patch.object(pipeline, "control_step", return_value={"key": "pr-offer"}), patch.object(
            pipeline, "set_metadata"
        ):
            return pipeline.initial_steps(build(slug, manual), pr, None if manual else event)

    def test_unlabeled_push_only_uploads_cpu_group(self):
        for action in ("opened", "reopened", "synchronize"):
            (group,) = self.prepare(action)
            self.assertEqual({s["key"] for s in group["steps"]}, pr_build.CPU_STEP_KEYS)
            self.assertEqual(group["notify"], [{"github_commit_status": {"context": "vime/cpu"}}])

    def test_manual_cuda_refreshes_cpu_and_offers_suites_without_a_webhook(self):
        group, offer = self.prepare(manual=True)
        self.assertEqual(group["key"], "pr-cpu")
        self.assertEqual(set(offer["depends_on"]), pr_build.CPU_STEP_KEYS)
        self.assertEqual(offer["concurrency"], 1)

    def test_late_labels_both_orders_and_manual_other_platforms(self):
        for slug, label in pr_build.PLATFORM_LABELS.items():
            for changed in ("ready", label):
                (offer,) = self.prepare("labeled", ["ready", label], slug, changed=changed)
                self.assertNotIn("depends_on", offer)
            if slug != "vime-ci":
                (offer,) = self.prepare(slug=slug, manual=True)
                self.assertEqual(offer["agents"], {"queue": "vime-pr-admit"})

    def test_incomplete_or_irrelevant_label_events_are_rejected(self):
        for action, labels, changed in [
            ("labeled", ["ready"], "ready"),
            ("unlabeled", ["ready", "cuda-test"], "cuda-test"),
            ("labeled", ["ready", "cuda-test"], "amd-test"),
        ]:
            with self.assertRaises(ValueError):
                self.prepare(action, labels, changed=changed)

    def test_cpu_result_is_independent_of_cuda(self):
        jobs = [{"step_key": k, "state": "passed", "exit_status": 0} for k in pr_build.CPU_STEP_KEYS]
        for state in ("passed", "running", "blocked", "failed"):
            self.assertTrue(pr_build.cpu_jobs_passed({"state": state, "jobs": jobs}))
        self.assertFalse(pr_build.cpu_jobs_passed({"state": "running", "jobs": jobs[:-1]}))
        for state in ("failed", "skipped", "canceled"):
            with self.assertRaises(ValueError):
                pr_build.cpu_jobs_passed({"state": "running", "jobs": [{**jobs[0], "state": state}, *jobs[1:]]})

    def test_manual_cpu_results_match_native_pr_builds_without_branch_filter(self):
        scope = "536:main:user/vime"
        row = {
            "number": 19,
            "state": "running",
            "commit": SHA,
            "source": "ui",
            "pull_request": None,
            "meta_data": {"vime-cpu-source": scope},
        }
        result = {
            **row,
            "jobs": [{"step_key": k, "state": "passed", "exit_status": 0} for k in pr_build.CPU_STEP_KEYS],
        }
        with patch.dict(os.environ, {"VIME_CPU_READ_TOKEN": "fixture"}):
            for manual in (False, True):
                live = {**PR, "labels": []} if manual else PR
                with patch.object(pr_build, "get_json", side_effect=[live, [row], result, live]) as get:
                    pr_build.wait_for_cpu_checks(build(manual=manual), False)
                    self.assertNotIn("branch=", get.call_args_list[1].args[0])
                with patch.object(pr_build, "get_json", side_effect=[live, [{**row, "meta_data": {}}]]):
                    with self.assertRaises(ValueError):
                        pr_build.wait_for_cpu_checks(build(manual=manual), False)
                with patch.object(
                    pr_build, "get_json", side_effect=[live, [row], result, {**live, "state": "closed"}]
                ):
                    with self.assertRaises(ValueError):
                        pr_build.wait_for_cpu_checks(build(manual=manual), False)

    def test_manual_dispatch_uses_live_pr_without_webhook_and_rechecks_cpu(self):
        env = {
            "BUILDKITE_ORGANIZATION_SLUG": "vllm",
            "BUILDKITE_PIPELINE_SLUG": "vime-ci",
            "VIME_PR_NUMBER": "536",
            "VIME_PR_BASE": "main",
            "BUILDKITE_COMMIT": SHA,
            "BUILDKITE_SOURCE": "ui",
        }
        for source, rebuilt in [("ui", ""), ("api", ""), ("webhook", "original-id")]:
            with patch.dict(
                os.environ, {**env, "BUILDKITE_SOURCE": source, "BUILDKITE_REBUILT_FROM_BUILD_ID": rebuilt}, clear=True
            ):
                with patch.object(pr_build, "read_pull_request", return_value={**PR, "labels": []}), patch.object(
                    pipeline, "read_metadata", side_effect=AssertionError("manual read webhook")
                ), patch.object(pipeline, "control_step", return_value={"key": "pr-offer"}), patch.object(
                    pipeline.subprocess, "run"
                ) as execute:
                    pipeline.main()
                    uploaded = json.loads(execute.call_args.kwargs["input"])["steps"]
                    self.assertEqual(uploaded[0]["key"], "pr-cpu")
                    self.assertEqual(uploaded[1]["key"], "pr-offer")
                    self.assertIn("--no-interpolation", execute.call_args.args[0])

                os.environ["VIME_PR_PHASE"] = "release"
                with patch.object(pr_build, "read_pull_request", return_value={**PR, "labels": []}), patch.object(
                    pr_build, "wait_for_cpu_checks", side_effect=ValueError("CPU failed")
                ), patch.object(pipeline.subprocess, "run") as execute:
                    with self.assertRaisesRegex(ValueError, "CPU failed"):
                        pipeline.main()
                    execute.assert_not_called()

    def test_automatic_picker_dedup_and_manual_rerun(self):
        for state, jobs, expected in [
            ("running", [{"step_key": "pr-control"}], False),
            ("running", [{"step_key": "pr-suites"}], True),
            ("passed", [{"step_key": "pr-suites"}], True),
            ("canceled", [{"step_key": "pr-suites"}], False),
        ]:
            row = {"number": 20, "state": state, "jobs": jobs}
            with patch.object(pr_build, "list_matching_builds", return_value=[row]):
                self.assertEqual(pr_build.cuda_picker_exists(build(), "scope"), expected)
        env = {
            "BUILDKITE_ORGANIZATION_SLUG": "vllm",
            "BUILDKITE_PIPELINE_SLUG": "vime-ci",
            "VIME_PR_NUMBER": "536",
            "VIME_PR_BASE": "main",
            "BUILDKITE_COMMIT": SHA,
            "BUILDKITE_SOURCE": "ui",
            "VIME_PR_PHASE": "offer",
        }
        with patch.dict(os.environ, env, clear=True), patch.object(
            pr_build, "read_pull_request", return_value={**PR, "labels": []}
        ), patch.object(pr_build, "wait_for_cpu_checks", return_value="scope"), patch.object(
            pr_build, "cuda_picker_exists", side_effect=AssertionError("manual deduplicated")
        ), patch.object(
            pipeline, "control_step", return_value={"key": "pr-release"}
        ), patch.object(
            pipeline.subprocess, "run"
        ) as execute:
            pipeline.main()
            gate, release = json.loads(execute.call_args.kwargs["input"])["steps"]
            self.assertEqual(gate["key"], "pr-suites")
            self.assertEqual(release["depends_on"], "pr-suites")

    def test_manual_release_checks_cpu_then_uploads_selected_jobs_without_labels(self):
        env = {
            "BUILDKITE_ORGANIZATION_SLUG": "vllm",
            "BUILDKITE_PIPELINE_SLUG": "vime-ci",
            "VIME_PR_NUMBER": "536",
            "VIME_PR_BASE": "main",
            "BUILDKITE_COMMIT": SHA,
            "BUILDKITE_SOURCE": "api",
            "VIME_PR_PHASE": "release",
        }
        with patch.dict(os.environ, env, clear=True), patch.object(
            pr_build, "read_pull_request", return_value={**PR, "labels": []}
        ), patch.object(pr_build, "wait_for_cpu_checks", return_value="536:main:user/vime") as cpu, patch.object(
            pipeline, "read_metadata", return_value="short"
        ) as selection, patch.object(
            pipeline.subprocess, "run"
        ) as execute:
            pipeline.main()
            self.assertTrue(cpu.call_args.args[0].manual)
            self.assertEqual(cpu.call_args.kwargs, {"wait": False})
            selection.assert_called_once_with("pr-suite-selection")
            (group,) = json.loads(execute.call_args.kwargs["input"])["steps"]
            self.assertEqual(group["key"], "pr-cuda-tests")
            self.assertEqual(len(group["steps"]), 2)

    def test_bootstrap_resolves_manual_pr_and_fetches_only_upstream_control_code(self):
        command = yaml.safe_load((pipeline.CONFIG / "pipeline-pr.yml").read_text())["steps"][0]["command"]
        program = command.split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
        env = {
            "BUILDKITE_SOURCE": "ui",
            "BUILDKITE_PIPELINE_SLUG": "vime-npu-ci",
            "BUILDKITE_BRANCH": "refs/pull/536/head",
            "BUILDKITE_COMMIT": SHA,
            "BUILDKITE_PULL_REQUEST": "false",
        }
        for source, rebuilt, pr_number in [("ui", "", "false"), ("webhook", "id", "536")]:
            with patch.dict(
                os.environ,
                {
                    **env,
                    "BUILDKITE_SOURCE": source,
                    "BUILDKITE_REBUILT_FROM_BUILD_ID": rebuilt,
                    "BUILDKITE_PULL_REQUEST": pr_number,
                },
                clear=True,
            ):
                with patch(
                    "urllib.request.urlopen", return_value=io.BytesIO(json.dumps(PR).encode())
                ) as request, patch("subprocess.run") as execute:
                    exec(compile(program, "<trusted-bootstrap>", "exec"), {})
                    self.assertTrue(request.call_args.args[0].full_url.endswith("/pulls/536"))
                    self.assertEqual(os.environ["VIME_PR_BASE"], "main")
                    self.assertEqual(os.environ["VIME_PR_NUMBER"], "536")
                    fetch_command = execute.call_args_list[1].args[0]
                    self.assertEqual(
                        fetch_command[-2:], ["https://github.com/vllm-project/vime.git", "refs/heads/ascend"]
                    )
                    self.assertTrue(
                        str(execute.call_args.args[0][-1]).endswith(".buildkite/scripts/upload_pr_pipeline.py")
                    )

    def test_gate_and_selection_preserve_test_commands(self):
        with patch.object(pipeline, "control_step", return_value={"key": "release"}):
            gate, release = pipeline.suite_selection_steps(build())
        self.assertEqual(gate["blocked_state"], "running")
        self.assertEqual(release["depends_on"], gate["key"])
        self.assertNotIn("command", gate)
        jobs = pipeline.selected_test_steps(build(), ["short"])
        self.assertEqual(len(jobs), 2)
        self.assertTrue(all(SHA in j["command"] for j in jobs))
        with self.assertRaises(ValueError):
            pipeline.selected_test_steps(build(), ["unknown"])


if __name__ == "__main__":
    unittest.main()
