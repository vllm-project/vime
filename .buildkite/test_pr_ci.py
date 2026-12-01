import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pr_ci as ci

SHA = "a" * 40
PR = {
    "number": 536,
    "state": "open",
    "base": {"repo": {"full_name": "vllm-project/vime"}, "ref": "main"},
    "head": {"sha": SHA, "repo": {"full_name": "user/vime"}},
    "labels": [{"name": "ready"}, {"name": "cuda-test"}],
}
BUILD = SimpleNamespace(pr="536", sha=SHA, base="main", pipeline="vime-ci", label="cuda-test")


class Admission(unittest.TestCase):
    def prepare(self, action, labels, pipeline="vime-ci", changed=None):
        build = ci.Build(pipeline, "536", SHA, "main")
        event = {
            "action": action,
            "pull_request": {**PR, "labels": [{"name": n} for n in labels]},
            "label": {"name": changed},
        }
        with patch.object(ci, "set_metadata"), patch.object(ci, "controller_step", return_value={"key": "pr-offer"}):
            return ci.prepare_steps(build, event)

    def test_cpu_without_labels_includes_group_status_only(self):
        for action in ("opened", "reopened", "synchronize"):
            (group,) = self.prepare(action, [])
            self.assertEqual(group["notify"], [{"github_commit_status": {"context": "vime/cpu"}}])
            self.assertEqual({s["key"] for s in group["steps"]}, ci.CPU_KEYS)

    def test_sticky_cuda_combines_checks_and_suite_offer(self):
        group, offer = self.prepare("synchronize", ["ready", "cuda-test"])
        self.assertEqual(set(offer["depends_on"]), ci.CPU_KEYS)
        self.assertEqual(offer["concurrency"], 1)
        self.assertTrue(group["steps"])

    def test_late_label_reuses_cpu_for_all_platforms_in_either_order(self):
        for pipeline, label in ci.LABELS.items():
            for changed in (label, "ready"):
                (offer,) = self.prepare("labeled", ["ready", label], pipeline, changed)
                self.assertNotIn("depends_on", offer)
                self.assertEqual(offer["key"], "pr-offer")

    def test_reject_unrelated_events_and_stale_pr(self):
        for action, label in [("unlabeled", "ready"), ("labeled", "amd-test")]:
            with self.assertRaises(ValueError):
                self.prepare(action, ["ready", "cuda-test"], changed=label)
        for change in [
            {"state": "closed"},
            {"labels": []},
            {"number": 535},
            {"head": {**PR["head"], "sha": "b" * 40}},
        ]:
            with self.assertRaises(ValueError):
                ci.check_pr(BUILD, {**PR, **change})

    def test_job_results_are_independent_of_cuda(self):
        jobs = [{"step_key": k, "state": "passed", "exit_status": 0} for k in ci.CPU_KEYS]
        for state in ("running", "blocked", "passed", "failed"):
            self.assertTrue(ci.cpu_passed({"state": state, "blocked": True, "jobs": jobs}))
        self.assertFalse(ci.cpu_passed({"state": "running", "jobs": jobs[:-1]}))
        for job in [{**jobs[0], "state": "skipped"}, {**jobs[0], "state": "failed"}, {**jobs[0], "exit_status": 1}]:
            with self.assertRaises(ValueError):
                ci.cpu_passed({"state": "running", "jobs": [job, *jobs[1:]]})

    def test_gate_contains_no_hardware_jobs(self):
        with patch.object(ci, "controller_step", return_value={"key": "release"}):
            gate, release = ci.gate_steps(BUILD)
        self.assertEqual(gate["blocked_state"], "running")
        self.assertNotIn("command", gate)
        self.assertEqual(release["depends_on"], gate["key"])

    def test_admission_finds_actual_cpu_producer_while_cuda_is_blocked(self):
        marker = {"vime-cpu-source": "536:main:user/vime"}
        producer = {
            "number": 19,
            "state": "running",
            "blocked": True,
            "commit": SHA,
            "source": "webhook",
            "pull_request": {"id": "536"},
            "meta_data": marker,
        }
        gate_only = {**producer, "number": 20, "meta_data": {}}
        done = {**producer, "jobs": [{"step_key": k, "state": "passed", "exit_status": 0} for k in ci.CPU_KEYS]}
        env = {"VIME_CPU_READ_TOKEN": "fixture", "BUILDKITE_BRANCH": "user:main"}
        with patch.dict(os.environ, env):
            for pipeline in ci.LABELS:
                live = {**PR, "labels": [{"name": "ready"}, {"name": ci.LABELS[pipeline]}]}
                build = ci.Build(pipeline, "536", SHA, "main")
                with patch.object(ci, "get_json", side_effect=[live, [gate_only, producer], done, live]) as get:
                    ci.check_admission(build, False)
                    self.assertTrue(get.call_args_list[2].args[0].endswith("/vime-ci/builds/19"))
                with patch.object(ci, "get_json", side_effect=[live, [gate_only]]), self.assertRaises(ValueError):
                    ci.check_admission(build, False)
                with patch.object(
                    ci, "get_json", side_effect=[live, [producer], done, {**live, "labels": []}]
                ), self.assertRaises(ValueError):
                    ci.check_admission(build, False)

    def test_deduplicate_cuda_offer_only_when_a_menu_was_uploaded(self):
        source = "536:main:user/vime"
        for state, jobs, expected in [
            ("running", [{"step_key": "pr-control"}], False),
            ("running", [{"step_key": "pr-suites"}], True),
            ("passed", [{"step_key": "pr-suites"}], True),
            ("canceled", [{"step_key": "pr-suites"}], False),
        ]:
            row = {"number": 20, "state": state, "jobs": jobs}
            with patch.object(ci, "matching_builds", return_value=[row]):
                self.assertEqual(ci.cuda_menu_exists(BUILD, source), expected)

    def test_prepare_validates_labels_without_cancelling_the_required_cpu_group(self):
        (group,) = self.prepare("synchronize", ["ready", "amd-test"])
        self.assertEqual(group["key"], "pr-cpu")
        with self.assertRaises(ValueError):
            self.prepare("labeled", ["ready"], changed="ready")
        for label in ("amd-test", "npu-test"):
            pipeline = next(p for p in ci.LABELS if ci.LABELS[p] == label)
            (offer,) = self.prepare("synchronize", ["ready", label], pipeline)
            self.assertEqual(offer["agents"], {"queue": "vime-pr-admit"})

    def test_dynamic_suite_selection(self):
        self.assertEqual({s["key"] for s in ci.cpu_steps()}, ci.CPU_KEYS)
        jobs = ci.suite_steps(BUILD, ["short"])
        self.assertEqual(len(jobs), 2)
        self.assertTrue(all(SHA in j["command"] for j in jobs))
        with self.assertRaises(ValueError):
            ci.suite_steps(BUILD, ["unrecognized"])


if __name__ == "__main__":
    unittest.main()
