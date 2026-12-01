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
    def test_sticky_labels_and_both_orders(self):
        for action, label in [("synchronize", None), ("labeled", "cuda-test"), ("labeled", "ready")]:
            ci.check_event(BUILD, {"action": action, "pull_request": PR, "label": {"name": label}})
            ci.check_pr(BUILD, PR)

    def test_reject_unrelated_events_and_stale_pr(self):
        for action, label in [("opened", "ready"), ("unlabeled", "ready"), ("labeled", "amd-test")]:
            with self.assertRaises(ValueError):
                ci.check_event(BUILD, {"action": action, "label": {"name": label}, "pull_request": PR})
        for change in [
            {"state": "closed"},
            {"labels": []},
            {"number": 535},
            {"head": {**PR["head"], "sha": "b" * 40}},
        ]:
            with self.assertRaises(ValueError):
                ci.check_pr(BUILD, {**PR, **change})

    def test_cpu_requires_all_real_passes(self):
        jobs = [{"step_key": key, "state": "passed", "exit_status": 0} for key in ci.CPU_KEYS]
        build = {"state": "passed", "blocked": False, "jobs": jobs}
        ci.require_cpu_pass(build)
        for change in [
            {"blocked": True},
            {"state": "failed"},
            {"jobs": jobs[:-1]},
            {"jobs": [{**jobs[0], "state": "skipped"}, *jobs[1:]]},
            {"jobs": [{**jobs[0], "exit_status": 1}, *jobs[1:]]},
        ]:
            with self.assertRaises(ValueError):
                ci.require_cpu_pass({**build, **change})

    def test_gate_contains_no_hardware_jobs(self):
        with patch.object(ci, "controller_step", return_value={"key": "release"}):
            gate, release = ci.gate_steps(BUILD)
        self.assertEqual(gate["blocked_state"], "running")
        self.assertNotIn("command", gate)
        self.assertEqual(release["depends_on"], gate["key"])

    def test_cpu_lookup_is_scoped_to_the_pr_and_rechecks_live_head(self):
        get_jobs = {"number": 19, "state": "passed", "commit": SHA, "source": "webhook", "pull_request": {"id": "536"}}
        completed = {
            "meta_data": {"vime-pr-base": "main", "vime-pr-fork": "user/vime"},
            "state": "passed",
            "blocked": False,
            "jobs": [{"step_key": k, "state": "passed", "exit_status": 0} for k in ci.CPU_KEYS],
        }
        env = {"VIME_CPU_READ_TOKEN": "fixture", "BUILDKITE_BRANCH": "user:main"}
        with patch.dict(os.environ, env):
            with patch.object(ci, "get_json", side_effect=[PR, [{**get_jobs, "pull_request": {"id": "1"}}]]):
                with self.assertRaises(ValueError):
                    ci.check_admission(BUILD, False)
            with patch.object(ci, "get_json", side_effect=[PR, [get_jobs], completed, {**PR, "labels": []}]):
                with self.assertRaises(ValueError):
                    ci.check_admission(BUILD, False)

    def test_cpu_build_from_a_different_base_cannot_authorize_a_release(self):
        listing = {"source": "webhook", "commit": SHA, "state": "passed", "pull_request": {"id": "536"}, "number": 1}
        details = {
            "state": "passed",
            "blocked": False,
            "meta_data": {"vime-pr-base": "ascend", "vime-pr-fork": "user/vime"},
            "jobs": [{"step_key": k, "state": "passed", "exit_status": 0} for k in ci.CPU_KEYS],
        }
        with patch.dict(os.environ, {"VIME_CPU_READ_TOKEN": "fixture", "BUILDKITE_BRANCH": "user:main"}):
            with patch.object(ci, "get_json", side_effect=[PR, [listing], details, PR]):
                with self.assertRaises(ValueError):
                    ci.check_admission(BUILD, False)

    def test_dynamic_suite_selection(self):
        self.assertEqual({s["key"] for s in ci.cpu_steps()}, ci.CPU_KEYS)
        jobs = ci.suite_steps(BUILD, ["short"])
        self.assertEqual(len(jobs), 2)
        self.assertTrue(all(SHA in j["command"] for j in jobs))
        with self.assertRaises(ValueError):
            ci.suite_steps(BUILD, ["unrecognized"])


if __name__ == "__main__":
    unittest.main()
