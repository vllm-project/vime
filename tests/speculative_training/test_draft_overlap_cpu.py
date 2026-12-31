"""Exercise publication ordering using a CPU stand-in for the accelerator stream."""

import unittest
from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from vime.speculative_training import overlap
from vime.speculative_training.actor import LocalDraftBatch
from vime.speculative_training.draft_group import DraftTrainingLoop


class TestOverlap(unittest.TestCase):
    def _replace(self, name):
        replacement = patch.object(overlap, name)
        self.addCleanup(replacement.stop)
        return replacement.start()

    def setUp(self):
        self.stream = Mock()
        self.acc = self._replace("accelerator")
        self.acc.device.return_value = "cpu"
        self.acc.new_stream.return_value = self.stream
        self.acc.stream.return_value = nullcontext()
        self.dist = self._replace("dist")
        self.dist.get_rank.return_value = 0
        self.actor = SimpleNamespace(collect_external_draft_features=lambda *args: {"accepted": 1})
        receipt = LocalDraftBatch(7, "4", 1, 1)
        self.job = overlap.DraftJob(self.actor, 7, ([], receipt, "4", None))
        self.trainer = self.actor.external_draft_trainer = SimpleNamespace(
            world_size=1,
            device="cpu",
            draft_version=3,
            published_draft_version=2,
            train=lambda r: {"trained": 1, "draft_version": 3},
            prepare_publish_snapshot=lambda *, device: {
                "draft_version": "3",
                "trained_against_target_version": "4",
                "named_tensors": [("x", 1)],
            },
        )

    def test_overlap_and_join(self):
        target, draft = Event(), Event()

        def train(r):
            draft.set()
            self.assertTrue(target.wait(2))
            return {"trained": 1}

        def send():
            target.set()
            self.assertTrue(draft.wait(2))

        self.trainer.train = train
        snapshot, version = self.job.run(send, None, 4)
        self.assertEqual(snapshot["draft_version"], version)
        self.assertEqual(version, "3")
        self.stream.wait_event.assert_called_once_with(self.acc.current_stream().record_event.return_value)
        self.stream.synchronize.assert_called_once()
        self.trainer.prepare_publish_snapshot = Mock()
        with self.assertRaisesRegex(RuntimeError, "Stale Draft features"):
            self.job.run(lambda: None, None, 5)
        self.trainer.prepare_publish_snapshot.assert_not_called()

    def test_invalid_snapshot_aborts_after_target(self):
        self.trainer.prepare_publish_snapshot = lambda **kwargs: None
        target = Event()
        with self.assertRaisesRegex(RuntimeError, "mismatched"):
            self.job.run(target.set, None, 4)
        self.assertTrue(target.is_set())

    def test_reject_stale_snapshot(self):
        self.trainer.prepare_publish_snapshot = lambda **kw: {
            "draft_version": "3",
            "trained_against_target_version": "2",
            "named_tensors": [("x", 1)],
        }
        with self.assertRaisesRegex(RuntimeError, "Actor version"):
            self.job.run(lambda: None, None, 4)

    def test_no_new_version(self):
        self.actor.collect_external_draft_features = lambda *args: {"accepted": 0}
        self.trainer.published_draft_version = 3
        self.assertEqual(self.job.run(lambda: None, None, 4), (None, None))
        self.assertNotIn("train", self.job.report["seconds"])

    def test_unpublished_version_survives_empty_collection(self):
        self.actor.collect_external_draft_features = lambda *args: {"accepted": 0}
        self.assertEqual(self.job.run(lambda: None, None, 4)[1], "3")

    def test_setup_failure_does_not_skip_target_collective(self):
        def fail(*args):
            raise ValueError("setup")

        self.job._start = fail
        target = Event()
        with self.assertRaisesRegex(RuntimeError, "setup"):
            self.job.run(target.set, None, 4)
        self.assertTrue(target.is_set())

    def test_peer_joins_target_and_receives_version_only(self):
        self.dist.get_rank.return_value = 1

        def receive(packet, **kwargs):
            packet[0] = "3"

        self.dist.broadcast_object_list.side_effect = receive
        send = Mock()
        self.assertEqual(self.job.run(send, None, 4), (None, "3"))
        send.assert_called_once()
        self.acc.new_stream.assert_not_called()


def test_overlap_eligibility(monkeypatch):
    args = SimpleNamespace(
        draft_save_hf=None,
        offload_train=False,
        draft_save_interval=5,
        num_rollout=8,
        draft_collect_interval=1,
        draft_train_interval=1,
        draft_publish_interval=2,
    )
    loop = DraftTrainingLoop(args, None)
    monkeypatch.delenv("VIME_DRAFT_OVERLAP", raising=False)
    assert not loop.can_overlap(1, False)
    monkeypatch.setenv("VIME_DRAFT_OVERLAP", "1")
    assert loop.can_overlap(1, False)
    assert not loop.can_overlap(0, False)
    assert not loop.can_overlap(1, True)
    assert not loop.can_overlap(7, False)
    args.offload_train = True
    assert not loop.can_overlap(1, False)
