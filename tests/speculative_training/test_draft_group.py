import logging
from argparse import Namespace

import pytest

from vime.speculative_training.draft_group import DraftTrainingLoop, ExternalDraftTrainGroup


class _RemoteMethod:
    def __init__(self, fn):
        self.fn = fn

    def remote(self, *args, **kwargs):
        return self.fn(*args, **kwargs)


class _Actor:
    def __init__(self, accepted=2, trained_version=0, published_version=-1, last_rollout=-1):
        self.calls = []
        self._accepted = accepted
        self.trained_version = trained_version
        self.published_version = published_version
        self.last_rollout = last_rollout
        self.get_external_draft_state = _RemoteMethod(self._state)
        self.set_external_draft_published_version = _RemoteMethod(self._set_published)
        self.get_external_draft_start_rollout = _RemoteMethod(lambda: self.last_rollout + 1)
        self.collect_external_draft_features = _RemoteMethod(self._collect)
        self.train_external_draft = _RemoteMethod(self._train)
        self.prepare_external_draft_publish_snapshot = _RemoteMethod(self._snapshot)
        self.save_external_draft = _RemoteMethod(lambda rollout_id: f"draft-{rollout_id}.pt")
        self.export_external_draft = _RemoteMethod(lambda rollout_id: f"draft-hf-{rollout_id}")

    def _collect(self, feature_refs, target_head, target_version, target_embedding=None):
        self.calls.append((feature_refs, target_head, target_version, target_embedding))
        return {"accepted": self._accepted, "received": 2, "queued": 2, "rejected_version_mismatch": 0}

    def _state(self):
        return {
            "trained_version": self.trained_version,
            "published_version": self.published_version,
            "last_trained_rollout": self.last_rollout,
        }

    def _set_published(self, draft_version):
        self.published_version = int(draft_version)
        self.calls.append(("set_published", int(draft_version)))

    @staticmethod
    def _train(rollout_id):
        return {"trained": 1, "draft_version": 1, "target_weight_version": "7", "rollout_id": rollout_id}

    @staticmethod
    def _snapshot():
        return {"named_tensors": [("weight", 1)]}


@pytest.mark.unit
def test_draft_group_delegates_to_actor_rank_zero(monkeypatch):
    import vime.speculative_training.draft_group as module

    monkeypatch.setattr(module.ray, "get", lambda value: value)
    monkeypatch.setattr(module.ray, "put", lambda value: ("object-ref", value))
    rank_zero = _Actor()
    unused_rank = _Actor()
    actor_group = Namespace(_actor_handlers=[rank_zero, unused_rank])
    group = ExternalDraftTrainGroup(Namespace(), actor_group)

    assert group.create() == [0]
    result = group.collect_actor_results(
        [
            {
                "target_weight_version": "7",
                "draft_features_ref": "features",
                "draft_target_lm_head_ref": "head",
                "draft_target_embedding_ref": "embed",
            }
        ]
    )
    assert result["placement"] == "actor_rank0"
    assert result["accepted"] == 2
    assert rank_zero.calls == [(["features"], "head", "7", "embed")]
    assert unused_rank.calls == []

    assert group.train_draft(3)["trained"] == 1
    snapshot_ref, version = group.prepare_publish_snapshot()
    assert snapshot_ref[0] == "object-ref"
    assert version == "1"
    assert group.save_draft(3) == ["draft-3.pt"]
    assert group.save_draft(4, export_hf=True) == ["draft-4.pt", "draft-hf-4"]


def _manifest():
    return {
        "target_weight_version": "7",
        "draft_features_ref": "features",
        "draft_target_lm_head_ref": "head",
    }


def _make_loop(monkeypatch, accepted=2, **arg_values):
    import vime.speculative_training.draft_group as module

    monkeypatch.setattr(module.ray, "get", lambda value: value)
    monkeypatch.setattr(module.ray, "put", lambda value: ("object-ref", value))
    args = Namespace(
        use_wandb=False,
        use_tensorboard=False,
        wandb_always_use_train_step=False,
        draft_train_interval=1,
        draft_publish_interval=1,
        draft_save_interval=None,
        draft_save_hf=None,
        num_rollout=3,
    )
    args.__dict__.update(arg_values)
    group = ExternalDraftTrainGroup(args, Namespace(_actor_handlers=[_Actor(accepted=accepted)]))
    return DraftTrainingLoop(args, group), group


@pytest.mark.unit
def test_draft_loop_sequences_stages_and_clears_pending(monkeypatch):
    draft_loop, group = _make_loop(monkeypatch)
    assert draft_loop.pending_snapshot is None
    draft_loop.collect(0, [_manifest()])
    assert draft_loop.should_train(0)
    draft_loop.train(0)
    assert draft_loop.should_publish(0)
    draft_loop.prepare_snapshot()
    snapshot_ref, version = draft_loop.pending_snapshot
    assert snapshot_ref[0] == "object-ref"
    assert version == "1"
    draft_loop.commit_publish(0)
    assert draft_loop.pending_snapshot is None
    assert group.last_published_draft_version == 1

    # Without a new training round the already-published version is not
    # re-published, even when the publish interval fires again.
    draft_loop.collect(1, [_manifest()])
    assert draft_loop.should_publish(1)
    draft_loop.prepare_snapshot()
    assert draft_loop.pending_snapshot is None


@pytest.mark.unit
def test_draft_loop_train_requires_fresh_collection(monkeypatch):
    draft_loop, _ = _make_loop(monkeypatch, accepted=0)
    draft_loop.collect(0, [_manifest()])
    # The train interval is due, but nothing was collected this rollout.
    assert not draft_loop.should_train(0)


@pytest.mark.unit
def test_draft_loop_save_schedule_matrix(monkeypatch):
    follows_actor, _ = _make_loop(monkeypatch, draft_save_interval=None, num_rollout=3)
    assert not follows_actor.should_save(0, actor_save_due=False)
    assert follows_actor.should_save(1, actor_save_due=True)
    # The final rollout always flushes a draft checkpoint.
    assert follows_actor.should_save(2, actor_save_due=False)

    explicit, _ = _make_loop(monkeypatch, draft_save_interval=2, num_rollout=10)
    # Every Actor checkpoint round carries a matching Draft checkpoint even
    # when the Draft's own interval would not fire on that round.
    assert explicit.should_save(0, actor_save_due=True)
    assert explicit.should_save(1, actor_save_due=False)
    assert not explicit.should_save(2, actor_save_due=False)
    assert explicit.should_save(9, actor_save_due=False)


@pytest.mark.unit
def test_draft_loop_save_covers_every_actor_save_round(monkeypatch):
    """Actor save interval 2 with Draft save interval 3 (rounds 0-11)."""
    loop, _ = _make_loop(monkeypatch, draft_save_interval=3, num_rollout=12)
    actor_save_rounds = {0, 2, 4, 6, 8, 10}
    # Every Actor checkpoint round saves the Draft, and the Draft interval
    # (rounds 2, 5, 8) plus the final round still add their own saves.
    saving_rounds = actor_save_rounds | {2, 5, 8, 11}
    for rollout_id in range(12):
        due = rollout_id in actor_save_rounds
        assert loop.should_save(rollout_id, actor_save_due=due) is (rollout_id in saving_rounds)


@pytest.mark.unit
def test_draft_loop_save_uses_export_flag(monkeypatch, caplog):
    plain, _ = _make_loop(monkeypatch)
    with caplog.at_level(logging.INFO):
        plain.save(2)
    assert "External Draft save completed: ['draft-2.pt']" in caplog.text

    exporting, _ = _make_loop(monkeypatch, draft_save_hf="/tmp/draft-{rollout_id}")
    with caplog.at_level(logging.INFO):
        exporting.save(2)
    assert "'draft-2.pt', 'draft-hf-2'" in caplog.text


@pytest.mark.unit
def test_draft_loop_log_contract(monkeypatch, caplog):
    # The NPU smoke post-run evidence check (tests/draft_update_checks.py)
    # greps these exact log wordings; keep them stable.
    draft_loop, _ = _make_loop(monkeypatch)
    with caplog.at_level(logging.INFO):
        draft_loop.collect(0, [_manifest()])
        draft_loop.train(0)
        draft_loop.save(2)
    assert "External Draft feature collection: " in caplog.text
    assert "External Draft training: " in caplog.text
    assert "External Draft save completed: " in caplog.text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))


@pytest.mark.unit
def test_create_restores_trained_but_unpublished_draft(monkeypatch):
    """A resumed run must still publish a draft that trained but never shipped.

    Regression for the resume path that initialised ``trained_draft_version``
    from the published counter, which silently dropped version 10.
    """

    import vime.speculative_training.draft_group as module

    monkeypatch.setattr(module.ray, "get", lambda value: value)
    monkeypatch.setattr(module.ray, "put", lambda value: ("object-ref", value))

    actor = _Actor(trained_version=10, published_version=9, last_rollout=4)
    group = ExternalDraftTrainGroup(Namespace(), Namespace(_actor_handlers=[actor, _Actor()]))

    assert group.create() == [5]
    assert group.trained_draft_version == 10
    assert group.last_published_draft_version == 9

    record = group.prepare_publish_snapshot()
    assert record is not None, "the unpublished trained version must still be publishable"
    _, version = record
    assert version == "10"


@pytest.mark.unit
def test_mark_published_persists_to_the_trainer(monkeypatch):
    """Publishing must wait for the trainer to record the version."""

    import vime.speculative_training.draft_group as module

    monkeypatch.setattr(module.ray, "get", lambda value: value)
    monkeypatch.setattr(module.ray, "put", lambda value: ("object-ref", value))

    actor = _Actor()
    group = ExternalDraftTrainGroup(Namespace(), Namespace(_actor_handlers=[actor, _Actor()]))
    group.create()

    group.mark_published("3")

    assert actor.published_version == 3
    assert group.last_published_draft_version == 3


@pytest.mark.unit
def test_no_publish_when_nothing_new_was_trained(monkeypatch):
    import vime.speculative_training.draft_group as module

    monkeypatch.setattr(module.ray, "get", lambda value: value)
    monkeypatch.setattr(module.ray, "put", lambda value: ("object-ref", value))

    actor = _Actor(trained_version=4, published_version=4, last_rollout=2)
    group = ExternalDraftTrainGroup(Namespace(), Namespace(_actor_handlers=[actor, _Actor()]))
    group.create()

    assert group.prepare_publish_snapshot() is None


@pytest.mark.unit
def test_resume_snapshot_forces_publish_before_first_rollout(monkeypatch):
    """A restart brings up a fresh engine, so the restored draft must be pushed
    again even though the version counters say it was already published."""

    import vime.speculative_training.draft_group as module

    monkeypatch.setattr(module.ray, "get", lambda value: value)
    monkeypatch.setattr(module.ray, "put", lambda value: ("object-ref", value))

    actor = _Actor(trained_version=10, published_version=10, last_rollout=49)
    group = ExternalDraftTrainGroup(Namespace(), Namespace(_actor_handlers=[actor, _Actor()]))
    loop = DraftTrainingLoop(Namespace(draft_save_hf=None), group)
    group.create()

    assert group.prepare_publish_snapshot() is None, "nothing new to publish in a steady state"

    loop.resume_snapshot()

    snapshot = loop.pending_snapshot
    assert snapshot is not None, "the restored draft must be re-published"
    _, version = snapshot
    assert version == "10"


@pytest.mark.unit
def test_resume_snapshot_is_noop_without_a_trained_draft(monkeypatch):
    import vime.speculative_training.draft_group as module

    monkeypatch.setattr(module.ray, "get", lambda value: value)
    monkeypatch.setattr(module.ray, "put", lambda value: ("object-ref", value))

    actor = _Actor(trained_version=0, published_version=-1, last_rollout=-1)
    group = ExternalDraftTrainGroup(Namespace(), Namespace(_actor_handlers=[actor, _Actor()]))
    loop = DraftTrainingLoop(Namespace(draft_save_hf=None), group)
    group.create()

    loop.resume_snapshot()
    assert loop.pending_snapshot is None
