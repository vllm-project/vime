"""Draft stage timings are reported on the rollout that produced them."""

from argparse import Namespace

import pytest

import vime.speculative_training.draft_group as draft_group
from vime.speculative_training.draft_group import DraftTrainingLoop

_PERF_KEYS = {
    "perf/draft_collect_time",
    "perf/draft_train_time",
    "perf/draft_prepare_time",
    "perf/draft_save_time",
}


class _Clock:
    def __init__(self):
        self.value = 0.0

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += float(seconds)


def _duration(rollout_id, stage):
    # Distinguish every (rollout, stage) pair so a metric from another round
    # cannot accidentally satisfy the assertions.
    base = {"collect": 1.0, "train": 2.0, "prepare": 3.0, "save": 4.0}
    return base[stage] + float(rollout_id)


class _Group:
    def __init__(self, clock, resume_prepare_duration=100.0):
        self.clock = clock
        self.resume_prepare_duration = resume_prepare_duration
        self.current_rollout = 0
        self.published = []

    def collect_actor_results(self, actor_results):
        self.clock.advance(_duration(self.current_rollout, "collect"))
        return {
            "accepted": 2,
            "received": 2,
            "queued": 2,
            "rejected_version_mismatch": 0,
            "target_weight_version": "7",
        }

    def train_draft(self, rollout_id):
        self.clock.advance(_duration(rollout_id, "train"))
        return {
            "trained": 1,
            "draft_version": rollout_id + 1,
            "target_weight_version": "7",
            "rollout_id": rollout_id,
        }

    def prepare_publish_snapshot(self, *, force=False):
        # The forced prepare is the resume restore path; give it a duration
        # that would be obvious if it leaked into the first rollout's metric.
        self.clock.advance(self.resume_prepare_duration if force else _duration(self.current_rollout, "prepare"))
        return ("snapshot", str(self.current_rollout + 1))

    def mark_published(self, version):
        self.published.append(version)

    def save_draft(self, rollout_id, export_hf=False):
        self.clock.advance(_duration(rollout_id, "save"))
        return [f"draft-{rollout_id}.pt"]

    def release(self):
        pass


class _ActorModel:
    def __init__(self):
        self.attached = []
        self.updates = 0

    def set_external_draft_weights(self, weights, version):
        self.attached.append((weights, version))

    def update_weights(self):
        self.updates += 1
        return True


def _args(**overrides):
    args = Namespace(
        draft_save_hf=None,
        draft_train_interval=1,
        draft_publish_interval=1,
        draft_save_interval=None,
        num_rollout=3,
        use_wandb=False,
        use_tensorboard=False,
        wandb_always_use_train_step=False,
    )
    args.__dict__.update(overrides)
    return args


def _manifest():
    return {
        "target_weight_version": "7",
        "draft_features_ref": "features",
        "draft_target_lm_head_ref": "head",
    }


def _make_loop(args, *, resume_prepare_duration=100.0):
    clock = _Clock()
    group = _Group(clock, resume_prepare_duration)
    loop = DraftTrainingLoop(args, group)
    loop._now = clock
    return loop, group


def _run_rollout(loop, group, actor, rollout_id, *, actor_save_due=False):
    """The train.py lifecycle for one rollout, without Actor/Ray compute."""
    group.current_rollout = rollout_id
    loop.collect(rollout_id, [_manifest()])
    if loop.should_train(rollout_id):
        loop.train(rollout_id)
    if loop.should_publish(rollout_id):
        loop.prepare_snapshot()
    if loop.should_save(rollout_id, actor_save_due):
        loop.save(rollout_id)
    loop.attach(actor)
    published = actor.update_weights()
    if published:
        loop.commit_publish(rollout_id)
    loop.report(rollout_id)


def _capture_log(monkeypatch):
    submissions = []
    monkeypatch.setattr(draft_group, "log", lambda args, metrics, step_key: submissions.append(dict(metrics)))
    return submissions


def _perf_reports(submissions):
    return [metrics for metrics in submissions if "perf/draft_train_time" in metrics]


@pytest.mark.unit
def test_three_rollouts_report_each_stage_on_its_own_rollout(monkeypatch):
    submissions = _capture_log(monkeypatch)
    loop, group = _make_loop(_args())
    actor = _ActorModel()

    for rollout_id in range(3):
        _run_rollout(loop, group, actor, rollout_id, actor_save_due=True)

    reports = _perf_reports(submissions)
    assert len(reports) == 3
    for rollout_id, report in enumerate(reports):
        # Rollout N's values are on N, including the final rollout: no metric is
        # deferred to a later rollout line.
        assert report["rollout/step"] == rollout_id
        assert set(report) == _PERF_KEYS | {"rollout/step"}
        for stage, metric in draft_group._DRAFT_STAGE_METRICS.items():
            assert report[metric] == pytest.approx(_duration(rollout_id, stage))
            assert sum(1 for metrics in submissions if metric in metrics) == 3

    # Publication time is reported by the Actor's update_weights timer.
    assert all("perf/weight_publish_time" not in metrics for metrics in submissions)
    # Existing per-stage result metrics are also emitted once per rollout.
    for metric in ("draft/collect_accepted", "draft/train_trained", "draft/publish_published"):
        assert sum(1 for metrics in submissions if metric in metrics) == 3


@pytest.mark.unit
def test_interval_skipped_stages_report_zero_and_do_not_carry_over(monkeypatch):
    submissions = _capture_log(monkeypatch)
    loop, group = _make_loop(_args(draft_train_interval=2, draft_publish_interval=2, num_rollout=3))
    actor = _ActorModel()

    # train/publish are due on rollout 1 only; save follows the Actor save on
    # rollout 1 and is forced on the final rollout.
    for rollout_id, actor_save_due in enumerate((False, True, False)):
        _run_rollout(loop, group, actor, rollout_id, actor_save_due=actor_save_due)

    reports = {metrics["rollout/step"]: metrics for metrics in _perf_reports(submissions)}
    assert reports[0]["perf/draft_collect_time"] == pytest.approx(_duration(0, "collect"))
    assert reports[0]["perf/draft_train_time"] == 0
    assert reports[0]["perf/draft_prepare_time"] == 0
    assert reports[0]["perf/draft_save_time"] == 0

    assert reports[1]["perf/draft_train_time"] == pytest.approx(_duration(1, "train"))
    assert reports[1]["perf/draft_prepare_time"] == pytest.approx(_duration(1, "prepare"))
    assert reports[1]["perf/draft_save_time"] == pytest.approx(_duration(1, "save"))

    # Rollout 2 skipped train/prepare: it must not repeat rollout 1's values.
    assert reports[2]["perf/draft_train_time"] == 0
    assert reports[2]["perf/draft_prepare_time"] == 0
    assert reports[2]["perf/draft_save_time"] == pytest.approx(_duration(2, "save"))


@pytest.mark.unit
def test_reporting_the_same_rollout_twice_submits_no_duplicate(monkeypatch):
    submissions = _capture_log(monkeypatch)
    loop, group = _make_loop(_args())
    actor = _ActorModel()

    _run_rollout(loop, group, actor, 0)
    assert len(_perf_reports(submissions)) == 1

    loop.report(0)
    assert len(_perf_reports(submissions)) == 1


@pytest.mark.unit
def test_resume_first_round_reports_only_its_own_stages(monkeypatch):
    submissions = _capture_log(monkeypatch)
    start_rollout_id = 5
    args = _args(num_rollout=8)
    loop, group = _make_loop(args, resume_prepare_duration=100.0)
    actor = _ActorModel()

    group.current_rollout = start_rollout_id
    loop.resume_snapshot()
    assert loop.pending_snapshot is not None
    # The startup weight push publishes the restored snapshot before any
    # rollout; the restore preparation itself is not charged to the rollout.
    loop.attach(actor)
    actor.update_weights()
    loop.commit_publish(start_rollout_id)
    assert loop.pending_snapshot is None
    assert _perf_reports(submissions) == []

    _run_rollout(loop, group, actor, start_rollout_id, actor_save_due=True)

    reports = _perf_reports(submissions)
    assert len(reports) == 1
    report = reports[0]
    # Attribution uses the resumed rollout id, not an assumed zero-based round.
    assert report["rollout/step"] == start_rollout_id
    assert report["perf/draft_prepare_time"] == pytest.approx(_duration(start_rollout_id, "prepare"))
    assert report["perf/draft_collect_time"] == pytest.approx(_duration(start_rollout_id, "collect"))
    assert report["perf/draft_train_time"] == pytest.approx(_duration(start_rollout_id, "train"))
    assert report["perf/draft_save_time"] == pytest.approx(_duration(start_rollout_id, "save"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
