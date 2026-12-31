from __future__ import annotations

import logging
import os
import time
from argparse import Namespace
from contextlib import contextmanager

import ray

from vime.observability.logging_utils import log
from vime.observability.metric_utils import compute_rollout_step
from vime.speculative_training.config import should_run_draft_interval

logger = logging.getLogger(__name__)


def _log_draft_result(args, rollout_id, prefix, result):
    if not isinstance(result, dict):
        return
    metrics = {
        f"draft/{prefix}_{key}": value
        for key, value in result.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }
    if not metrics:
        return
    metrics["rollout/step"] = compute_rollout_step(args, rollout_id)
    log(args, metrics, step_key="rollout/step")


# Driver wall-clock metrics for the Draft stages ("prepare" is the publish
# snapshot preparation). Each value is reported on the rollout whose Actor step
# produced the features that drove the stage.
_DRAFT_STAGE_METRICS = {
    "collect": "perf/draft_collect_time",
    "train": "perf/draft_train_time",
    "prepare": "perf/draft_prepare_time",
    "save": "perf/draft_save_time",
}


def create_draft_model(args, actor_model):
    if not bool(getattr(args, "enable_external_draft_training", False)):
        return None
    draft_model = ExternalDraftTrainGroup(args, actor_model)
    draft_start = draft_model.create()
    actor_start = int(getattr(args, "start_rollout_id", 0) or 0)
    if draft_start not in {0, actor_start}:
        raise RuntimeError(
            "Draft checkpoint does not align with the Actor checkpoint: "
            f"draft next rollout={draft_start}, actor next rollout={actor_start}"
        )
    return draft_model


class ExternalDraftTrainGroup:
    """Draft control plane backed by Actor rank zero.

    Draft optimization follows the Actor step and uses the same
    device already owned by Actor rank zero.  This wrapper intentionally keeps
    the driver-facing API used by ``train.py`` while avoiding another Ray actor
    and another placement group.
    """

    def __init__(self, _args, actor_group) -> None:
        if not actor_group._actor_handlers:
            raise RuntimeError("Actor-colocated Draft training requires an initialized Actor group")
        self._draft_actor = actor_group._actor_handlers[0]
        self.last_train_result = None
        # Highest draft version the trainer has actually produced. Publishing is
        # driven by this pair, so a round whose training was skipped must not
        # throw away an older version that was never published.
        self.trained_draft_version = -1
        self.last_published_draft_version = -1

    def create(self) -> int:
        """Return checkpoint state from the Draft trainer embedded in Actor rank zero."""
        # Resume from the trainer's own counters: taking only the published
        # version would forget a trained-but-unpublished draft and the next
        # publish cycle would silently skip it.
        state = ray.get(self._draft_actor.get_external_draft_state.remote())
        self.trained_draft_version = int(state["trained_version"])
        self.last_published_draft_version = int(state["published_version"])
        return int(state["last_trained_rollout"]) + 1

    def release(self) -> None:
        """The Draft trainer has the same lifetime as its owning Actor worker."""
        return None

    @staticmethod
    def collection_inputs(actor_results):
        results = [value for value in actor_results if isinstance(value, dict)]
        if not results:
            return None
        versions = {str(value["target_weight_version"]) for value in results}
        if len(versions) != 1:
            raise RuntimeError(f"Actor Draft feature versions diverged: {sorted(versions)}")
        target_version = versions.pop()
        feature_refs = [
            value["draft_features_ref"] for value in results if value.get("draft_features_ref") is not None
        ]
        head_refs = [
            value["draft_target_lm_head_ref"] for value in results if value.get("draft_target_lm_head_ref") is not None
        ]
        embedding_refs = [
            value["draft_target_embedding_ref"]
            for value in results
            if value.get("draft_target_embedding_ref") is not None
        ]
        if not head_refs:
            raise RuntimeError("No Actor rank exported the Target LM Head for Draft supervision")
        return feature_refs, head_refs[0], target_version, embedding_refs[0] if embedding_refs else None

    def collect_actor_results(self, actor_results) -> dict[str, int | str]:
        inputs = self.collection_inputs(actor_results)
        if inputs is None:
            return {"accepted": 0, "received": 0, "reason": "no_actor_feature_manifests"}
        worker_result = ray.get(self._draft_actor.collect_external_draft_features.remote(*inputs))
        target_version = inputs[2]
        return {
            "accepted": int(worker_result.get("accepted", 0)),
            "received": int(worker_result.get("received", 0)),
            "queued": int(worker_result.get("queued", 0)),
            "rejected_version_mismatch": int(worker_result.get("rejected_version_mismatch", 0)),
            "target_weight_version": target_version,
            "placement": "actor_rank0",
        }

    def train_draft(self, rollout_id: int):
        self.last_train_result = ray.get(self._draft_actor.train_external_draft.remote(rollout_id))
        if isinstance(self.last_train_result, dict) and int(self.last_train_result.get("trained", 0)):
            self.trained_draft_version = max(self.trained_draft_version, int(self.last_train_result["draft_version"]))
        return self.last_train_result

    def prepare_publish_snapshot(self, *, force: bool = False):
        # Version-driven: a round that trained nothing still has to publish an
        # older, never-published version.
        if self.trained_draft_version <= 0:
            return None
        if not force and self.trained_draft_version <= self.last_published_draft_version:
            return None
        candidate_version = self.trained_draft_version
        snapshot = ray.get(self._draft_actor.prepare_external_draft_publish_snapshot.remote())
        if snapshot is None:
            return None
        snapshot_ref = snapshot if isinstance(snapshot, ray.ObjectRef) else ray.put(snapshot)
        return snapshot_ref, str(candidate_version)

    def mark_published(self, draft_version: str) -> None:
        draft_version = int(draft_version)
        if draft_version < self.last_published_draft_version:
            raise RuntimeError(
                f"Draft publish version regressed: {draft_version} < {self.last_published_draft_version}"
            )
        # Persist before recording locally: a failed RPC must not leave the
        # driver believing the trainer knows about a version it does not.
        ray.get(self._draft_actor.set_external_draft_published_version.remote(draft_version))
        self.last_published_draft_version = draft_version

    def save_draft(self, rollout_id: int, export_hf: bool = False) -> list[str]:
        saved_paths = [ray.get(self._draft_actor.save_external_draft.remote(rollout_id))]
        if export_hf:
            saved_paths.append(ray.get(self._draft_actor.export_external_draft.remote(rollout_id)))
        return [result for result in saved_paths if result is not None]


class DraftTrainingLoop:
    """Driver-side schedule policy for the external Draft stages.

    ``train.py`` keeps only the stage sequence -- collect -> train -> prepare ->
    save -> attach -- and the two interleavings that are training-loop
    knowledge: the publish snapshot is attached before ``update_weights`` and
    publication is committed immediately after it.  Interval decisions, the
    save-cadence fallback to the Actor schedule, publish-snapshot bookkeeping,
    and stage timing all live here, so Draft saving/publication policy changes
    do not touch the shared training loop.
    """

    def __init__(self, args: Namespace, group: ExternalDraftTrainGroup) -> None:
        self._args = args
        self._group = group
        self._collected_this_rollout = False
        self._pending_snapshot: tuple[object, str] | None = None
        # Wall-clock seconds per Draft stage, reset by ``report``.
        self._stage_seconds: dict[str, float] = {}
        self._reported_rollout_id: int | None = None
        if args.draft_save_hf:
            logger.info(
                "External DSpark export enabled: template=%s, interval=%s. Artifacts are written on "
                "Actor rank zero; use a shared path when Ray workers run on multiple hosts.",
                args.draft_save_hf,
                args.draft_save_interval,
            )

    def _now(self) -> float:
        return time.perf_counter()

    @contextmanager
    def _time_stage(self, stage: str):
        """Time one Draft stage on the driver.

        The stages run after ``actor_model.async_train`` has returned, so these
        are wall-clock durations that include Ray RPC latency and do not
        overlap with Actor compute.  No accelerator synchronization is added
        here; awaiting the RPC already orders the work.  Weight publication is
        deliberately not timed: the Actor's ``update_weights`` timer already
        covers it.
        """
        start = self._now()
        try:
            yield
        finally:
            self._stage_seconds[stage] = self._stage_seconds.get(stage, 0.0) + self._now() - start

    def collect(self, rollout_id: int, actor_train_results) -> None:
        with self._time_stage("collect"):
            collect_result = self._group.collect_actor_results(actor_train_results)
            self._collected_this_rollout = int(collect_result.get("accepted", 0)) > 0
            if self._collected_this_rollout:
                logger.info("External Draft feature collection: %s", collect_result)
                _log_draft_result(self._args, rollout_id, "collect", collect_result)

    def should_train(self, rollout_id: int) -> bool:
        return self._collected_this_rollout and should_run_draft_interval(rollout_id, self._args.draft_train_interval)

    def train(self, rollout_id: int) -> None:
        with self._time_stage("train"):
            draft_train_result = self._group.train_draft(rollout_id)
            logger.info("External Draft training: %s", draft_train_result)
            _log_draft_result(self._args, rollout_id, "train", draft_train_result)

    def should_publish(self, rollout_id: int) -> bool:
        return should_run_draft_interval(rollout_id, self._args.draft_publish_interval)

    def can_overlap(self, rollout_id: int, actor_save_due: bool) -> bool:
        """Save rounds need a completed Draft checkpoint before the Actor commits."""
        return (
            os.getenv("VIME_DRAFT_OVERLAP") == "1"
            and not self._args.offload_train
            and not getattr(self._args, "debug_train_only", False)
            and not self.should_save(rollout_id, actor_save_due)
            and self.pending_snapshot is None
            and should_run_draft_interval(rollout_id, self._args.draft_collect_interval)
            and should_run_draft_interval(rollout_id, self._args.draft_train_interval)
            and self.should_publish(rollout_id)
        )

    def publish_overlapped(self, actors, rollout_id, results):
        inputs = self._group.collection_inputs(results)
        if inputs is None:
            raise RuntimeError("Missing Actor manifests on Draft overlap round")
        report = actors.publish_with_draft(rollout_id, inputs)
        self._stage_seconds.update(report["seconds"])
        for stage in ("collect", "train"):
            _log_draft_result(self._args, rollout_id, stage, report[stage])
        version = report["version"]
        if version is not None:
            self._group.trained_draft_version = int(version)
            self._group.last_train_result = report["train"]
            # The updater already consumed the local snapshot. Only commit
            # bookkeeping remains; never attach a second copy to the next round.
            self._pending_snapshot = (None, version)

    def prepare_snapshot(self) -> None:
        with self._time_stage("prepare"):
            prepared_snapshot = self._group.prepare_publish_snapshot()
            if prepared_snapshot is not None:
                self._pending_snapshot = prepared_snapshot

    def resume_snapshot(self) -> None:
        """Stage the restored draft so the first rollout does not serve V0.

        A restart brings up a fresh vLLM that only has the initial draft
        checkpoint, while the trainer resumes at the last saved version. The
        startup weight push must therefore re-publish even when the version
        numbers say everything was already published.  This restore preparation
        happens before any rollout exists, so it is startup work and is not
        charged to the first rollout's stage timing.
        """

        prepared_snapshot = self._group.prepare_publish_snapshot(force=True)
        if prepared_snapshot is not None:
            self._pending_snapshot = prepared_snapshot
            logger.info(
                "Restored Draft version %s will be re-published before the first rollout", prepared_snapshot[1]
            )

    def should_save(self, rollout_id: int, actor_save_due: bool) -> bool:
        # Every recoverable Actor checkpoint needs a Draft checkpoint for the
        # same round, so an Actor save round always saves the Draft even when
        # the Draft's own save interval would not fire on that round. The
        # Draft interval can add extra Draft-only saves, and the last rollout
        # is always flushed.
        return (
            actor_save_due
            or should_run_draft_interval(rollout_id, self._args.draft_save_interval)
            or rollout_id == self._args.num_rollout - 1
        )

    def save(self, rollout_id: int) -> None:
        with self._time_stage("save"):
            draft_save_results = self._group.save_draft(
                rollout_id,
                export_hf=bool(self._args.draft_save_hf),
            )
            logger.info("External Draft save completed: %s", draft_save_results)

    @property
    def pending_snapshot(self) -> tuple[object, str] | None:
        return self._pending_snapshot

    def attach(self, actor_model) -> None:
        """Stage the pending publication snapshot on the Actor before update_weights."""
        if self._pending_snapshot is not None:
            actor_model.set_external_draft_weights(*self._pending_snapshot)

    def report(self, rollout_id: int) -> None:
        """Report this rollout's stage timing once, on the rollout's own step.

        The metric is emitted immediately, so the last rollout does not depend
        on a later rollout line and no value survives into the next round.  A
        stage skipped by its interval reports 0.0 seconds instead of keeping an
        older value.
        """
        if rollout_id == self._reported_rollout_id:
            return
        metrics = {metric: self._stage_seconds.get(stage, 0.0) for stage, metric in _DRAFT_STAGE_METRICS.items()}
        logger.info(f"perf {rollout_id}: {metrics}")
        metrics["rollout/step"] = compute_rollout_step(self._args, rollout_id)
        log(self._args, metrics, step_key="rollout/step")
        self._stage_seconds.clear()
        self._collected_this_rollout = False
        self._reported_rollout_id = rollout_id

    def commit_publish(self, rollout_id: int) -> None:
        # A fresh run never stages a snapshot (nothing was trained yet), so the
        # startup path reaches this with nothing to commit.
        if self._pending_snapshot is None:
            return
        snapshot_ref, draft_snapshot_version = self._pending_snapshot
        self._group.mark_published(draft_snapshot_version)
        _log_draft_result(
            self._args,
            rollout_id,
            "publish",
            {"published": 1, "draft_version": int(draft_snapshot_version)},
        )
        self._pending_snapshot = None

    def release(self) -> None:
        self._group.release()
