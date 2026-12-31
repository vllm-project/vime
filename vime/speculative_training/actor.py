"""External Draft state and Ray methods hosted by the Megatron Actor."""

import logging
from dataclasses import dataclass

import ray
import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LocalDraftBatch:
    """Receipt for pre-update targets and rank-zero samples already staged locally."""

    rollout_id: int
    version: str
    received: int
    accepted: int


class ExternalDraftActorMixin:
    """All TP ranks join exports. Only global rank zero owns the Draft trainer."""

    def _init_external_draft(self, loaded_rollout_id):
        self._pending_external_draft_weights = None
        self._pending_external_draft_version = None
        self._draft_feature_payloads = []
        self._draft_feature_collection_ran = False
        self._draft_target_cache = {}
        self.external_draft_trainer = None
        if bool(getattr(self.args, "enable_external_draft_training", False)) and dist.get_rank() == 0:
            from vime.speculative_training.draft_trainer import ExternalDraftTrainer, restored_rollout_id_from_load

            logger.info("Initializing external Draft trainer on Actor rank 0 device")
            self.external_draft_trainer = ExternalDraftTrainer(
                self.args,
                distributed=False,
                restored_rollout_id=restored_rollout_id_from_load(self.args, loaded_rollout_id),
            )

    def _export_draft_targets(self):
        from .feature_collector import find_target_embedding_weight, find_target_output_weight

        version = str(self.weight_updater.weight_version)
        if version not in self._draft_target_cache:
            self._draft_target_cache.clear()
            self._draft_target_cache[version] = (
                self._export_vocab_weight(find_target_output_weight(self.model), "LM Head"),
                self._export_vocab_weight(find_target_embedding_weight(self.model), "embedding"),
            )
        return self._draft_target_cache[version]

    def _stage_local_draft_targets(self):
        from .feature_collector import find_target_embedding_weight, find_target_output_weight

        self._draft_target_cache.clear()
        version = str(self.weight_updater.weight_version)
        # All ranks join both TP gathers. Rank zero copies the pre-step values
        # directly into the trainer before the Actor optimizer can change them.
        head = self._gather_vocab_weight(find_target_output_weight(self.model), "LM Head")
        embedding = self._gather_vocab_weight(find_target_embedding_weight(self.model), "embedding")
        if dist.get_rank() == 0:
            trainer = self._require_external_draft_trainer()
            trainer.sync_target_lm_head(head, version)
            trainer.sync_target_embedding(embedding.to(dtype=torch.bfloat16), version)

    def _stage_local_draft_samples(self, rollout_id):
        trainer = self._require_external_draft_trainer()
        version = str(self.weight_updater.weight_version)
        if trainer.target_weight_version != version:
            raise RuntimeError("Stale local Draft supervision")
        accepted = trainer.collect(self._draft_feature_payloads, expected_version=version)
        return LocalDraftBatch(rollout_id, version, len(self._draft_feature_payloads), accepted)

    def _export_vocab_weight(self, weight, name):
        weight = self._gather_vocab_weight(weight, name)
        if weight is None:
            return None
        return ray.put(weight.to(device="cpu", dtype=torch.bfloat16).contiguous())

    def _gather_vocab_weight(self, weight, name):
        from megatron.core import mpu

        weight = weight.detach()
        tp_size = int(mpu.get_tensor_model_parallel_world_size())
        vocab = int(getattr(self.args, "vocab_size", 0) or getattr(self.args, "padded_vocab_size", 0) or 0)
        if tp_size > 1 and (vocab <= 0 or weight.size(0) < vocab):
            gathered = [torch.empty_like(weight) for _ in range(tp_size)]
            dist.all_gather(gathered, weight, group=mpu.get_tensor_model_parallel_group())
            weight = torch.cat(gathered, dim=0)
        if vocab > 0:
            if weight.size(0) < vocab:
                raise RuntimeError(f"Gathered Target {name} has {weight.size(0)} rows, expected at least {vocab}")
            weight = weight[:vocab]
        if dist.get_rank() != 0:
            return None
        return weight

    def set_external_draft_weights(self, weights, draft_version: str | None) -> None:
        """Stage a Draft publish snapshot for the next Target weight update."""
        self._pending_external_draft_weights = weights if dist.get_rank() == 0 else None
        self._pending_external_draft_version = None if draft_version is None else str(draft_version)

    def _require_external_draft_trainer(self):
        if dist.get_rank() != 0 or self.external_draft_trainer is None:
            raise RuntimeError("External Draft trainer is available only on Actor rank zero")
        return self.external_draft_trainer

    def set_external_draft_published_version(self, draft_version: int) -> None:
        """Record the draft version the serving engines confirmed."""
        trainer = self._require_external_draft_trainer()
        trainer.published_draft_version = int(draft_version)

    def get_external_draft_state(self) -> dict[str, int]:
        """Return every draft version counter so the driver can resume exactly."""
        trainer = self._require_external_draft_trainer()
        return {
            "trained_version": int(trainer.draft_version),
            "published_version": int(trainer.published_draft_version),
            "last_trained_rollout": int(trainer.last_trained_rollout),
        }

    def collect_external_draft_features(
        self, feature_refs, target_lm_head_ref, target_version: str, target_embedding_ref=None
    ):
        """Move all Actor feature manifests into the local rank-zero Draft queue."""
        trainer = self._require_external_draft_trainer()
        local = isinstance(target_lm_head_ref, LocalDraftBatch)
        if local:
            if target_lm_head_ref.version != target_version or trainer.target_weight_version != target_version:
                raise RuntimeError("Draft supervision version changed before publication")
        else:
            target_lm_head = (
                ray.get(target_lm_head_ref) if isinstance(target_lm_head_ref, ray.ObjectRef) else target_lm_head_ref
            )
            if target_lm_head is not None:
                trainer.sync_target_lm_head(target_lm_head, target_version)
            target_embedding = (
                ray.get(target_embedding_ref)
                if isinstance(target_embedding_ref, ray.ObjectRef)
                else target_embedding_ref
            )
            if target_embedding is not None:
                trainer.sync_target_embedding(target_embedding, target_version)
        refs = [value for value in feature_refs if isinstance(value, ray.ObjectRef)]
        fetched = iter(ray.get(refs) if refs else ())
        payloads = []
        for value in feature_refs:
            resolved = next(fetched) if isinstance(value, ray.ObjectRef) else value
            if resolved:
                payloads.extend(resolved)
        accepted = trainer.collect(payloads, expected_version=target_version) if payloads else 0
        if local:
            accepted += target_lm_head_ref.accepted
        return {
            "accepted": accepted,
            "received": len(payloads) + (target_lm_head_ref.received if local else 0),
            "queued": trainer.queue.count(target_version),
            "rejected_version_mismatch": trainer.queue.rejected_version_mismatch,
        }

    def train_external_draft(self, rollout_id: int):
        """Run the single-device Draft optimizer after all Actor ranks finish training."""
        return self._require_external_draft_trainer().train(rollout_id)

    def prepare_external_draft_publish_snapshot(self):
        """Export trained Draft tensors through Ray's object store."""
        snapshot = self._require_external_draft_trainer().prepare_publish_snapshot()
        return None if snapshot is None else ray.put(snapshot)

    def save_external_draft(self, rollout_id: int):
        """Checkpoint the Draft state owned by Actor rank zero."""
        return self._require_external_draft_trainer().save_checkpoint(rollout_id)

    def export_external_draft(self, rollout_id: int) -> str | None:
        """Export the Draft as a reloadable HuggingFace model directory."""
        return self._require_external_draft_trainer().export_hf_model(rollout_id)
