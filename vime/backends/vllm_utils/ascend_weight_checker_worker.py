"""Ascend worker used by the VIME weight checker."""

import uuid
from functools import cached_property

from vllm.distributed.parallel_state import get_pcp_group, get_pp_group, get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.model_loader.weight_checksum import compute_tensor_digests, zero_weights
from vllm_ascend.worker.worker import NPUWorker

from vime.backends.speculative_training.publish_fingerprint import (
    ENGINE_FINGERPRINT_LOG_PREFIX,
    derived_buffer_state,
    empty_moments,
    engine_fingerprint,
)
from vime.backends.vllm_utils.weight_checker import NATIVE_WORKER_ID_PREFIX

logger = init_logger(__name__)


class AscendWeightCheckerWorker(NPUWorker):
    @cached_property
    def _vime_worker_id(self) -> str:
        return uuid.uuid4().hex

    def compute_weight_checksums(self) -> dict[str, str]:
        dp = self.parallel_config.data_parallel_index
        pp = get_pp_group().rank_in_group
        pcp = get_pcp_group().rank_in_group
        tp = get_tp_group().rank_in_group
        rank = f"dp{dp}:pp{pp}:pcp{pcp}:tp{tp}"
        digests = compute_tensor_digests(self.get_model())
        checksums = {f"{rank}:{name}": digest for name, digest in digests.items()}
        checksums[NATIVE_WORKER_ID_PREFIX + rank] = self._vime_worker_id
        return checksums

    def reset_weights(self) -> None:
        zero_weights(self.get_model())

    def _vime_draft_fingerprint(self, phase: str, *, seq: int | None = None):
        draft_model = self.get_draft_model()
        tp_group = get_tp_group()
        if draft_model is None:
            fingerprint = {"sharded": empty_moments(), "replicated": empty_moments()}
            derived = None
        else:
            fingerprint = engine_fingerprint(draft_model)
            derived = derived_buffer_state(draft_model)
        payload = {
            "seq": self._vime_draft_update_seq if seq is None else seq,
            "tp_rank": tp_group.rank_in_group,
            "tp_size": tp_group.world_size,
            "phase": phase,
            **fingerprint,
            "derived_consistent": None if derived is None else derived["consistent"],
            "derived_storage_stable": None,
        }
        pointers = None if derived is None else derived["pointers"]
        return payload, pointers

    def _start_weight_update(self, is_draft: bool = False) -> None:
        start_payload = None
        start_pointers = None
        next_seq = None
        if is_draft:
            next_seq = getattr(self, "_vime_draft_update_seq", 0) + 1
            # The base start_weight_update configures layerwise reloading,
            # which moves the Draft parameters to the meta device. Capture the
            # pre-update live weights and derived buffers before that happens.
            start_payload, start_pointers = self._vime_draft_fingerprint("start", seq=next_seq)
        super()._start_weight_update(is_draft=is_draft)
        self._vime_draft_update_active = bool(is_draft)
        if not is_draft:
            return
        self._vime_draft_update_seq = next_seq
        self._vime_draft_start_pointers = start_pointers
        logger.info(ENGINE_FINGERPRINT_LOG_PREFIX + "%s", start_payload)

    def finish_weight_update(self) -> None:
        is_draft = bool(getattr(self, "_vime_draft_update_active", False))
        try:
            super().finish_weight_update()
        finally:
            self._vime_draft_update_active = False
        if not is_draft:
            return
        payload, pointers = self._vime_draft_fingerprint("finish")
        start_pointers = getattr(self, "_vime_draft_start_pointers", None)
        payload["derived_storage_stable"] = (
            pointers is not None and start_pointers is not None and pointers == start_pointers
        )
        logger.info(ENGINE_FINGERPRINT_LOG_PREFIX + "%s", payload)
