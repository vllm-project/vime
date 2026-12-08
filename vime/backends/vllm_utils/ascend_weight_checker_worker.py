"""Ascend worker used by the VIME weight checker."""

import uuid
from functools import cached_property

from vllm.distributed.parallel_state import get_pcp_group, get_pp_group, get_tp_group
from vllm.model_executor.model_loader.weight_checksum import compute_tensor_digests, zero_weights
from vllm_ascend.worker.worker import NPUWorker

from vime.backends.vllm_utils.weight_checker import NATIVE_WORKER_ID_PREFIX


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
