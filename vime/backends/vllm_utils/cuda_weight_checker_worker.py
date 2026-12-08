"""CUDA worker that adds restart detection to vLLM's native checksum RPC."""

from functools import cached_property
from uuid import uuid4

from vllm.v1.worker.gpu_worker import Worker

from vime.backends.vllm_utils.weight_checker import NATIVE_WORKER_ID_PREFIX


class CudaWeightCheckerWorker(Worker):
    @cached_property
    def _vime_worker_id(self) -> str:
        return uuid4().hex

    def compute_weight_checksums(self) -> dict[str, str]:
        checksums = super().compute_weight_checksums()
        rank = self._weight_checksum_prefix().removesuffix(":")
        checksums[NATIVE_WORKER_ID_PREFIX + rank] = self._vime_worker_id
        return checksums
