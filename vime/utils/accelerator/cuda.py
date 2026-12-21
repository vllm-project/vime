"""CUDA/ROCm accelerator implementation."""

from __future__ import annotations

from typing import Any

import torch

from .base import WeightCheckerWorkerMixin
from .torch_accelerator import TorchAccelerator

_WEIGHT_CHECKER_WORKER = "CudaWeightCheckerWorker"


def __getattr__(name: str) -> type:
    """Load the native Worker when vLLM resolves the configured class name."""
    if name != _WEIGHT_CHECKER_WORKER:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from vllm.v1.worker.gpu_worker import Worker

    checker = type(name, (WeightCheckerWorkerMixin, Worker), {"__module__": __name__})
    return globals().setdefault(name, checker)


class CUDAAccelerator(TorchAccelerator):
    name = "cuda"
    weight_checker_worker = f"{__name__}.{_WEIGHT_CHECKER_WORKER}" if torch.version.hip is None else None
    device_type = "cuda"
    communication_backend_name = "nccl"

    def _module(self) -> Any:
        return torch.cuda

    def is_available(self) -> bool:
        return bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)

    def attach_oom_observer(self, callback) -> bool:
        attach = getattr(torch._C, "_cuda_attach_out_of_memory_observer", None)
        if attach is None:
            return False
        attach(callback)
        return True

    def supports(self, capability: str) -> bool:
        if capability == "nvml_affinity":
            return torch.version.hip is None
        if capability == "bf16":
            checker = getattr(torch.cuda, "is_bf16_supported", None)
            return bool(checker and checker())
        if capability in {"cuda_int4_extension", "vllm_fp8_utils", "strict_fp32_logits", "triton_kernels"}:
            return True
        if capability == "requires_cpu_initialization":
            return torch.version.hip is not None
        return super().supports(capability)

    @classmethod
    def weight_transfer_backend(cls, transport: str) -> str:
        if transport == "sparse":
            return "sparse_nccl"
        return super().weight_transfer_backend(transport)

    @classmethod
    def weight_transfer_init_info_qualname(cls, transport: str) -> str:
        if transport == "sparse":
            return "vllm.distributed.weight_transfer.sparse_nccl_engine.SparseNCCLTrainerInitInfo"
        return super().weight_transfer_init_info_qualname(transport)
