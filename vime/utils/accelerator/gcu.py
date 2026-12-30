"""Enflame GCU accelerator implementation.

``torch_gcu`` exposes Enflame GCU devices through the ``torch.cuda``
namespace, so this backend subclasses :class:`CUDAAccelerator` and overrides
only what differs from an NVIDIA host:

* collectives run over ECCL instead of NCCL;
* devices are selected through ``TOPS_VISIBLE_DEVICES``, not
  ``CUDA_VISIBLE_DEVICES``;
* NVML based affinity and the CUDA-only optional kernels are unavailable.

Importing this module never imports ``torch_gcu``. The runtime is attached by
:func:`bootstrap_torch_gcu`, called only once a GCU device has been probed or
the backend has been requested explicitly, so a CUDA host without GCU cards
keeps selecting the CUDA backend.
"""

from __future__ import annotations

import importlib
import os
from glob import glob

import torch

from .cuda import CUDAAccelerator

_RUNTIME_MODULE = "torch_gcu"

_RUNTIME_IMPORTED = False
_RUNTIME_CHECKED = False

# CUDA-only optional capabilities that the GCU software stack does not provide.
_UNSUPPORTED_CAPABILITIES = frozenset(
    {"cuda_int4_extension", "vllm_fp8_utils", "strict_fp32_logits", "triton_kernels"}
)


def has_visible_device() -> bool:
    """Whether an Enflame GCU device is actually exposed to this process.

    Checked before anything would import ``torch_gcu``: the runtime is
    installed image-wide on a GCU host, so availability alone would offer this
    backend on a node that has the packages but no cards.
    """
    if os.environ.get("TOPS_VISIBLE_DEVICES", "all").strip() in {"", "-1"}:
        return False
    return bool(glob("/dev/gcu[0-9]*"))


def _is_gcu_device(index: int = 0) -> bool:
    """Detect GCU hardware from device properties instead of package names."""
    try:
        properties = torch.cuda.get_device_properties(index)
    except (RuntimeError, AssertionError, ValueError):
        return False
    if getattr(properties, "sip_count", None) is not None:
        return True
    return "GCU" in str(getattr(properties, "name", "")).upper()


def _attach_gcu_devices() -> None:
    """Attach GCU devices to ``torch.cuda`` when the runtime requires it.

    Recent ``torch_gcu`` releases no longer patch ``torch.cuda`` on import:
    the namespace stays empty until ``torch_gcu.transfer_to_gcu.init()``
    runs. Releases that patch on import are left alone, so the call is made
    only while no device is visible yet.
    """
    try:
        if torch.cuda.device_count() > 0:
            return
    except (RuntimeError, AssertionError):
        pass
    try:
        transfer = importlib.import_module(f"{_RUNTIME_MODULE}.transfer_to_gcu")
    except ModuleNotFoundError as exc:
        if exc.name == f"{_RUNTIME_MODULE}.transfer_to_gcu":
            return
        raise
    init = getattr(transfer, "init", None)
    if callable(init):
        try:
            init()
        except Exception as exc:
            raise RuntimeError(f"torch_gcu.transfer_to_gcu.init() failed: {exc}") from exc


def _import_torch_gcu() -> bool:
    try:
        importlib.import_module(_RUNTIME_MODULE)
    except ModuleNotFoundError as exc:
        if exc.name == _RUNTIME_MODULE:
            return False
        raise RuntimeError(f"torch_gcu failed because dependency {exc.name!r} is missing") from exc
    except Exception as exc:
        raise RuntimeError(f"torch_gcu initialization failed: {exc}") from exc
    _attach_gcu_devices()
    return True


def bootstrap_torch_gcu() -> bool:
    """Import the GCU runtime once, for an already chosen GCU backend."""
    global _RUNTIME_IMPORTED, _RUNTIME_CHECKED
    if _RUNTIME_IMPORTED:
        return True
    if _RUNTIME_CHECKED:
        return False
    _RUNTIME_CHECKED = True
    _RUNTIME_IMPORTED = _import_torch_gcu()
    return _RUNTIME_IMPORTED


def is_gcu_available() -> bool:
    """Whether this process sees a usable GCU device.

    Pure probe, like the NPU backend's: importing ``torch_gcu`` is the
    bootstrap's job, so selection can ask this without loading the vendor
    runtime.
    """
    if not has_visible_device():
        return False
    try:
        if not (torch.cuda.is_available() and torch.cuda.device_count() > 0):
            return False
    except (RuntimeError, AssertionError):
        return False
    return _is_gcu_device(0)


class GCUAccelerator(CUDAAccelerator):
    """Enflame GCU backend, sharing the CUDA device namespace."""

    name = "gcu"
    device_type = "cuda"
    communication_backend_name = "eccl"

    @property
    def visible_devices_env(self) -> str:
        # torch_gcu reads the Enflame visibility variable; CUDA_VISIBLE_DEVICES
        # has no effect on which GCU cards a process sees.
        return "TOPS_VISIBLE_DEVICES"

    @classmethod
    def device_env_qualname(cls) -> str:
        return "vime_plugins.gcu.device_env"

    # Vime's weight-transfer seams are independent of communication_backend_name:
    # base.py answers {"ipc": "ipc", "distributed": "nccl"} there, so a GCU job
    # would hand "nccl" to a serving engine that only speaks ECCL. The ipc value
    # stays "ipc": it is the local handoff between colocated processes, which
    # needs no collective, and torch_gcu shares the torch.cuda device namespace
    # the CUDA backend already uses for it.
    @classmethod
    def weight_transfer_backend(cls, transport: str) -> str:
        names = {"ipc": "ipc", "distributed": "eccl"}
        if transport not in names:
            raise ValueError(f"Unknown weight transport: {transport!r}")
        return names[transport]

    @classmethod
    def weight_transfer_init_info_qualname(cls, transport: str) -> str:
        names = {
            "ipc": "vllm.distributed.weight_transfer.ipc_engine.IPCTrainerInitInfo",
            "distributed": "vime_plugins.gcu.weight_transfer.eccl_trainer_init_info",
        }
        if transport not in names:
            raise ValueError(f"Unknown weight transport: {transport!r}")
        return names[transport]

    def is_available(self) -> bool:
        return is_gcu_available()

    def post_import_torch(self) -> None:
        bootstrap_torch_gcu()

    def supports(self, capability: str) -> bool:
        # No NVML on GCU, and the CUDA-only optional kernels are not provided
        # by the GCU stack. Everything else keeps the CUDAAccelerator answer,
        # which reads bf16 and the CUDA-only capabilities off torch.cuda.
        if capability == "nvml_affinity" or capability in _UNSUPPORTED_CAPABILITIES:
            return False
        return super().supports(capability)
