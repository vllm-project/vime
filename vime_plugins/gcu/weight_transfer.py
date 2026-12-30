"""GCU's vLLM trainer init-info factory.

Named by ``GCUAccelerator.weight_transfer_init_info_qualname()`` and imported
only when a transfer is actually being set up, so neither selecting the
backend nor describing a transport pulls in torch_gcu or a vLLM GCU runtime.

It is a function rather than the init-info class itself because the class
lives behind vLLM's plugin loading, which a trainer process has not
necessarily done yet.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

# The collective used between a trainer and a rollout engine group. vLLM's
# weight transfer engines live beside the ipc/nccl ones, one module per
# backend, so the ECCL engine mirrors the NCCL engine. Upstream vLLM ships
# only ipc_engine / nccl_engine; the GCU distribution's vLLM package is what
# has to provide this module (the Ascend backend gets hccl_engine the same way
# from vllm_ascend). Named here, at the one call site, so a distribution that
# names it differently only has to change this pair.
_ECCL_ENGINE = "vllm.distributed.weight_transfer.eccl_engine"
_ECCL_INIT_INFO = "ECCLTrainerInitInfo"


def _load_vllm_gcu() -> None:
    from vime.utils.accelerator.gcu import bootstrap_torch_gcu
    bootstrap_torch_gcu()
    from vllm.plugins import load_general_plugins

    # Engine workers load general plugins during vLLM startup; a trainer
    # process never went through that path, so its GCU engines are not
    # registered yet.
    load_general_plugins()


def eccl_trainer_init_info(**kwargs: Any) -> Any:
    _load_vllm_gcu()
    engine = import_module(_ECCL_ENGINE)
    return getattr(engine, _ECCL_INIT_INFO)(**kwargs)
