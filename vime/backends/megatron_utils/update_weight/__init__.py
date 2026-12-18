from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch

from vime.utils.weight_sync import validate_weight_transport


def create_weight_updater(
    args: Namespace,
    model: Sequence[torch.nn.Module],
    weights_getter: Callable[[], Mapping[str, torch.Tensor]],
    *,
    model_name: str,
    quantization_config: dict[str, Any] | None,
):
    """Select and construct the weight updater for the configured transport."""
    transport = validate_weight_transport(args)

    if transport == "sparse":
        if quantization_config is not None:
            raise NotImplementedError("Sparse transport requires unquantized rollout weights")
        from .update_weight_from_sparse import UpdateWeightFromSparse

        update_weight_cls = UpdateWeightFromSparse
    elif transport == "disk" and args.update_weight_mode == "delta":
        from .update_weight_from_disk_delta import UpdateWeightFromDiskDelta

        update_weight_cls = UpdateWeightFromDiskDelta
    elif transport == "disk":
        from .update_weight_from_disk import UpdateWeightFromDisk

        update_weight_cls = UpdateWeightFromDisk
    elif args.colocate:
        from .update_weight_from_tensor import UpdateWeightFromTensor

        update_weight_cls = UpdateWeightFromTensor
    else:
        assert (
            args.update_weight_mode == "full" and transport == "nccl"
        ), f"unsupported weight sync mode/transport: {args.update_weight_mode!r}/{transport!r}"
        from .update_weight_from_distributed import UpdateWeightFromDistributed

        update_weight_cls = UpdateWeightFromDistributed

    updater = update_weight_cls(
        args,
        model,
        weights_getter,
        model_name=model_name,
        quantization_config=quantization_config,
    )
    updater.weight_version = getattr(args, "update_weight_start_version", 0)
    return updater
