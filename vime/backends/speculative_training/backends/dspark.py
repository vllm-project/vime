from __future__ import annotations

from typing import Any

import torch

from vime.platforms import current_platform

from ..feature_schema import DraftFeatureSample
from .common import collate_block_samples, compute_block_loss, sync_speculator_lm_heads

__all__ = [
    "collate_dspark_samples",
    "compute_dspark_loss",
    "dspark_trainer_kwargs",
    "sync_speculator_lm_heads",
]


def collate_dspark_samples(
    samples: list[DraftFeatureSample],
    device: torch.device | str,
    *,
    block_size: int,
) -> dict[str, torch.Tensor]:
    return collate_block_samples(samples, device, block_size=block_size, algorithm="dspark")


def dspark_trainer_kwargs(model: torch.nn.Module, args: Any) -> dict[str, Any]:
    resolver = getattr(model, "get_trainer_kwargs", None)
    if not callable(resolver):
        raise TypeError("Speculators DSpark model must implement get_trainer_kwargs()")
    loss_implementation = "eager" if current_platform().is_npu else "fused"
    train_kwargs, _ = resolver(
        loss_fn=str(args.draft_dspark_loss_fn),
        dflash_decay_gamma=float(args.draft_dspark_decay_gamma),
        max_anchors=int(args.draft_dspark_max_anchors),
        confidence_head_alpha=float(args.draft_dspark_confidence_head_alpha),
        per_position_loss_weight=str(args.draft_dspark_per_position_loss_weight),
        dpace_alpha=float(args.draft_dspark_dpace_alpha),
        loss_implementation=loss_implementation,
    )
    if loss_implementation == "eager" and "tv_loss_fn" not in train_kwargs:
        raise RuntimeError(
            "Installed Speculators does not support explicit eager DSpark losses; "
            "rebuild the NPU image from docker/Dockerfile.npu."
        )
    return train_kwargs


compute_dspark_loss = compute_block_loss
