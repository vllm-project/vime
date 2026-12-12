from __future__ import annotations

from typing import Any

import torch

from vime.platforms import current_platform

from ..feature_schema import DraftFeatureSample
from .common import collate_block_samples, compute_block_loss

__all__ = [
    "collate_dflash2_samples",
    "compute_dflash2_loss",
    "dflash2_trainer_kwargs",
]


def collate_dflash2_samples(
    samples: list[DraftFeatureSample],
    device: torch.device | str,
    *,
    block_size: int,
) -> dict[str, torch.Tensor]:
    return collate_block_samples(samples, device, block_size=block_size, algorithm="dflash2")


def dflash2_trainer_kwargs(model: torch.nn.Module, args: Any) -> dict[str, Any]:
    resolver = getattr(model, "get_trainer_kwargs", None)
    if not callable(resolver):
        raise TypeError("Speculators DFlash2 model must implement get_trainer_kwargs()")
    loss_implementation = "eager" if current_platform().is_npu else "fused"
    train_kwargs, _ = resolver(
        loss_fn=str(args.draft_dflash2_loss_fn),
        dflash_decay_gamma=float(args.draft_dflash2_decay_gamma),
        max_anchors=int(args.draft_dflash2_max_anchors),
        selector_loss_alpha=float(args.draft_dflash2_selector_loss_alpha),
        per_position_loss_weight=str(args.draft_dflash2_per_position_loss_weight),
        dpace_alpha=float(args.draft_dflash2_dpace_alpha),
        loss_implementation=loss_implementation,
    )
    if loss_implementation == "eager" and "tv_loss_fn" not in train_kwargs:
        raise RuntimeError(
            "Installed Speculators does not support explicit eager DFlash2 losses; "
            "rebuild the NPU image from docker/Dockerfile.npu."
        )
    return train_kwargs


compute_dflash2_loss = compute_block_loss
