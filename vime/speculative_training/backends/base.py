"""Algorithm hooks for :class:`ExternalDraftTrainer`.

The trainer owns the training lifecycle (optimizer, scheduler, gradient
clipping, distributed bookkeeping, checkpointing). Everything that differs
between draft algorithms is a plain function pointer collected here, so adding
DFlash later means exporting one more ``DraftAlgorithm`` instance instead of
editing the trainer's branches.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class DraftAlgorithm:
    """Function pointers for one draft algorithm.

    Every field is a callable the trainer invokes; nothing here holds state, so
    an instance is safe to build once at import time.
    """

    name: str
    """``--draft-algorithm`` value this instance implements."""

    train_kwargs: Callable[[torch.nn.Module, Any], dict[str, Any]]
    """Build the algorithm-specific kwargs handed to collate/loss."""

    collate: Callable[..., Any]
    """Turn queued samples into a model-ready batch."""

    compute_loss: Callable[[torch.nn.Module, Any, dict[str, Any]], tuple[torch.Tensor, dict[str, Any]]]
    """Return ``(loss, metrics)`` for one batch."""

    loss_metric_names: Callable[[dict[str, Any]], tuple[str, ...]] = lambda kwargs: ()
    """Extra per-loss-component metrics to average over the trigger."""

    rename_published_tensor: Callable[[str], str | None] | None = None
    """Map a training parameter name to its serving name, or ``None`` to drop it."""

    published_dtype: Callable[[str, torch.dtype], torch.dtype] | None = None
    """Override the publication dtype for a tensor name."""

    order_published_tensors: Callable[[list[tuple[str, torch.Tensor]]], list[tuple[str, torch.Tensor]]] | None = None
    """Reorder the publication payload before it is handed to the engine."""

    extra_published_params: tuple[str, ...] = ()
    """Parameters that are published even though they carry no gradient."""

    sync_lm_head_heads: tuple[str, ...] = ("lm_head", "verifier_lm_head")
    """Speculator heads that follow the Target LM Head for this algorithm."""

    supports_hf_export: bool = False
    """Whether ``--draft-save-hf`` can reload this algorithm's weights."""
