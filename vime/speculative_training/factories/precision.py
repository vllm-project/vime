# Copyright (c) 2026, vime contributors.
"""Mixed-precision policy for trainable Draft parameters.

The Draft model is built in bfloat16 and its tensors are handed to AdamW. At the
default ``--draft-learning-rate 1e-5`` the optimizer step is one to two orders of
magnitude smaller than the bfloat16 representation grid at typical Draft weight
magnitudes, so writing the update straight back into a bf16 tensor rounds it away:
gradients look healthy, ``optimizer_steps`` advances, yet the parameters barely
move. Promoting the *trainable* parameters to FP32 keeps the update, while the
forward still runs under the trainer's bf16 autocast. Frozen tensors (shared
embeddings, the target-owned LM head) stay bf16 so they cost nothing extra.

This mirrors standard mixed-precision training (FP32 master weights + bf16
compute). It is a latent-correctness fix rather than a speed one: at a
30-optimizer-step budget the acceptance numbers are unchanged, but at larger
scale or larger learning rates a silently frozen Draft would corrupt the result.

Set ``VIME_FP32_MASTER=0`` to reproduce the pre-fix behaviour (pure bf16
parameters, bf16 write-back) for A/B experiments.
"""

from __future__ import annotations

import os

import torch


def fp32_master_enabled() -> bool:
    """Whether trainable Draft parameters keep FP32 master weights."""

    return os.environ.get("VIME_FP32_MASTER", "1") == "1"


def promote_trainable_to_fp32(model: torch.nn.Module) -> int:
    """Give every trainable parameter an FP32 master weight.

    Returns the number of parameters promoted, which makes the effect testable
    and observable in logs.
    """

    if not fp32_master_enabled():
        return 0

    promoted = 0
    for parameter in model.parameters():
        if parameter.requires_grad and parameter.dtype != torch.float32:
            parameter.data = parameter.data.float()
            promoted += 1
    return promoted
