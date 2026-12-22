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
"""

from __future__ import annotations

import torch


def promote_trainable_to_fp32(model: torch.nn.Module) -> int:
    """Give every trainable parameter an FP32 master weight.

    Returns the number of parameters promoted.
    """

    promoted = 0
    for parameter in model.parameters():
        if parameter.requires_grad and parameter.dtype != torch.float32:
            parameter.data = parameter.data.float()
            promoted += 1
    return promoted
