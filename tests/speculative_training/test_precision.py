# Copyright (c) 2026, vime contributors.
"""Unit tests for the FP32 master-weight policy on trainable Draft parameters."""

import pytest
import torch

from vime.speculative_training.factories.precision import promote_trainable_to_fp32


def _model():
    model = torch.nn.Module()
    model.trainable = torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16), requires_grad=True)
    model.frozen = torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16), requires_grad=False)
    model.already_fp32 = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32), requires_grad=True)
    return model


@pytest.mark.unit
def test_promote_keeps_trainable_updates_in_fp32():
    model = _model()
    promoted = promote_trainable_to_fp32(model)

    # Only the bf16 trainable tensor flips; the fp32 one and the frozen one do not.
    assert promoted == 1
    assert model.trainable.dtype == torch.float32
    assert model.already_fp32.dtype == torch.float32
    # Frozen tensors (shared embedding / target LM head) stay bf16: no extra cost.
    assert model.frozen.dtype == torch.bfloat16


@pytest.mark.unit
def test_promote_preserves_optimizer_update():
    """A lr=1e-5-scale update must survive the write-back."""

    model = _model()
    promote_trainable_to_fp32(model)
    before = model.trainable.detach().clone()

    with torch.no_grad():
        model.trainable += torch.full_like(model.trainable, 1e-5)

    # With bf16 write-back this delta against an O(1) weight rounds to zero.
    # The tiny tolerance allows for the float32 rounding of 1e-5 at magnitude 1.
    delta = model.trainable.detach() - before
    torch.testing.assert_close(delta, torch.full_like(delta, 1e-5), rtol=2e-3, atol=0)


@pytest.mark.unit
def test_bf16_writeback_loses_small_update():
    model = _model()
    assert model.trainable.dtype == torch.bfloat16
    before = model.trainable.detach().clone()

    with torch.no_grad():
        model.trainable += torch.full_like(model.trainable, 1e-5)

    assert torch.equal(model.trainable, before)
