# Copyright (c) 2026, vime contributors.
"""Unit tests for the FP32 master-weight policy on trainable Draft parameters."""

import pytest
import torch

from vime.speculative_training.factories.precision import (
    fp32_master_enabled,
    promote_trainable_to_fp32,
)


def _model():
    model = torch.nn.Module()
    model.trainable = torch.nn.Parameter(
        torch.zeros(4, dtype=torch.bfloat16), requires_grad=True
    )
    model.frozen = torch.nn.Parameter(
        torch.zeros(4, dtype=torch.bfloat16), requires_grad=False
    )
    model.already_fp32 = torch.nn.Parameter(
        torch.zeros(4, dtype=torch.float32), requires_grad=True
    )
    return model


@pytest.mark.unit
def test_promote_keeps_trainable_updates_in_fp32(monkeypatch):
    monkeypatch.delenv("VIME_FP32_MASTER", raising=False)
    assert fp32_master_enabled()

    model = _model()
    promoted = promote_trainable_to_fp32(model)

    # Only the bf16 trainable tensor flips; the fp32 one and the frozen one do not.
    assert promoted == 1
    assert model.trainable.dtype == torch.float32
    assert model.already_fp32.dtype == torch.float32
    # Frozen tensors (shared embedding / target LM head) stay bf16: no extra cost.
    assert model.frozen.dtype == torch.bfloat16


@pytest.mark.unit
def test_promote_preserves_optimizer_update(monkeypatch):
    """A lr=1e-5-scale update must survive the write-back."""

    monkeypatch.delenv("VIME_FP32_MASTER", raising=False)
    model = _model()
    promote_trainable_to_fp32(model)

    with torch.no_grad():
        model.trainable += torch.full_like(model.trainable, 1e-5)

    # With bf16 write-back this delta (1e-5 against values ~O(1)) rounds to zero.
    assert model.trainable.dtype == torch.float32
    assert model.trainable.abs().max().item() == pytest.approx(1e-5, rel=1e-3)


@pytest.mark.unit
def test_escape_hatch_keeps_pre_fix_behaviour(monkeypatch):
    monkeypatch.setenv("VIME_FP32_MASTER", "0")
    assert not fp32_master_enabled()

    model = _model()
    assert promote_trainable_to_fp32(model) == 0
    assert model.trainable.dtype == torch.bfloat16
