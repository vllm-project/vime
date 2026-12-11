# Copyright (c) 2026, vime contributors.
"""Early rejection of a DSpark checkpoint whose MLP width does not fit the model.

Without this check the mismatch surfaces inside the weight loader as
``start (0) + length (9728) exceeds dimension size (7168)``, long after argument
parsing and after engines have been started.
"""

import json
import struct

import pytest

from vime.speculative_training.dspark_geometry import (
    read_checkpoint_intermediate_size,
    resolve_intermediate_size,
    validate_checkpoint_intermediate_size,
)


def _write_safetensors(path, tensors):
    """Minimal safetensors file: 8-byte header length + JSON header + payload."""
    header = {
        name: {"dtype": "BF16", "shape": shape, "data_offsets": [0, 0]}
        for name, shape in tensors.items()
    }
    blob = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(blob)) + blob)
    return path


def test_resolve_prefers_explicit_value():
    assert resolve_intermediate_size(2560, 9728) == 9728


def test_resolve_rounds_auto_value_up_to_256():
    # 2560 * 2.75 = 7040 -> 7168, which is why the Qwen3-4B checkpoint needs 9728
    # to be passed explicitly.
    assert resolve_intermediate_size(2560, 0) == 7168


@pytest.mark.unit
def test_reads_width_from_gate_proj(tmp_path):
    ckpt = _write_safetensors(
        tmp_path / "model.safetensors", {"layers.0.mlp.gate_proj.weight": [9728, 2560]}
    )
    assert read_checkpoint_intermediate_size(ckpt) == 9728


@pytest.mark.unit
def test_reads_width_from_fused_gate_up(tmp_path):
    ckpt = _write_safetensors(
        tmp_path / "model.safetensors",
        {"layers.0.mlp.gate_up_proj.weight": [19456, 2560]},
    )
    assert read_checkpoint_intermediate_size(ckpt) == 9728


@pytest.mark.unit
def test_accepts_directory_and_missing_file(tmp_path):
    _write_safetensors(
        tmp_path / "model.safetensors", {"layers.0.mlp.up_proj.weight": [9728, 2560]}
    )
    assert read_checkpoint_intermediate_size(tmp_path) == 9728
    assert read_checkpoint_intermediate_size(tmp_path / "absent.safetensors") is None


@pytest.mark.unit
def test_rejects_checkpoint_that_does_not_match_auto_value(tmp_path):
    ckpt = _write_safetensors(
        tmp_path / "model.safetensors", {"layers.0.mlp.gate_proj.weight": [9728, 2560]}
    )

    with pytest.raises(ValueError) as exc:
        validate_checkpoint_intermediate_size(hidden_size=2560, requested=0, path=ckpt)

    message = str(exc.value)
    assert "7168" in message and "9728" in message
    assert "--dspark-intermediate-size 9728" in message


@pytest.mark.unit
def test_rejects_explicit_value_that_does_not_match(tmp_path):
    ckpt = _write_safetensors(
        tmp_path / "model.safetensors", {"layers.0.mlp.gate_proj.weight": [9728, 2560]}
    )

    with pytest.raises(ValueError):
        validate_checkpoint_intermediate_size(
            hidden_size=2560, requested=6912, path=ckpt
        )


@pytest.mark.unit
def test_accepts_matching_checkpoint_and_skips_unknown_inputs(tmp_path):
    ckpt = _write_safetensors(
        tmp_path / "model.safetensors", {"layers.0.mlp.gate_proj.weight": [9728, 2560]}
    )
    validate_checkpoint_intermediate_size(hidden_size=2560, requested=9728, path=ckpt)

    # Nothing to compare against: no path, unknown hidden size, or unreadable file.
    validate_checkpoint_intermediate_size(hidden_size=2560, requested=0, path=None)
    validate_checkpoint_intermediate_size(hidden_size=0, requested=0, path=ckpt)
    validate_checkpoint_intermediate_size(
        hidden_size=2560, requested=0, path=tmp_path / "absent.safetensors"
    )
