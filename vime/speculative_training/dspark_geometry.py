# Copyright (c) 2026, vime contributors.
"""Geometry checks shared by DSpark argument validation and model construction.

Kept free of torch and megatron imports so it can be used during argument
validation and exercised by CPU unit tests.
"""

import json
import struct
from pathlib import Path


def resolve_intermediate_size(hidden_size: int, requested: int = 0) -> int:
    """MLP width the DSpark model builder will use.

    ``requested`` > 0 wins; otherwise it is derived from ``hidden_size * 2.75``
    rounded up to a multiple of 256 (10240 -> 9728 style padding), which is a
    guess: a pre-trained checkpoint usually carries a concrete value instead.
    """

    if requested and requested > 0:
        return int(requested)
    raw = int(hidden_size * 2.75)
    return ((raw + 255) // 256) * 256


def read_checkpoint_intermediate_size(path: str | Path) -> int | None:
    """Read the MLP width out of a DSpark safetensors checkpoint.

    Only the JSON header is parsed, so this costs a few kilobytes and needs no
    torch or GPU. Returns ``None`` when the value cannot be determined.
    """

    candidate = Path(path)
    if candidate.is_dir():
        candidate = candidate / "model.safetensors"
    if not candidate.is_file():
        return None
    try:
        with candidate.open("rb") as handle:
            header_len = struct.unpack("<Q", handle.read(8))[0]
            header = json.loads(handle.read(header_len))
    except Exception:
        return None
    for name, meta in header.items():
        if name == "__metadata__" or not isinstance(meta, dict):
            continue
        if name.endswith("mlp.gate_proj.weight") or name.endswith("mlp.up_proj.weight"):
            shape = meta.get("shape")
            if shape:
                return int(shape[0])
        if name.endswith("mlp.gate_up_proj.weight"):
            shape = meta.get("shape")
            if shape:
                return int(shape[0]) // 2
    return None


def validate_checkpoint_intermediate_size(
    *, hidden_size: int, requested: int, path: str | Path | None
) -> None:
    """Raise early when the checkpoint's MLP width does not match the model.

    Without this the mismatch surfaces much later, inside the weight loader, as
    ``start (0) + length (9728) exceeds dimension size (7168)``.
    """

    if not path or hidden_size <= 0:
        return
    checkpoint = read_checkpoint_intermediate_size(path)
    if checkpoint is None:
        return
    resolved = resolve_intermediate_size(hidden_size, requested)
    if resolved == checkpoint:
        return
    hint = (
        f"Pass --dspark-intermediate-size {checkpoint} to match the checkpoint."
        if not requested
        else f"Use --dspark-intermediate-size {checkpoint} or a checkpoint with {resolved}."
    )
    raise ValueError(
        f"--dspark-intermediate-size resolves to {resolved} for hidden_size={hidden_size}, "
        f"but the pre-trained DSpark checkpoint at {path} uses {checkpoint}. {hint}"
    )
