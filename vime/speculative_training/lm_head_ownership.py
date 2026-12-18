"""Decide whether the serving engine aliases the Draft LM head to the Target.

The serving stack VIME ships (vLLM Model Runner V2, CUDA and Ascend) calls
``_should_share()`` from the DSpark/DFlash draft loader: the Target head is
shared when the draft does not declare a head of its own, or when that head
equals the Target's.  That decision is made from the Draft weights at load
time, before the verifier-owned tensors are copied in.  VIME mirrors the same
policy from the Draft head captured before ``load_verifier_weights()``.

This mirrors one supported serving policy; it is not a general statement about
every engine.  A caller holding an explicit ownership decision (for example
one saved in the Draft checkpoint) keeps it instead of re-deriving it.
"""

from __future__ import annotations

import hashlib
from typing import Any

import torch


def tensor_digest(tensor: torch.Tensor) -> str:
    """SHA-256 over the tensor values as the engine compares them (bfloat16)."""
    flat = tensor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous().view(-1)
    values = flat.view(torch.int16)
    digest = hashlib.sha256()
    chunk = 1 << 20
    for start in range(0, values.numel(), chunk):
        digest.update(values[start : start + chunk].numpy().tobytes())
    return digest.hexdigest()


def capture_load_time_lm_head(model: Any, *, has_own_lm_head: bool | None = None) -> None:
    """Record the Draft LM head the serving engine will load.

    Call this before ``load_verifier_weights()`` overwrites ``lm_head`` with the
    verifier copy: the checkpoint head that ships with the draft is the one the
    serving loader compares against the Target.  A model can own an ``lm_head``
    parameter without its checkpoint providing the weight, in which case the
    engine has no head of its own to keep.
    """
    weight = getattr(getattr(model, "lm_head", None), "weight", None)
    if not torch.is_tensor(weight):
        model._vime_draft_has_own_lm_head = False
        model._vime_draft_lm_head_digest = None
        return
    own = torch.is_tensor(weight) if has_own_lm_head is None else bool(has_own_lm_head)
    model._vime_draft_has_own_lm_head = own
    model._vime_draft_lm_head_digest = tensor_digest(weight) if own else None


def checkpoint_has_lm_head(model_path: Any) -> bool | None:
    """Whether the Draft checkpoint itself provides ``lm_head.weight``.

    Reads only a safetensors header or shard index, never the tensor data.
    Returns ``None`` when the checkpoint layout is not recognised.
    """
    from pathlib import Path

    path = Path(str(model_path))
    if path.is_dir():
        index = path / "model.safetensors.index.json"
        if index.is_file():
            import json

            try:
                weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map", {})
            except (OSError, ValueError):
                return None
            return "lm_head.weight" in weight_map
        weights = path / "model.safetensors"
        if not weights.is_file():
            return None
    else:
        weights = path
    try:
        from safetensors import safe_open

        with safe_open(str(weights), framework="pt") as handle:
            return "lm_head.weight" in handle.keys()
    except Exception:  # noqa: BLE001 - best-effort checkpoint probe
        return None


def should_share_target_lm_head(
    *,
    has_own_lm_head: bool,
    draft_digest: str | None,
    target_digest: str | None,
    reduced_vocab: bool,
) -> bool:
    """Mirror the supported Model Runner V2 ``_should_share()`` policy."""
    if reduced_vocab:
        return False
    if not has_own_lm_head:
        return True
    if draft_digest is None or target_digest is None:
        return False
    return draft_digest == target_digest
