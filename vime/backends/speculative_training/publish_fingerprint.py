"""Content fingerprints proving published Draft weights reach the live engine.

The NPU smoke drivers check the weight-update HTTP session and the rollout
acceptance floor.  Neither proves that the engine's Draft model actually holds
the trained snapshot: a session can answer 200 while the old Draft weights
keep serving.  The trainer and the engine worker therefore compute the same
shard-order-invariant fingerprint over the published tensors:

* word count, sum of raw 16-bit words, and sum of their squares;
* TP-sharded linear weights are summed across ranks, replicated weights are
  compared on every rank.

vLLM's draft loaders fuse q/k/v into ``qkv_proj`` and gate/up into
``gate_up_proj``, and row/column parallel layers split their weights across
TP ranks.  Those transforms preserve the multiset of tensor words, which is
what these moments fingerprint.  The engine side is compared with the trainer
snapshot on every publish; ``derived_buffer_state`` additionally checks the
DFlash fused-KV derived buffers used by the forward path.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch

SNAPSHOT_FINGERPRINT_LOG_PREFIX = "External Draft publish fingerprint: "
ENGINE_FINGERPRINT_LOG_PREFIX = "External Draft engine fingerprint: "

# Snapshot tensors whose engine counterparts are TP-sharded by vLLM.
SHARDED_SNAPSHOT_SUFFIXES = (
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
)

# Engine-side counterparts after vLLM's q/k/v and gate/up fusion.
SHARDED_ENGINE_SUFFIXES = (
    ".self_attn.qkv_proj.weight",
    ".self_attn.o_proj.weight",
    ".mlp.gate_up_proj.weight",
    ".mlp.down_proj.weight",
)

# Target-owned or vLLM-only parameters that are intentionally not published.
ENGINE_EXCLUDED_PARTS = frozenset(
    {
        "embed_tokens",
        "lm_head",
        "mask_embedding",
        "draft_id_to_target_id",
        "t2d",
        "d2t",
        "verifier_lm_head",
        "verifier_norm",
    }
)

_FINGERPRINT_KEYS = ("count", "bit_sum", "bit_sq_sum")


def empty_moments() -> dict[str, int]:
    return {key: 0 for key in _FINGERPRINT_KEYS}


def _accumulate_moments(total: dict[str, int], tensor: torch.Tensor) -> None:
    """Add one tensor's raw-word moments to ``total``.

    Words are the tensor's raw 2-byte reinterpretation; the order in which
    tensors or TP shards contribute does not matter, so trainer snapshots and
    engine shards produce identical totals.
    """
    if tensor.element_size() % 2 != 0:
        raise TypeError(f"Fingerprint requires an even element size, got {tensor.dtype}")
    raw = tensor.detach().contiguous().view(torch.int16).reshape(-1)
    count = raw.numel()
    total["count"] += count
    if count == 0:
        return
    chunk_elements = 4 * 1024 * 1024
    for start in range(0, count, chunk_elements):
        chunk = raw[start : start + chunk_elements].to(torch.int64)
        bit_sum, bit_sq_sum = torch.stack((chunk.sum(), (chunk * chunk).sum())).tolist()
        total["bit_sum"] += int(bit_sum)
        total["bit_sq_sum"] += int(bit_sq_sum)


def snapshot_fingerprint(named_tensors: Iterable[tuple[str, torch.Tensor]]) -> dict[str, dict[str, int]]:
    """Fingerprint the trainer's full published snapshot."""
    sharded = empty_moments()
    replicated = empty_moments()
    for name, tensor in named_tensors:
        target = sharded if str(name).endswith(SHARDED_SNAPSHOT_SUFFIXES) else replicated
        _accumulate_moments(target, tensor)
    return {"sharded": sharded, "replicated": replicated}


def _is_engine_excluded(name: str) -> bool:
    return bool(set(name.split(".")) & ENGINE_EXCLUDED_PARTS)


def engine_fingerprint(draft_model: torch.nn.Module) -> dict[str, dict[str, int]]:
    """Fingerprint the engine Draft model's published parameters on one rank."""
    sharded = empty_moments()
    replicated = empty_moments()
    for name, parameter in draft_model.named_parameters():
        if _is_engine_excluded(name):
            continue
        if parameter.is_meta:
            raise ValueError(
                f"Engine draft parameter {name!r} is on the meta device; "
                "capture the fingerprint before layerwise weight reload"
            )
        target = sharded if name.endswith(SHARDED_ENGINE_SUFFIXES) else replicated
        _accumulate_moments(target, parameter)
    return {"sharded": sharded, "replicated": replicated}


def derived_buffer_state(draft_model: torch.nn.Module) -> dict[str, Any] | None:
    """Check DFlash fused-KV derived buffers against their source parameters.

    Returns ``{"consistent": bool, "pointers": {name: data_ptr}}`` for DFlash
    models, or ``None`` when the model has no such derived buffers.
    """
    model = getattr(draft_model, "model", draft_model)
    layers = getattr(model, "layers", None)
    if layers is None or not hasattr(model, "_fused_kv_weight"):
        return None
    attentions = [layer.self_attn for layer in layers]
    expected: dict[str, torch.Tensor] = {}
    fused = getattr(model, "_fused_kv_weight", None)
    if isinstance(fused, torch.Tensor):
        expected["_fused_kv_weight"] = torch.cat(
            [attention.qkv_proj.weight[attention.q_size :] for attention in attentions],
            dim=0,
        )
    k_norm_weights = getattr(model, "_k_norm_weights", None)
    if isinstance(k_norm_weights, torch.Tensor):
        expected["_k_norm_weights"] = torch.stack(
            [attention.k_norm.weight for attention in attentions],
            dim=0,
        ).contiguous()
    hidden_norm_weight = getattr(model, "_hidden_norm_weight", None)
    if isinstance(hidden_norm_weight, torch.Tensor):
        expected["_hidden_norm_weight"] = model.hidden_norm.weight

    consistent = all(torch.equal(getattr(model, name), tensor) for name, tensor in expected.items())
    pointers = {
        name: int(getattr(model, name).data_ptr())
        for name in ("_fused_kv_weight", "_k_norm_weights", "_hidden_norm_weight")
        if isinstance(getattr(model, name, None), torch.Tensor)
    }
    return {"consistent": bool(consistent), "pointers": pointers}
