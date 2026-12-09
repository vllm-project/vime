"""Multimodal encoder embedding resolution from AuxOutput object stores.

Allows training consumers (e.g. ``Glm5NextModel``, ``Qwen3_5VLModel``) to reuse
precomputed vision embeddings published by vLLM ``AuxOutputConfig(enable_return_mm_embeds=True)``
and skip recomputing a frozen vision tower during Megatron forward passes.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Iterable, Sequence
from typing import Any

import torch

logger = logging.getLogger(__name__)
_STORE_LOCK = threading.Lock()
_PROCESS_STORES: dict[tuple[int, str, str], Any] = {}


def get_process_aux_object_store(
    object_store: str = "mooncake",
    extra_config: dict[str, Any] | None = None,
) -> Any:
    """Lazily connect one ``AuxObjectStore`` per ``(pid, store_name, extra_config)``."""
    try:
        from vime.utils.hidden_states import get_process_aux_object_store as _shared_store

        return _shared_store(object_store, extra_config)
    except ImportError:
        pass

    from vllm.distributed.aux_output_connector.object_store import create_aux_object_store

    cfg = dict(extra_config or {})
    cache_key = (os.getpid(), object_store, json.dumps(cfg, sort_keys=True))
    with _STORE_LOCK:
        if (store := _PROCESS_STORES.get(cache_key)) is None:
            store = _PROCESS_STORES[cache_key] = create_aux_object_store(object_store, cfg)
        return store


def is_mm_embeds_aux_key(key: str) -> bool:
    """Return True iff *key* names a multimodal encoder-embedding AuxOutput object."""
    return str(key).rsplit("/", 1)[-1].startswith("mm-")


def _is_shared_none_namespace_key(key: str) -> bool:
    parts = str(key).split("/")
    return len(parts) >= 3 and parts[-2] == "@none"


def extract_mm_aux_objects(
    aux_objects: Sequence[Sequence[Any] | tuple[str, int, int]] | None,
) -> list[tuple[str, int, int]]:
    """Filter ``aux_objects`` to ``mm-*`` spans ordered by prompt offset."""
    if not aux_objects:
        return []
    spans = [(str(e[0]), int(e[1]), int(e[2])) for e in aux_objects if is_mm_embeds_aux_key(str(e[0]))]
    spans.sort(key=lambda item: (item[1], item[2]))
    return spans


def load_mm_embeds_from_aux_objects(
    aux_objects: Sequence[Sequence[Any] | tuple[str, int, int]] | None,
    *,
    store: Any | None = None,
    object_store: str = "mooncake",
    object_store_extra_config: dict[str, Any] | None = None,
    timeout_s: float = 600.0,
    tensor_cache: dict[str, torch.Tensor] | None = None,
    concat_cache: dict[tuple[tuple[str, int, int], ...], torch.Tensor] | None = None,
) -> torch.Tensor | None:
    """Batch-fetch ``mm-*`` tensors in prompt order, sharing decoded read-only
    tensors across rollout siblings when ``tensor_cache`` / ``concat_cache`` are given."""
    mm_spans = extract_mm_aux_objects(aux_objects)
    if not mm_spans:
        return None
    spans_sig = tuple(mm_spans)
    if concat_cache is not None and (cached_cat := concat_cache.get(spans_sig)) is not None:
        return cached_cat

    missing_keys = list(dict.fromkeys(k for k, _, _ in mm_spans if tensor_cache is None or k not in tensor_cache))
    fetched_map: dict[str, torch.Tensor] = {}
    if missing_keys:
        from vllm.distributed.aux_output_connector.object_store import read_aux_mm_embeds_batch

        resolved = store if store is not None else get_process_aux_object_store(object_store, object_store_extra_config)
        for key, tensor in zip(missing_keys, read_aux_mm_embeds_batch(resolved, missing_keys, timeout_s=timeout_s), strict=True):
            if tensor.ndim == 3:
                tensor = tensor.reshape(-1, tensor.shape[-1])
            fetched_map[key] = tensor
            if tensor_cache is not None:
                tensor_cache[key] = tensor

    parts: list[torch.Tensor] = []
    for key, start, end in mm_spans:
        tensor = tensor_cache[key] if (tensor_cache is not None and key in tensor_cache) else fetched_map[key]
        if (expected_rows := end - start) > 0 and tensor.shape[0] != expected_rows:
            raise ValueError(f"AuxOutput mm_embeds key {key!r} has {tensor.shape[0]} rows, expected {expected_rows} for span [{start}, {end})")
        parts.append(tensor)

    result = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
    if concat_cache is not None:
        concat_cache[spans_sig] = result
    return result


def attach_aux_mm_embeds(
    sample: Any,
    aux_objects: Sequence[Sequence[Any] | tuple[str, int, int]] | None,
    *,
    store: Any | None = None,
    object_store: str = "mooncake",
    object_store_extra_config: dict[str, Any] | None = None,
    timeout_s: float = 600.0,
    tensor_cache: dict[str, torch.Tensor] | None = None,
    concat_cache: dict[tuple[tuple[str, int, int], ...], torch.Tensor] | None = None,
    drop_pixel_values: bool = True,
    drop_grid_thw: bool = False,
    fallback_on_error: bool = False,
    key: str = "mm_embeds",
) -> bool:
    """Resolve ``mm-*`` embeddings and attach them to ``sample.multimodal_train_inputs``.

    Drops raw ``pixel_values`` by default while preserving ``*_grid_thw`` for mRoPE.
    """
    pixel_key = "pixel_values_videos" if key == "mm_embeds_videos" else "pixel_values"
    grid_key = "video_grid_thw" if key == "mm_embeds_videos" else "image_grid_thw"
    try:
        mm_embeds = load_mm_embeds_from_aux_objects(
            aux_objects,
            store=store,
            object_store=object_store,
            object_store_extra_config=object_store_extra_config,
            timeout_s=timeout_s,
            tensor_cache=tensor_cache,
            concat_cache=concat_cache,
        )
    except Exception:
        existing = getattr(sample, "multimodal_train_inputs", None)
        if fallback_on_error and isinstance(existing, dict) and pixel_key in existing:
            return False
        raise
    if mm_embeds is None:
        return False

    train_inputs = dict(sample.multimodal_train_inputs or {})
    train_inputs[key] = mm_embeds
    if drop_pixel_values:
        train_inputs.pop(pixel_key, None)
        if drop_grid_thw:
            train_inputs.pop(grid_key, None)
    sample.multimodal_train_inputs = train_inputs
    return True


def inject_precomputed_mm_embeds(
    decoder_input: torch.Tensor,
    input_ids: torch.Tensor,
    full_input_ids: torch.Tensor,
    *,
    token_ids: int | Sequence[int],
    mm_embeds: torch.Tensor | Sequence[torch.Tensor],
    local_indices: torch.Tensor | None = None,
    local_start: int = 0,
    layout: str = "sbh",
) -> torch.Tensor:
    """Scatter precomputed multimodal embeddings into ``decoder_input`` for any
    CP topology (contiguous or zigzag ``local_indices``) and single/mixed modalities."""
    features = torch.cat(list(mm_embeds), dim=0) if isinstance(mm_embeds, (list, tuple)) else mm_embeds
    if features.ndim == 3:
        features = features.reshape(-1, features.shape[-1])

    valid_ids = (token_ids,) if isinstance(token_ids, int) else tuple(int(t) for t in token_ids if t is not None)
    if not valid_ids:
        raise ValueError("inject_precomputed_mm_embeds requires at least one placeholder token_id")

    full_flat, local_flat = full_input_ids[0], input_ids[0]
    if len(valid_ids) == 1:
        full_mask, local_mask = full_flat == valid_ids[0], local_flat == valid_ids[0]
    else:
        tid_tensor = torch.tensor(valid_ids, dtype=full_flat.dtype, device=full_flat.device)
        full_mask, local_mask = torch.isin(full_flat, tid_tensor), torch.isin(local_flat, tid_tensor)

    if (expected_tokens := int(full_mask.sum().item())) != features.shape[0]:
        raise ValueError(f"Multimodal token/features mismatch: {expected_tokens} placeholder tokens vs {features.shape[0]} precomputed features (token_ids={valid_ids})")

    feature_indices = full_mask.long().cumsum(0) - 1
    local_feat_idx = (
        feature_indices[local_indices][local_mask]
        if local_indices is not None
        else feature_indices[local_start : local_start + local_flat.numel()][local_mask]
    )
    out = decoder_input.clone()
    if local_feat_idx.numel() > 0:
        selected = features[local_feat_idx.to(features.device)].to(device=out.device, dtype=out.dtype)
        if layout == "sbh":
            out[local_mask, 0] = selected
        elif layout == "bsh":
            out[0, local_mask] = selected
        else:
            raise ValueError(f"Unsupported decoder_input layout {layout!r}; expected 'sbh' or 'bsh'")
    return out


def release_aux_mm_objects(
    aux_objects_list: Iterable[Sequence[Sequence[Any] | tuple[str, int, int]] | None],
    *,
    store: Any | None = None,
    object_store: str = "mooncake",
    object_store_extra_config: dict[str, Any] | None = None,
    include_shared_none: bool = False,
) -> int:
    """Remove unique ``mm-*`` keys across *aux_objects_list* from the object store."""
    keys = list(
        dict.fromkeys(
            key
            for ao in aux_objects_list
            for key, _, _ in extract_mm_aux_objects(ao)
            if include_shared_none or not _is_shared_none_namespace_key(key)
        )
    )
    if not keys:
        return 0
    resolved = store if store is not None else get_process_aux_object_store(object_store, object_store_extra_config)
    if callable(remove_fn := getattr(resolved, "remove", None)):
        remove_fn(keys)
    else:
        for key in keys:
            resolved.delete(key)
    return len(keys)


def attach_and_release_group_mm_embeds(
    group: Sequence[Any],
    *,
    store: Any | None = None,
    object_store: str = "mooncake",
    object_store_extra_config: dict[str, Any] | None = None,
    timeout_s: float = 600.0,
    drop_pixel_values: bool = True,
    release_after_load: bool = True,
    include_shared_none: bool = False,
    fallback_on_error: bool = False,
    key: str = "mm_embeds",
) -> tuple[int, int]:
    """Attach shared read-only ``mm_embeds`` across a rollout group, then release
    group-scoped ``mm-*`` objects. Returns ``(attached_samples, released_keys)``."""
    samples = [s for item in group for s in (item if isinstance(item, list) else (item,))]
    tensor_cache: dict[str, torch.Tensor] = {}
    concat_cache: dict[tuple[tuple[str, int, int], ...], torch.Tensor] = {}
    attached = 0
    group_aux: list[Any] = []
    try:
        for sample in samples:
            if hasattr(sample, "_defer_aux_mm_attach"):
                delattr(sample, "_defer_aux_mm_attach")
            meta = getattr(sample, "metadata", None)
            if not (aux_objects := meta.get("aux_objects") if isinstance(meta, dict) else None):
                continue
            group_aux.append(aux_objects)
            status = getattr(sample, "status", None)
            if status is not None and getattr(status, "value", str(status)) in ("aborted", "failed"):
                continue
            train_inputs = getattr(sample, "multimodal_train_inputs", None)
            if isinstance(train_inputs, dict) and key in train_inputs:
                attached += 1
                continue
            if attach_aux_mm_embeds(
                sample,
                aux_objects,
                store=store,
                object_store=object_store,
                object_store_extra_config=object_store_extra_config,
                timeout_s=timeout_s,
                tensor_cache=tensor_cache,
                concat_cache=concat_cache,
                drop_pixel_values=drop_pixel_values,
                fallback_on_error=fallback_on_error,
                key=key,
            ):
                attached += 1
    finally:
        released = 0
        if release_after_load and group_aux:
            try:
                released = release_aux_mm_objects(
                    group_aux,
                    store=store,
                    object_store=object_store,
                    object_store_extra_config=object_store_extra_config,
                    include_shared_none=include_shared_none,
                )
            except Exception as exc:
                logger.warning("Failed to release AuxOutput mm-* objects: %s", exc)
    return attached, released
