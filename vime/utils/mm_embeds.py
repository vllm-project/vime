"""Multimodal encoder embedding resolution from AuxOutput object stores.

Allows training consumers (e.g. ``Glm5NextModel``) to reuse precomputed vision
encoder embeddings published by vLLM ``AuxOutputConfig(enable_return_mm_embeds=True)``
and skip recomputing a frozen vision tower during Megatron forward passes.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterable, Sequence
from typing import Any

import torch

_STORE_LOCK = threading.Lock()
_PROCESS_STORES: dict[tuple[int, str, str], Any] = {}


def get_process_aux_object_store(
    object_store: str = "mooncake",
    extra_config: dict[str, Any] | None = None,
) -> Any:
    """Lazily connect one ``AuxObjectStore`` per ``(pid, store_name, extra_config)``."""
    try:
        from vime.utils.hidden_states import (
            get_process_aux_object_store as _shared_store,
        )

        return _shared_store(object_store, extra_config)
    except ImportError:
        pass

    from vllm.distributed.aux_output_connector.object_store import (
        create_aux_object_store,
    )

    cfg = dict(extra_config or {})
    cache_key = (os.getpid(), object_store, json.dumps(cfg, sort_keys=True))
    with _STORE_LOCK:
        store = _PROCESS_STORES.get(cache_key)
        if store is None:
            store = create_aux_object_store(object_store, cfg)
            _PROCESS_STORES[cache_key] = store
        return store


class _CachingAuxStoreProxy:
    """Legacy raw-bytes read-through cache proxy kept for backwards compatibility."""

    def __init__(self, store: Any, cache: dict[str, bytes] | None = None) -> None:
        self._store = store
        self._cache = cache

    def get(self, key: str) -> bytes | None:
        if self._cache is not None and (cached := self._cache.get(key)) is not None:
            return cached
        data = self._store.get(key)
        if data is not None and not key.endswith(".dropped") and self._cache is not None:
            self._cache[key] = data
        return data

    def get_batch(self, keys: list[str] | tuple[str, ...]) -> list[bytes | None]:
        out: list[bytes | None] = [None] * len(keys)
        missing_idx: list[int] = []
        missing_keys: list[str] = []
        for i, key in enumerate(keys):
            if self._cache is not None and (cached := self._cache.get(key)) is not None:
                out[i] = cached
            else:
                missing_idx.append(i)
                missing_keys.append(key)
        if not missing_keys:
            return out
        batch_fn = getattr(self._store, "get_batch", None)
        fetched = batch_fn(missing_keys) if callable(batch_fn) else [self._store.get(k) for k in missing_keys]
        for i, key, data in zip(missing_idx, missing_keys, fetched, strict=True):
            out[i] = data
            if data is not None and not key.endswith(".dropped") and self._cache is not None:
                self._cache[key] = data
        return out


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
    spans = [(str(entry[0]), int(entry[1]), int(entry[2])) for entry in aux_objects if is_mm_embeds_aux_key(str(entry[0]))]
    spans.sort(key=lambda item: (item[1], item[2]))
    return spans


def load_mm_embeds_from_aux_objects(
    aux_objects: Sequence[Sequence[Any] | tuple[str, int, int]] | None,
    *,
    store: Any | None = None,
    object_store: str = "mooncake",
    object_store_extra_config: dict[str, Any] | None = None,
    timeout_s: float = 600.0,
    object_cache: dict[str, bytes] | None = None,
    tensor_cache: dict[str, torch.Tensor] | None = None,
    concat_cache: dict[tuple[tuple[str, int, int], ...], torch.Tensor] | None = None,
) -> torch.Tensor | None:
    """Batch-fetch ``mm-*`` tensors referenced by ``aux_objects`` in prompt order.

    When ``tensor_cache`` / ``concat_cache`` are supplied across siblings in a
    rollout group, decoded read-only ``torch.Tensor`` references are shared
    directly with zero duplicate store fetches, zero duplicate safetensors/CRC
    decodes, and 1/N host memory footprint.
    """
    mm_spans = extract_mm_aux_objects(aux_objects)
    if not mm_spans:
        return None

    spans_sig = tuple(mm_spans)
    if concat_cache is not None and (cached_cat := concat_cache.get(spans_sig)) is not None:
        return cached_cat

    missing_keys: list[str] = []
    seen_missing: set[str] = set()
    for key, _, _ in mm_spans:
        if tensor_cache is not None and key in tensor_cache:
            continue
        if key not in seen_missing:
            seen_missing.add(key)
            missing_keys.append(key)

    fetched_map: dict[str, torch.Tensor] = {}
    if missing_keys:
        from vllm.distributed.aux_output_connector.object_store import (
            read_aux_mm_embeds_batch,
        )

        resolved_store = store if store is not None else get_process_aux_object_store(object_store, object_store_extra_config)
        proxy = _CachingAuxStoreProxy(resolved_store, object_cache) if object_cache is not None else resolved_store
        fetched_tensors = read_aux_mm_embeds_batch(proxy, missing_keys, timeout_s=timeout_s)
        for key, tensor in zip(missing_keys, fetched_tensors, strict=True):
            if tensor.ndim == 3:
                tensor = tensor.reshape(-1, tensor.shape[-1])
            fetched_map[key] = tensor
            if tensor_cache is not None:
                tensor_cache[key] = tensor

    parts: list[torch.Tensor] = []
    for key, start, end in mm_spans:
        tensor = tensor_cache[key] if (tensor_cache is not None and key in tensor_cache) else fetched_map[key]
        expected_rows = end - start
        if expected_rows > 0 and tensor.shape[0] != expected_rows:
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
    object_cache: dict[str, bytes] | None = None,
    tensor_cache: dict[str, torch.Tensor] | None = None,
    concat_cache: dict[tuple[tuple[str, int, int], ...], torch.Tensor] | None = None,
    drop_pixel_values: bool = True,
    drop_grid_thw: bool = False,
    fallback_on_error: bool = False,
    key: str = "mm_embeds",
) -> bool:
    """Resolve ``mm-*`` embeddings and attach them to ``sample.multimodal_train_inputs``.

    By default drops raw ``pixel_values`` (large) while preserving tiny
    ``image_grid_thw`` / ``video_grid_thw`` metadata (24 B/item) so mRoPE
    models such as ``Qwen3_5VLModel`` continue to build 3D position IDs.
    """
    try:
        mm_embeds = load_mm_embeds_from_aux_objects(
            aux_objects,
            store=store,
            object_store=object_store,
            object_store_extra_config=object_store_extra_config,
            timeout_s=timeout_s,
            object_cache=object_cache,
            tensor_cache=tensor_cache,
            concat_cache=concat_cache,
        )
    except Exception:
        existing = getattr(sample, "multimodal_train_inputs", None)
        has_fallback = isinstance(existing, dict) and (("pixel_values_videos" in existing) if key == "mm_embeds_videos" else ("pixel_values" in existing))
        if fallback_on_error and has_fallback:
            return False
        raise
    if mm_embeds is None:
        return False

    train_inputs = dict(sample.multimodal_train_inputs or {})
    train_inputs[key] = mm_embeds
    if drop_pixel_values:
        drop_keys: tuple[str, ...] = ("pixel_values_videos", "video_grid_thw") if (key == "mm_embeds_videos" and drop_grid_thw) else ("pixel_values_videos",) if key == "mm_embeds_videos" else ("pixel_values", "image_grid_thw") if drop_grid_thw else ("pixel_values",)
        for drop_key in drop_keys:
            train_inputs.pop(drop_key, None)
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
    """Scatter precomputed multimodal encoder embeddings into ``decoder_input``
    for any Context Parallelism topology and single- or multi-modality prompt.

    Supports both:
      - single modality (e.g. ``token_ids=image_token_id``), and
      - mixed image + video + audio prompts (e.g. ``token_ids=(image_id, video_id, audio_id)``)
        where ``mm_embeds`` holds all prompt-ordered ``mm-*`` embeddings concatenated
        along dim 0.

    Args:
        decoder_input: ``[S_local, 1, H]`` (``layout="sbh"``) or ``[1, S_local, H]``
            (``layout="bsh"``).
        input_ids: Local rank's token IDs ``[1, S_local]``.
        full_input_ids: Full packed sequence token IDs ``[1, S_full]``.
        token_ids: One placeholder token ID or a sequence of placeholder token IDs
            (``None`` entries ignored).
        mm_embeds: Precomputed ``[N_total, H]`` (or ``[B, N, H]`` or list of
            tensors) covering all matching placeholder positions in ``full_input_ids``.
        local_indices: Optional ``[S_local]`` global token indices into
            ``full_input_ids[0]`` (for non-contiguous CP such as Qwen3.5 zigzag CP).
            If ``None``, uses contiguous slice ``[local_start, local_start + S_local)``.
        local_start: Contiguous global start offset when ``local_indices`` is ``None``.
        layout: ``"sbh"`` (default, Megatron ``[S, B, H]``) or ``"bsh"`` (``[B, S, H]``).
    """
    features = torch.cat(list(mm_embeds), dim=0) if isinstance(mm_embeds, (list, tuple)) else mm_embeds
    if features.ndim == 3:
        features = features.reshape(-1, features.shape[-1])

    if isinstance(token_ids, int):
        valid_ids = (token_ids,)
    else:
        valid_ids = tuple(int(tid) for tid in token_ids if tid is not None)
    if not valid_ids:
        raise ValueError("inject_precomputed_mm_embeds requires at least one placeholder token_id")

    full_flat = full_input_ids[0]
    local_flat = input_ids[0]
    if len(valid_ids) == 1:
        tid = valid_ids[0]
        full_mask = full_flat == tid
        local_mask = local_flat == tid
    else:
        tid_tensor = torch.tensor(valid_ids, dtype=full_flat.dtype, device=full_flat.device)
        full_mask = torch.isin(full_flat, tid_tensor)
        local_mask = torch.isin(local_flat, tid_tensor)

    expected_tokens = int(full_mask.sum().item())
    if expected_tokens != features.shape[0]:
        raise ValueError(f"Multimodal token/features mismatch: {expected_tokens} placeholder tokens vs {features.shape[0]} precomputed features (token_ids={valid_ids})")

    feature_indices = full_mask.long().cumsum(0) - 1
    if local_indices is not None:
        local_feat_idx = feature_indices[local_indices][local_mask]
    else:
        local_feat_idx = feature_indices[local_start : local_start + local_flat.numel()][local_mask]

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
    keys: list[str] = []
    seen: set[str] = set()
    for aux_objects in aux_objects_list:
        for key, _, _ in extract_mm_aux_objects(aux_objects):
            if not include_shared_none and _is_shared_none_namespace_key(key):
                continue
            if key not in seen:
                seen.add(key)
                keys.append(key)
    if not keys:
        return 0
    resolved_store = store if store is not None else get_process_aux_object_store(object_store, object_store_extra_config)
    remove_fn = getattr(resolved_store, "remove", None)
    if callable(remove_fn):
        remove_fn(keys)
    else:
        for key in keys:
            resolved_store.delete(key)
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
    """Attach ``mm_embeds`` to every sample in a rollout *group* sharing decoded
    read-only ``torch.Tensor`` instances across siblings, then optionally
    release consumed group-scoped ``mm-*`` objects.

    When ``fallback_on_error=True`` and a sample still has raw ``pixel_values``
    available, a store/dropped-object error logs a warning and keeps the raw
    pixel inputs instead of crashing rollout.

    Returns ``(attached_samples, released_keys)``.
    """
    import logging

    logger = logging.getLogger(__name__)
    samples: list[Any] = []
    for item in group:
        if isinstance(item, list):
            samples.extend(item)
        else:
            samples.append(item)

    tensor_cache: dict[str, torch.Tensor] = {}
    concat_cache: dict[tuple[tuple[str, int, int], ...], torch.Tensor] = {}
    attached = 0
    group_aux: list[Any] = []
    try:
        for sample in samples:
            if hasattr(sample, "_defer_aux_mm_attach"):
                delattr(sample, "_defer_aux_mm_attach")
            meta = getattr(sample, "metadata", None)
            aux_objects = meta.get("aux_objects") if isinstance(meta, dict) else None
            if not aux_objects:
                continue
            group_aux.append(aux_objects)
            # Skip attaching to aborted/failed samples, but still track their aux_objects
            # so scoped mm-* objects do not leak on partial group aborts.
            status = getattr(sample, "status", None)
            if status is not None and getattr(status, "value", str(status)) in ("aborted", "failed"):
                continue
            train_inputs = getattr(sample, "multimodal_train_inputs", None)
            if isinstance(train_inputs, dict) and key in train_inputs:
                attached += 1
                continue
            try:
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
                    key=key,
                ):
                    attached += 1
            except Exception as exc:
                has_fallback_pixels = isinstance(train_inputs, dict) and (("pixel_values_videos" in train_inputs) if key == "mm_embeds_videos" else ("pixel_values" in train_inputs))
                if fallback_on_error and has_fallback_pixels:
                    logger.warning(
                        "Failed to load AuxOutput mm_embeds (%s); keeping raw pixel_values fallback.",
                        exc,
                    )
                    continue
                raise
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
