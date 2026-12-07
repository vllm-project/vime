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
    """Per-group read-through cache avoiding duplicate fetches of shared ``mm-*`` keys."""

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
    spans = [
        (str(entry[0]), int(entry[1]), int(entry[2]))
        for entry in aux_objects
        if is_mm_embeds_aux_key(str(entry[0]))
    ]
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
) -> torch.Tensor | None:
    """Batch-fetch ``mm-*`` tensors referenced by ``aux_objects`` in prompt order.

    Returns a contiguous ``[total_mm_tokens, hidden_size]`` CPU tensor, or
    ``None`` when ``aux_objects`` contains no ``mm-*`` entries.
    """
    mm_spans = extract_mm_aux_objects(aux_objects)
    if not mm_spans:
        return None

    from vllm.distributed.aux_output_connector.object_store import (
        read_aux_mm_embeds_batch,
    )

    resolved_store = (
        store
        if store is not None
        else get_process_aux_object_store(object_store, object_store_extra_config)
    )
    proxy = (
        _CachingAuxStoreProxy(resolved_store, object_cache)
        if object_cache is not None
        else resolved_store
    )
    keys = [key for key, _, _ in mm_spans]
    tensors = read_aux_mm_embeds_batch(proxy, keys, timeout_s=timeout_s)

    parts: list[torch.Tensor] = []
    for (key, start, end), tensor in zip(mm_spans, tensors, strict=True):
        if tensor.ndim == 3:
            tensor = tensor.reshape(-1, tensor.shape[-1])
        expected_rows = end - start
        if expected_rows > 0 and tensor.shape[0] != expected_rows:
            raise ValueError(
                f"AuxOutput mm_embeds key {key!r} has {tensor.shape[0]} rows, "
                f"expected {expected_rows} for span [{start}, {end})"
            )
        parts.append(tensor)
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)


def attach_aux_mm_embeds(
    sample: Any,
    aux_objects: Sequence[Sequence[Any] | tuple[str, int, int]] | None,
    *,
    store: Any | None = None,
    object_store: str = "mooncake",
    object_store_extra_config: dict[str, Any] | None = None,
    timeout_s: float = 600.0,
    object_cache: dict[str, bytes] | None = None,
    drop_pixel_values: bool = True,
    key: str = "mm_embeds",
) -> bool:
    """Resolve ``mm-*`` embeddings and attach them to ``sample.multimodal_train_inputs``.

    When ``drop_pixel_values`` is True (default), raw pixel tensors and grid
    metadata for the corresponding modality are removed so Megatron avoids
    transferring raw pixels to GPU and skips running the vision encoder.
    """
    mm_embeds = load_mm_embeds_from_aux_objects(
        aux_objects,
        store=store,
        object_store=object_store,
        object_store_extra_config=object_store_extra_config,
        timeout_s=timeout_s,
        object_cache=object_cache,
    )
    if mm_embeds is None:
        return False

    train_inputs = dict(sample.multimodal_train_inputs or {})
    train_inputs[key] = mm_embeds
    if drop_pixel_values:
        drop_keys = (
            ("pixel_values_videos", "video_grid_thw")
            if key == "mm_embeds_videos"
            else ("pixel_values", "image_grid_thw")
        )
        for drop_key in drop_keys:
            train_inputs.pop(drop_key, None)
    sample.multimodal_train_inputs = train_inputs
    return True


def release_aux_mm_objects(
    aux_objects_list: Iterable[Sequence[Sequence[Any] | tuple[str, int, int]] | None],
    *,
    store: Any | None = None,
    object_store: str = "mooncake",
    object_store_extra_config: dict[str, Any] | None = None,
    include_shared_none: bool = False,
) -> int:
    """Remove unique ``mm-*`` keys across *aux_objects_list* from the object store.

    By default, skips keys under the shared ``@none`` namespace so concurrent
    prompts sharing the same image hash are not raced; group-scoped keys
    (with an explicit ``cache_salt``) are deleted immediately.
    """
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
    resolved_store = (
        store
        if store is not None
        else get_process_aux_object_store(object_store, object_store_extra_config)
    )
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
    key: str = "mm_embeds",
) -> tuple[int, int]:
    """Attach ``mm_embeds`` to every sample in a rollout *group* using one shared cache,
    then optionally release the group's consumed ``mm-*`` objects.

    Returns ``(attached_samples, released_keys)``.
    """
    samples: list[Any] = []
    for item in group:
        if isinstance(item, list):
            samples.extend(item)
        else:
            samples.append(item)

    cache: dict[str, bytes] = {}
    attached = 0
    group_aux: list[Any] = []
    for sample in samples:
        if hasattr(sample, "_defer_aux_mm_attach"):
            delattr(sample, "_defer_aux_mm_attach")
        meta = getattr(sample, "metadata", None)
        aux_objects = meta.get("aux_objects") if isinstance(meta, dict) else None
        if not aux_objects:
            continue
        group_aux.append(aux_objects)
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
            object_cache=cache,
            drop_pixel_values=drop_pixel_values,
            key=key,
        ):
            attached += 1

    released = 0
    if release_after_load and group_aux:
        released = release_aux_mm_objects(
            group_aux,
            store=store,
            object_store=object_store,
            object_store_extra_config=object_store_extra_config,
            include_shared_none=include_shared_none,
        )
    return attached, released
