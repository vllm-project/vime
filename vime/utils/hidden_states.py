"""Teacher hidden-state decoding, vectorized RDMA MR AuxOutput resolution, and verification."""

from __future__ import annotations

import base64
import json
import os
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from vime.utils.mm_embeds import (
    _PROCESS_STORES,
    get_process_aux_object_store,
    is_mm_embeds_aux_key,
)

__all__ = [
    "_PROCESS_STORES",
    "collect_aux_output_metrics",
    "decode_aux_hidden_states",
    "decode_hidden_states",
    "get_process_aux_object_store",
    "resolve_hidden_states",
    "resolve_hidden_states_batch",
    "resolve_hidden_states_tensor",
    "resolve_hidden_states_with_stats",
    "splice_aux_response_spans",
]


def collect_aux_output_metrics() -> dict[str, float]:
    """Snapshot process-wide vLLM AuxOutput I/O metrics for train-step logging.

    Returns an empty dict when vLLM AuxOutput is not active or has recorded no
    activity yet so non-AuxOutput training logs stay clean.
    """
    try:
        from vllm.distributed.aux_output_connector.object_store import get_aux_output_metrics
    except Exception:
        return {}
    snap = get_aux_output_metrics()
    if (
        snap.get("aux_write_bytes", 0) == 0
        and snap.get("aux_mr_slab_bytes", 0) == 0
        and snap.get("aux_dropped_count", 0) == 0
        and snap.get("aux_dedup_hit_ratio", 0.0) == 0.0
        and snap.get("aux_cp_read_amp", 1.0) == 1.0
    ):
        return {}
    return {f"aux/{k.removeprefix('aux_')}": float(v) for k, v in snap.items()}


_NUMPY_DTYPES = {
    "float16": np.float16,
    "float32": np.float32,
    # NumPy has no bfloat16; keep raw uint16 bits and view as torch.bfloat16.
    "bfloat16": np.uint16,
}


def splice_aux_response_spans(
    aux_objects: Sequence[Sequence[Any] | tuple[str, int, int]] | None,
    *,
    start_pos: int,
    response_length: int,
) -> list[tuple[str, int, int]]:
    """Clip and validate ``aux_objects`` so they cover ``[start_pos, start_pos + response_length)``."""
    end_pos = start_pos + response_length
    if response_length == 0:
        return []
    if not aux_objects:
        raise ValueError(f"Teacher response returned no aux_objects for [{start_pos}, {end_pos})")
    cursor = start_pos
    spans: list[tuple[str, int, int]] = []
    for entry in aux_objects:
        key, seg_start, seg_end = str(entry[0]), int(entry[1]), int(entry[2])
        if is_mm_embeds_aux_key(key):
            continue
        if seg_end <= cursor or seg_start >= end_pos:
            continue
        clipped_start = max(seg_start, cursor)
        clipped_end = min(seg_end, end_pos)
        if clipped_start != cursor:
            raise ValueError(f"Discontiguous teacher aux_objects at {cursor}: got ({key!r}, {seg_start}, {seg_end})")
        spans.append((key, clipped_start, clipped_end))
        cursor = clipped_end
    if cursor != end_pos:
        raise ValueError(
            f"Teacher aux_objects ended at {cursor}, expected {end_pos} (start_pos={start_pos}, response_length={response_length})"
        )
    return spans


def decode_aux_hidden_states(
    aux_objects: Sequence[Sequence[Any] | tuple[str, int, int]] | None,
    *,
    tokens: list[int],
    prompt_len: int,
    response_length: int,
    hidden_size: int,
    dtype: str = "bfloat16",
    object_store: str = "mooncake",
    object_store_extra_config: dict[str, Any] | None = None,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    """Build a compact AuxOutput reference with token/position verification metadata."""
    if dtype not in _NUMPY_DTYPES:
        raise ValueError(f"Unsupported teacher hidden-state dtype: {dtype}")
    start_pos = prompt_len - 1
    spans = splice_aux_response_spans(aux_objects, start_pos=start_pos, response_length=response_length)
    expected_tokens = np.asarray(tokens[start_pos : start_pos + response_length], dtype=np.int32)
    if len(expected_tokens) != response_length:
        raise ValueError(f"Token slice length {len(expected_tokens)} != response_length {response_length}")
    return {
        "aux_objects": spans,
        "expected_token_ids": expected_tokens,
        "start_pos": start_pos,
        "response_length": response_length,
        "shape": (response_length, hidden_size),
        "dtype": dtype,
        "object_store": object_store,
        "object_store_extra_config": dict(object_store_extra_config or {}),
        "timeout_s": float(timeout_s),
    }


def decode_hidden_states(payload: dict, response_length: int) -> dict:
    """Decode inline base64 data or retain an AuxOutput/Mooncake reference for lazy loading."""
    if "aux_objects" in payload:
        shape = tuple(payload["shape"])
        if len(shape) != 2 or shape[0] != response_length:
            raise ValueError(f"AuxOutput hidden-state shape {shape} does not match response_length={response_length}")
        return payload

    shape = tuple(payload["shape"])
    dtype = payload["dtype"]
    numpy_dtype = _NUMPY_DTYPES.get(dtype)
    if numpy_dtype is None:
        raise ValueError(f"Unsupported teacher hidden-state dtype: {dtype}")
    expected_rows = response_length + 1
    if len(shape) != 2 or shape[0] != expected_rows:
        returned_rows = shape[0] if shape else 0
        raise ValueError(
            "Teacher hidden-state row count does not match the response-alignment contract: "
            f"got {returned_rows}, expected {expected_rows} for response_length={response_length}."
        )

    raw = base64.b64decode(payload["data"])
    array = np.frombuffer(raw, dtype=numpy_dtype).reshape(shape)[:response_length].copy()
    return {"array": array, "dtype": dtype, "shape": (response_length, shape[1])}


def resolve_hidden_states(payload: dict) -> np.ndarray:
    """Return the response-aligned NumPy view for an inline or AuxOutput payload."""
    if "array" in payload:
        return payload["array"]
    if "aux_objects" in payload:
        tensor = resolve_hidden_states_tensor(payload)
        return tensor.view(torch.uint16).numpy() if tensor.dtype == torch.bfloat16 else tensor.numpy()
    raise ValueError("Hidden-state payload contains neither inline data nor aux_objects")


def _slice_tensor_ranges(tensor: torch.Tensor, row_ranges: tuple[tuple[int, int], ...] | None) -> torch.Tensor:
    if row_ranges is None:
        return tensor
    parts = [tensor[s:e] for s, e in row_ranges if e > s]
    if not parts:
        return torch.empty((0, *tensor.shape[1:]), dtype=tensor.dtype)
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)


def resolve_hidden_states_batch(
    requests: Sequence[tuple[dict, tuple[tuple[int, int], ...] | None]],
) -> tuple[list[torch.Tensor], int]:
    """Vectorized micro-batch resolver backed by vLLM's double-buffered RDMA MR
    ``read_aux_hidden_states_batch`` (with automatic cross-sequence key dedup
    and ``verify_aux_rows`` alignment checks).

    Returns ``(tensors, fetched_bytes)`` in input order.
    """
    if not requests:
        return [], 0

    monolithic = os.environ.get("AUX_MONOLITHIC_BASELINE") == "1"
    results: list[torch.Tensor | None] = [None] * len(requests)
    fetched_bytes = 0
    # Group AuxOutput requests by backing store so one vectorized RDMA MR batch
    # call services the entire microbatch and deduplicates shared prefix blocks.
    store_groups: dict[
        tuple[str, str], list[tuple[int, dict, tuple[tuple[int, int], ...] | None, list[tuple[int, int]], int]]
    ] = {}

    for idx, (payload, row_ranges) in enumerate(requests):
        if "aux_objects" not in payload:
            array = resolve_hidden_states(payload)
            tensor = torch.from_numpy(array)
            if payload["dtype"] == "bfloat16":
                tensor = tensor.view(torch.bfloat16)
            fetched_bytes += tensor.numel() * tensor.element_size()
            results[idx] = _slice_tensor_ranges(tensor, row_ranges)
            continue

        response_length = int(payload["response_length"])
        shape = tuple(payload["shape"])
        torch_dtype = getattr(torch, payload["dtype"])
        target_ranges = (
            [(0, response_length)]
            if (row_ranges is None or monolithic)
            else [(int(s), int(e)) for s, e in row_ranges if e > s]
        )
        expected_rows = sum(e - s for s, e in target_ranges)
        if expected_rows == 0:
            results[idx] = torch.empty((0, *shape[1:]), dtype=torch_dtype)
            continue
        store_name = str(payload.get("object_store", "mooncake"))
        cfg_json = json.dumps(dict(payload.get("object_store_extra_config") or {}), sort_keys=True)
        store_groups.setdefault((store_name, cfg_json), []).append(
            (idx, payload, row_ranges, target_ranges, expected_rows)
        )

    if store_groups:
        from vllm.distributed.aux_output_connector.object_store import slice_aux_spans

        from vime.utils.aux_cp import load_cp_aux_hidden_states_batch

        for (store_name, cfg_json), group in store_groups.items():
            store = get_process_aux_object_store(store_name, json.loads(cfg_json))
            spans_list = [g[1]["aux_objects"] for g in group]
            starts = [int(g[1]["start_pos"]) for g in group]
            token_ranges_list: list[list[tuple[int, int]]] = []
            expected_tids_list = [g[1]["expected_token_ids"] for g in group]
            max_timeout = 0.0
            unique_fetched_spans: dict[str, int] = {}
            for _idx, payload, _orig_ranges, target_ranges, _exp_rows in group:
                start_pos = int(payload["start_pos"])
                global_ranges = [(start_pos + s, start_pos + e) for s, e in target_ranges]
                token_ranges_list.append(global_ranges)
                max_timeout = max(max_timeout, float(payload.get("timeout_s", 600.0)))
                elem_bytes = getattr(torch, payload["dtype"]).itemsize
                hidden_dim = int(payload["shape"][1])
                for key, s0, e0 in slice_aux_spans(payload["aux_objects"], global_ranges):
                    unique_fetched_spans[key] = max(
                        unique_fetched_spans.get(key, 0), (e0 - s0) * hidden_dim * elem_bytes
                    )

            batch_out = load_cp_aux_hidden_states_batch(
                spans_list,
                token_ranges_list=token_ranges_list,
                start_positions=starts,
                expected_token_ids_list=expected_tids_list,
                store=store,
                timeout_s=max_timeout,
            )
            fetched_bytes += sum(unique_fetched_spans.values())

            for (idx, payload, orig_ranges, _target_ranges, expected_rows), (tensor, _row_tids, _row_pos) in zip(
                group, batch_out, strict=True
            ):
                expected_shape = (expected_rows, *tuple(payload["shape"])[1:])
                if tuple(tensor.shape) != expected_shape:
                    raise ValueError(
                        f"Resolved teacher hidden-state shape {tuple(tensor.shape)} != expected {expected_shape}"
                    )
                results[idx] = (
                    _slice_tensor_ranges(tensor, orig_ranges) if (monolithic and orig_ranges is not None) else tensor
                )

    return [t for t in results if t is not None], fetched_bytes


def resolve_hidden_states_with_stats(
    payload: dict,
    *,
    object_cache: dict[str, bytes] | None = None,
    row_ranges: tuple[tuple[int, int], ...] | None = None,
) -> tuple[torch.Tensor, int]:
    """Materialize response-aligned (or CP-range-sliced) CPU hidden states and report fetched bytes."""
    del object_cache  # Cross-sequence dedup is handled natively by read_aux_hidden_states_batch.
    tensors, fetched_bytes = resolve_hidden_states_batch([(payload, row_ranges)])
    return tensors[0], fetched_bytes


def resolve_hidden_states_tensor(payload: dict) -> torch.Tensor:
    """Materialize response-aligned hidden states as a CPU tensor."""
    tensor, _ = resolve_hidden_states_with_stats(payload)
    return tensor
