"""CP-aware on-demand RDMA AuxOutput readers for Full-OPD and R3.

Uses vLLM's ``cp_token_ranges`` + ``read_aux_spans_batch(..., token_ranges_list=...)``
so each Context Parallel rank fetches only its local ``1 / cp_size`` objects
over RDMA ``batch_get_into`` with full ``verify_aux_rows`` alignment checks.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from vime.utils.mm_embeds import get_process_aux_object_store, is_mm_embeds_aux_key


def extract_token_aux_objects(
    aux_objects: Sequence[Sequence[Any] | tuple[str, int, int]] | None,
) -> list[tuple[str, int, int]]:
    """Filter ``aux_objects`` to per-token spans (excluding ``mm-*`` objects)."""
    if not aux_objects:
        return []
    return [(str(e[0]), int(e[1]), int(e[2])) for e in aux_objects if not is_mm_embeds_aux_key(str(e[0]))]


def _prepare_cp_batch(
    aux_objects_list: Sequence[Sequence[Sequence[Any] | tuple[str, int, int]] | None],
    seq_lens: Sequence[int],
    cp_rank: int,
    cp_size: int,
    *,
    zigzag: bool,
    start_positions: Sequence[int] | None,
    store: Any | None,
    object_store: str,
    object_store_extra_config: dict[str, Any] | None,
) -> tuple[Any, list[list[tuple[str, int, int]]], list[list[tuple[int, int]]], list[int]]:
    from vllm.distributed.aux_output_connector.object_store import cp_token_ranges

    n = len(aux_objects_list)
    if len(seq_lens) != n:
        raise ValueError(f"seq_lens length ({len(seq_lens)}) != aux_objects_list length ({n})")
    starts = [int(s) for s in start_positions] if start_positions is not None else [0] * n
    if len(starts) != n:
        raise ValueError(f"start_positions length ({len(starts)}) != {n}")
    spans_list = [extract_token_aux_objects(ao) for ao in aux_objects_list]
    ranges_list = [[(s0 + a, s0 + b) for a, b in cp_token_ranges(int(sl), cp_rank, cp_size, zigzag=zigzag)] for sl, s0 in zip(seq_lens, starts, strict=True)]
    resolved_store = store if store is not None else get_process_aux_object_store(object_store, object_store_extra_config)
    return resolved_store, spans_list, ranges_list, starts


def _verify_cp_batch(
    results: Sequence[tuple[Any, np.ndarray, np.ndarray]],
    ranges_list: Sequence[Sequence[tuple[int, int]]],
    starts: Sequence[int],
    expected_token_ids_list: Sequence[np.ndarray | torch.Tensor | Sequence[int]] | None,
) -> None:
    if expected_token_ids_list is None:
        return
    if len(expected_token_ids_list) != len(results):
        raise ValueError(f"expected_token_ids_list length ({len(expected_token_ids_list)}) != {len(results)}")
    from vllm.distributed.aux_output_connector.object_store import verify_aux_rows

    for (_rows, row_tids, row_pos), global_ranges, s0, expected in zip(results, ranges_list, starts, expected_token_ids_list, strict=True):
        full_tids = np.asarray(expected, dtype=np.int32).reshape(-1)
        exp_tids = np.concatenate([full_tids[a - s0 : b - s0] for a, b in global_ranges])
        exp_pos = np.concatenate([np.arange(a, b, dtype=np.int64) for a, b in global_ranges])
        verify_aux_rows(exp_tids, exp_pos, row_tids, row_pos)


def load_cp_aux_hidden_states_batch(
    aux_objects_list: Sequence[Sequence[Sequence[Any] | tuple[str, int, int]] | None],
    *,
    seq_lens: Sequence[int],
    cp_rank: int,
    cp_size: int,
    zigzag: bool = True,
    start_positions: Sequence[int] | None = None,
    expected_token_ids_list: Sequence[np.ndarray | torch.Tensor | Sequence[int]] | None = None,
    store: Any | None = None,
    object_store: str = "mooncake",
    object_store_extra_config: dict[str, Any] | None = None,
    out: Sequence[np.ndarray] | np.ndarray | None = None,
    timeout_s: float = 600.0,
) -> list[tuple[torch.Tensor, np.ndarray, np.ndarray]]:
    """Vectorized CP-aware batch read of Full-OPD ``hidden_states``."""
    if not aux_objects_list:
        return []
    from vllm.distributed.aux_output_connector.object_store import read_aux_hidden_states_batch

    resolved_store, spans_list, ranges_list, starts = _prepare_cp_batch(
        aux_objects_list,
        seq_lens,
        cp_rank,
        cp_size,
        zigzag=zigzag,
        start_positions=start_positions,
        store=store,
        object_store=object_store,
        object_store_extra_config=object_store_extra_config,
    )
    results = read_aux_hidden_states_batch(resolved_store, spans_list, timeout_s=timeout_s, out=out, token_ranges_list=ranges_list)
    _verify_cp_batch(results, ranges_list, starts, expected_token_ids_list)
    return results


def load_cp_aux_routed_experts_batch(
    aux_objects_list: Sequence[Sequence[Sequence[Any] | tuple[str, int, int]] | None],
    *,
    seq_lens: Sequence[int],
    cp_rank: int,
    cp_size: int,
    zigzag: bool = True,
    start_positions: Sequence[int] | None = None,
    expected_token_ids_list: Sequence[np.ndarray | torch.Tensor | Sequence[int]] | None = None,
    store: Any | None = None,
    object_store: str = "mooncake",
    object_store_extra_config: dict[str, Any] | None = None,
    out: Sequence[np.ndarray] | np.ndarray | None = None,
    timeout_s: float = 600.0,
) -> list[tuple[torch.Tensor, np.ndarray, np.ndarray]]:
    """Vectorized CP-aware batch read of R3 ``routed_experts``."""
    if not aux_objects_list:
        return []
    from vllm.distributed.aux_output_connector.object_store import read_aux_spans_batch

    resolved_store, spans_list, ranges_list, starts = _prepare_cp_batch(
        aux_objects_list,
        seq_lens,
        cp_rank,
        cp_size,
        zigzag=zigzag,
        start_positions=start_positions,
        store=store,
        object_store=object_store,
        object_store_extra_config=object_store_extra_config,
    )
    raw = read_aux_spans_batch(
        resolved_store,
        spans_list,
        field="routed_experts",
        timeout_s=timeout_s,
        out=out,
        token_ranges_list=ranges_list,
    )
    results = [(torch.from_numpy(np.ascontiguousarray(rows)), tids, pos) for rows, tids, pos, _ in raw]
    _verify_cp_batch(results, ranges_list, starts, expected_token_ids_list)
    return results
