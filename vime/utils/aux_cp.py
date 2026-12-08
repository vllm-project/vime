"""CP-aware on-demand RDMA AuxOutput readers for Full-OPD and R3.

Uses vLLM's ``cp_token_ranges`` + ``read_aux_hidden_states_batch(..., token_ranges_list=...)``
and ``read_aux_spans(..., field="routed_experts", token_ranges=...)`` so each
Context Parallel rank fetches only its local ``1 / cp_size`` objects directly
over 400G RDMA ``batch_get_into``, preserving full ``verify_aux_rows`` token
and global-position verification.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from vime.utils.mm_embeds import (
    get_process_aux_object_store,
    is_mm_embeds_aux_key,
)


def extract_token_aux_objects(
    aux_objects: Sequence[Sequence[Any] | tuple[str, int, int]] | None,
) -> list[tuple[str, int, int]]:
    """Filter ``aux_objects`` to per-token spans (excluding ``mm-*`` objects)."""
    if not aux_objects:
        return []
    return [(str(entry[0]), int(entry[1]), int(entry[2])) for entry in aux_objects if not is_mm_embeds_aux_key(str(entry[0]))]


def _build_global_cp_ranges(
    seq_len: int,
    cp_rank: int,
    cp_size: int,
    *,
    zigzag: bool,
    start_pos: int,
) -> list[tuple[int, int]]:
    from vllm.distributed.aux_output_connector.object_store import cp_token_ranges

    local_ranges = cp_token_ranges(seq_len, cp_rank, cp_size, zigzag=zigzag)
    return [(start_pos + a, start_pos + b) for a, b in local_ranges]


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
    """Vectorized CP-aware batch read of Full-OPD ``hidden_states``.

    Each CP rank fetches only the Mooncake objects overlapping its local
    ``cp_token_ranges`` in a single double-buffered ``batch_get_into`` call
    directly on the underlying RDMA-capable ``AuxObjectStore``.
    """
    from vllm.distributed.aux_output_connector.object_store import (
        read_aux_hidden_states_batch,
        verify_aux_rows,
    )

    n = len(aux_objects_list)
    if n == 0:
        return []
    if len(seq_lens) != n:
        raise ValueError(f"seq_lens length ({len(seq_lens)}) != aux_objects_list length ({n})")
    starts = list(start_positions) if start_positions is not None else [0] * n
    if len(starts) != n:
        raise ValueError(f"start_positions length ({len(starts)}) != {n}")

    spans_list = [extract_token_aux_objects(ao) for ao in aux_objects_list]
    ranges_list = [
        _build_global_cp_ranges(
            int(seq_lens[i]),
            cp_rank,
            cp_size,
            zigzag=zigzag,
            start_pos=int(starts[i]),
        )
        for i in range(n)
    ]
    resolved_store = store if store is not None else get_process_aux_object_store(object_store, object_store_extra_config)
    results = read_aux_hidden_states_batch(
        resolved_store,
        spans_list,
        timeout_s=timeout_s,
        out=out,
        token_ranges_list=ranges_list,
    )

    if expected_token_ids_list is not None:
        if len(expected_token_ids_list) != n:
            raise ValueError(f"expected_token_ids_list length ({len(expected_token_ids_list)}) != {n}")
        for i, ((_hs, row_tids, row_pos), global_ranges) in enumerate(zip(results, ranges_list, strict=True)):
            full_tids = np.asarray(expected_token_ids_list[i], dtype=np.int32).reshape(-1)
            s0 = int(starts[i])
            exp_tids = np.concatenate([full_tids[a - s0 : b - s0] for a, b in global_ranges])
            exp_pos = np.concatenate([np.arange(a, b, dtype=np.int64) for a, b in global_ranges])
            verify_aux_rows(exp_tids, exp_pos, row_tids, row_pos)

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
    timeout_s: float = 600.0,
) -> list[tuple[torch.Tensor, np.ndarray, np.ndarray]]:
    """CP-aware on-demand read of R3 ``routed_experts`` via ``read_aux_spans``."""
    from vllm.distributed.aux_output_connector.object_store import (
        read_aux_spans,
        verify_aux_rows,
    )

    n = len(aux_objects_list)
    if n == 0:
        return []
    starts = list(start_positions) if start_positions is not None else [0] * n
    resolved_store = store if store is not None else get_process_aux_object_store(object_store, object_store_extra_config)
    out: list[tuple[torch.Tensor, np.ndarray, np.ndarray]] = []
    for i in range(n):
        spans = extract_token_aux_objects(aux_objects_list[i])
        global_ranges = _build_global_cp_ranges(
            int(seq_lens[i]),
            cp_rank,
            cp_size,
            zigzag=zigzag,
            start_pos=int(starts[i]),
        )
        rows, row_tids, row_pos = read_aux_spans(
            resolved_store,
            spans,
            field="routed_experts",
            timeout_s=timeout_s,
            token_ranges=global_ranges,
        )
        if expected_token_ids_list is not None:
            full_tids = np.asarray(expected_token_ids_list[i], dtype=np.int32).reshape(-1)
            s0 = int(starts[i])
            exp_tids = np.concatenate([full_tids[a - s0 : b - s0] for a, b in global_ranges])
            exp_pos = np.concatenate([np.arange(a, b, dtype=np.int64) for a, b in global_ranges])
            verify_aux_rows(exp_tids, exp_pos, row_tids, row_pos)
        out.append((torch.from_numpy(np.ascontiguousarray(rows)), row_tids, row_pos))
    return out
