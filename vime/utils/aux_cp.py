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


def load_cp_aux_batch(
    aux_objects_list: Sequence[Sequence[Sequence[Any] | tuple[str, int, int]] | None],
    *,
    field: str,
    seq_lens: Sequence[int] | None = None,
    cp_rank: int = 0,
    cp_size: int = 1,
    zigzag: bool = True,
    token_ranges_list: Sequence[Sequence[tuple[int, int]]] | None = None,
    start_positions: Sequence[int] | None = None,
    expected_token_ids_list: Sequence[np.ndarray | torch.Tensor | Sequence[int]] | None = None,
    store: Any | None = None,
    object_store: str = "mooncake",
    object_store_extra_config: dict[str, Any] | None = None,
    out: Sequence[np.ndarray] | np.ndarray | None = None,
    timeout_s: float = 600.0,
) -> list[tuple[torch.Tensor, np.ndarray, np.ndarray]]:
    """Vectorized CP-aware batch read of ``field`` (``hidden_states`` or ``routed_experts``)."""
    n = len(aux_objects_list)
    if n == 0:
        return []
    starts = [int(s) for s in start_positions] if start_positions is not None else [0] * n
    if len(starts) != n:
        raise ValueError(f"start_positions length ({len(starts)}) != {n}")

    from vllm.distributed.aux_output_connector import object_store as aux_os

    cp_token_ranges = aux_os.cp_token_ranges
    verify_aux_rows = aux_os.verify_aux_rows

    spans_list = [extract_token_aux_objects(ao) for ao in aux_objects_list]
    if token_ranges_list is not None:
        if len(token_ranges_list) != n:
            raise ValueError(f"token_ranges_list length ({len(token_ranges_list)}) != {n}")
        ranges_list = [[(int(a), int(b)) for a, b in r] for r in token_ranges_list]
    else:
        if seq_lens is None or len(seq_lens) != n:
            raise ValueError(
                f"seq_lens length ({None if seq_lens is None else len(seq_lens)}) != aux_objects_list length ({n})"
            )
        ranges_list = [
            [(s0 + a, s0 + b) for a, b in cp_token_ranges(int(sl), cp_rank, cp_size, zigzag=zigzag)]
            for sl, s0 in zip(seq_lens, starts, strict=True)
        ]
    resolved = store if store is not None else get_process_aux_object_store(object_store, object_store_extra_config)
    read_tensors_batch = getattr(aux_os, "read_aux_tensors_batch", None)
    if read_tensors_batch is not None:
        results = read_tensors_batch(
            resolved, spans_list, field, timeout_s=timeout_s, out=out, token_ranges_list=ranges_list
        )
    elif field == "hidden_states":
        results = aux_os.read_aux_hidden_states_batch(
            resolved, spans_list, timeout_s=timeout_s, out=out, token_ranges_list=ranges_list
        )
    else:
        raw = aux_os.read_aux_spans_batch(
            resolved, spans_list, field=field, timeout_s=timeout_s, out=out, token_ranges_list=ranges_list
        )
        results = [(torch.from_numpy(np.ascontiguousarray(rows)), tids, pos) for rows, tids, pos, _ in raw]

    if expected_token_ids_list is not None:
        if len(expected_token_ids_list) != n:
            raise ValueError(f"expected_token_ids_list length ({len(expected_token_ids_list)}) != {n}")
        for (_rows, row_tids, row_pos), global_ranges, s0, expected in zip(
            results, ranges_list, starts, expected_token_ids_list, strict=True
        ):
            full_tids = np.asarray(expected, dtype=np.int32).reshape(-1)
            exp_tids = np.concatenate([full_tids[a - s0 : b - s0] for a, b in global_ranges])
            exp_pos = np.concatenate([np.arange(a, b, dtype=np.int64) for a, b in global_ranges])
            verify_aux_rows(exp_tids, exp_pos, row_tids, row_pos)
    return results


def load_cp_aux_hidden_states_batch(
    aux_objects_list: Sequence[Sequence[Sequence[Any] | tuple[str, int, int]] | None], **kwargs: Any
) -> list[tuple[torch.Tensor, np.ndarray, np.ndarray]]:
    """Vectorized CP-aware batch read of Full-OPD ``hidden_states``."""
    return load_cp_aux_batch(aux_objects_list, field="hidden_states", **kwargs)


def load_cp_aux_routed_experts_batch(
    aux_objects_list: Sequence[Sequence[Sequence[Any] | tuple[str, int, int]] | None], **kwargs: Any
) -> list[tuple[torch.Tensor, np.ndarray, np.ndarray]]:
    """Vectorized CP-aware batch read of R3 ``routed_experts``."""
    return load_cp_aux_batch(aux_objects_list, field="routed_experts", **kwargs)
