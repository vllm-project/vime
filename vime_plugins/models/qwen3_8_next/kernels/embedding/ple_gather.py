"""Gather PLE rows straight out of pinned host memory.

One program per (token, hash-head) row, reading through a raw host pointer so the GPU
pulls the row over the host link instead of staging the 102 GB table into HBM.

On Ascend NPU (or any device without Triton host-memory access) the raw-pointer read
is impossible: a pure-torch fallback gathers the needed rows on the host and copies
just those rows to the device.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _gather_ple_rows_from_pinned(
    weight_ptr,
    ids_ptr,
    output_ptr,
    embedding_dim,
    row_start,
    row_end,
    BLOCK_D: tl.constexpr,
):
    # ids hold T * heads rows of embedding_dim each; int32 row offsets wrap past ~52K tokens
    row_id = tl.program_id(0).to(tl.int64)
    global_idx = tl.load(ids_ptr + row_id)
    in_range = (global_idx >= row_start) & (global_idx < row_end)
    local_idx = tl.where(in_range, global_idx - row_start, 0)
    offsets = tl.arange(0, BLOCK_D)
    mask = offsets < embedding_dim
    ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
    values = tl.load(ptr + local_idx * embedding_dim + offsets, mask=mask & in_range, other=0.0)
    tl.store(output_ptr + row_id * embedding_dim + offsets, values, mask=mask)


def _gather_ple_rows_torch(
    host_table: torch.Tensor,
    ids: torch.Tensor,
    row_start: int,
    row_end: int,
) -> torch.Tensor:
    """Host-side gather of the needed rows, then one H2D copy of just those rows.

    Semantically identical to the Triton path: row ids outside this rank's shard
    (``row_start <= id < row_end``) produce zeros -- the TP all-reduce after the
    gather turns the per-rank partial rows into the full embedding.
    """
    flat = ids.reshape(-1).to("cpu")
    embedding_dim = host_table.shape[-1]
    valid = (flat >= row_start) & (flat < row_end)
    # Clamp both bounds: out-of-shard ids index a clamped row and are zeroed
    # by ``valid`` below, mirroring the Triton path's ``in_range`` mask. Without
    # the upper clamp, ids >= row_end raise IndexError in index_select.
    local = (flat - row_start).clamp_(min=0, max=host_table.shape[0] - 1)
    rows = host_table.index_select(0, local)
    rows = rows * valid.unsqueeze(-1).to(rows.dtype)
    return rows.to(ids.device, non_blocking=True).view(*ids.shape, embedding_dim)


def gather_ple_rows(
    host_table: torch.Tensor,
    ids: torch.Tensor,
    row_start: int,
    row_end: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``ids`` ``[...]`` int64 on device -> ``[..., embedding_dim]`` bf16 on device."""
    assert host_table.device.type == "cpu", "PLE table must stay on the host"
    assert host_table.dtype == torch.bfloat16, f"expected bf16 table, got {host_table.dtype}"

    if ids.device.type != "cuda":
        # The Triton kernel reads through a raw pinned-host pointer, which only a
        # CUDA device can do; NPU (and any other accelerator) takes the torch path.
        result = _gather_ple_rows_torch(host_table, ids, row_start, row_end)
        if out is not None:
            assert tuple(out.shape) == tuple(result.shape) and out.dtype == result.dtype
            out.copy_(result)
            return out
        return result

    assert host_table.is_pinned(), "PLE table must be pinned for the kernel to read it"
    embedding_dim = host_table.shape[-1]

    shape = (*ids.shape, embedding_dim)
    if out is None:
        out = torch.empty(shape, dtype=torch.bfloat16, device=ids.device)
    else:
        assert tuple(out.shape) == shape and out.dtype == torch.bfloat16

    flat = ids.reshape(-1)
    if flat.numel():
        _gather_ple_rows_from_pinned[(flat.numel(),)](
            host_table.data_ptr(),
            flat.contiguous(),
            out.view(-1, embedding_dim),
            embedding_dim=embedding_dim,
            row_start=row_start,
            row_end=row_end,
            BLOCK_D=triton.next_power_of_2(embedding_dim),
        )
    return out
