"""AscendC context-parallel GDN (KCP) for Qwen3.5 Gated DeltaNet.

Local-shard GDN used when ``VIME_GDN_REAL_CP=1``.  The upstream ``fla_npu``
operator has no context parallelism: on CP>1 it gathers every rank's shard back
to the full sequence and recomputes it, so each of the ``CP`` ranks pays the
whole ``L``.  This module lets each rank compute only its own ``L / CP`` shard
and hand the recurrent state to its successor.

Layout note: megatron keeps the zigzag token layout.  Only the GDN layer
redistributes its own input (zigzag -> contiguous), runs the shard, and
redistributes back; full attention is untouched.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import warnings
from fla_npu.ops.ascendc._aclnn_ctypes import (
    npu_merge_fwd_bwd_kernel,
    npu_pre_process_bwd_kernel_merged,
    npu_pre_process_fwd_kernel_merged,
)


# ----------------------------------------------------------------------------
# 1. Layout helpers: zigzag <-> contiguous
# ----------------------------------------------------------------------------

def _pieces(layout: str, rank: int, cu_seqlens: list[int], cp: int) -> list[tuple[int, int]]:
    """``[(global_start, length), ...]`` owned by ``rank`` in ``layout``."""
    if layout == "contiguous":
        total = cu_seqlens[-1]
        if total % cp:
            raise RuntimeError(f"contiguous CP needs total {total} divisible by cp {cp}")
        step = total // cp
        return [(rank * step, step)]
    if layout == "zigzag":
        out = []
        for a, b in zip(cu_seqlens[:-1], cu_seqlens[1:]):
            length = b - a
            if length % (2 * cp):
                raise RuntimeError(
                    f"zigzag CP needs every sequence length ({length}) divisible by 2*cp ({2*cp})"
                )
            ch = length // (2 * cp)
            out.append((a + rank * ch, ch))
            out.append((a + (2 * cp - 1 - rank) * ch, ch))
        return out
    raise ValueError(f"unknown cp layout {layout!r}")


def _split(ranges, per_rank):
    """Intersect local ranges with the ranges owned by each peer."""
    out: list[list[tuple[int, int, int]]] = [[] for _ in per_rank]
    for start, length in ranges:
        end = start + length
        for dst, dst_pieces in enumerate(per_rank):
            for ds, dl in dst_pieces:
                lo, hi = max(start, ds), min(end, ds + dl)
                if lo < hi:
                    out[dst].append((lo, hi - lo))
    return out


def _to_local(offset: int, ranges: list[tuple[int, int]]) -> int:
    """Map a global token offset into the local buffer built from ``ranges``."""
    local = 0
    for start, length in ranges:
        if start <= offset < start + length:
            return local + (offset - start)
        local += length
    raise KeyError(f"offset {offset} not covered by {ranges}")


def make_plan(
    src_layout: str, dst_layout: str, rank: int, cp: int, cu_seqlens: list[int], padded_cu=None
):
    """Pure routing plan for one rank.

    Returns ``(src_ranges, dst_ranges, send, recv)`` where ``send[d]`` lists the
    global ``(start, length)`` pieces this rank ships to rank ``d`` and
    ``recv[s]`` lists the pieces it receives from rank ``s``.
    """
    def pieces(layout, peer):
        if padded_cu is None:
            return _pieces(layout, peer, cu_seqlens, cp)
        if layout == "zigzag":
            return _pieces(layout, peer, padded_cu, cp)

        # Express the real contiguous shard in the padded global coordinate
        # system. Its local buffer still contains only the original tokens.
        (start, length), = _pieces(layout, peer, cu_seqlens, cp)
        end = start + length
        ranges = []
        for lo, hi, padded_start in zip(cu_seqlens[:-1], cu_seqlens[1:], padded_cu[:-1], strict=True):
            left, right = max(lo, start), min(hi, end)
            if left < right:
                ranges.append((padded_start + left - lo, right - left))
        return ranges

    sources = [pieces(src_layout, r) for r in range(cp)]
    targets = [pieces(dst_layout, r) for r in range(cp)]
    src, dst = sources[rank], targets[rank]
    send = _split(src, targets)
    recv = _split(dst, sources)
    return src, dst, send, recv


def _redistribute(
    x: torch.Tensor,
    src_layout: str,
    dst_layout: str,
    cu_seqlens: list[int],
    group: dist.ProcessGroup | None,
    padded_cu=None,
) -> torch.Tensor:
    """Raw collective: redistribute ``x`` (``[1, T_local, ...]``) between layouts."""
    if src_layout == dst_layout:
        return x
    cp = dist.get_world_size(group) if group is not None else 1
    if cp == 1:
        return x
    # all_to_all_single splits along dim 0, while packed THD tensors carry the
    # sequence on dim 1 ([1, T, ...]).  Squeeze the singleton batch dim so the
    # collective operates on tokens, then restore it on the way out.
    squeeze = x.dim() > 1 and x.shape[0] == 1
    xt = x.squeeze(0) if squeeze else x
    rank = dist.get_rank(group)
    cu = list(cu_seqlens)
    src_ranges, dst_ranges, send, recv = make_plan(src_layout, dst_layout, rank, cp, cu, padded_cu)
    if sum(l for _, l in src_ranges) != xt.shape[0]:
        raise RuntimeError(
            f"local length mismatch: layout says {sum(l for _, l in src_ranges)}, tensor has {xt.shape[0]}"
        )

    trailing = tuple(xt.shape[1:])
    # ---- send: split my source ranges into pieces for each destination ----
    # Rebuild properly: map global offsets to local offsets of my source buffer.
    input_sizes, send_parts = [], []
    for dst in range(cp):
        size = 0
        for start, length in send[dst]:
            lo = _to_local(start, src_ranges)
            send_parts.append(xt[lo : lo + length])
            size += length
        input_sizes.append(size)

    # ---- receive: which source pieces land in my destination ranges ----
    output_sizes = [sum(l for _, l in recv[p]) for p in range(cp)]

    inp = torch.cat(send_parts, dim=0) if send_parts else xt.new_empty((0, *trailing))
    out = xt.new_empty((sum(output_sizes), *trailing))
    dist.all_to_all_single(
        out,
        inp.contiguous(),
        output_split_sizes=output_sizes,
        input_split_sizes=input_sizes,
        group=group,
    )

    # ---- assemble in destination order ----
    total = sum(length for _, length in dst_ranges)
    if padded_cu is not None and dst_layout == "zigzag":
        result = xt.new_zeros((total, *trailing))
    else:
        result = xt.new_empty((total, *trailing))
    pos = 0
    for peer in range(cp):
        for start, length in recv[peer]:
            lo = _to_local(start, dst_ranges)
            result[lo : lo + length] = out[pos : pos + length]
            pos += length
    return (result.unsqueeze(0) if squeeze else result).contiguous()


class _LayoutConvert(torch.autograd.Function):
    """Autograd wrapper for the layout redistribution.

    Backward reverses the redistribution. Padding is zero-filled on entry
    to zigzag and discarded on return to contiguous.
    """

    @staticmethod
    def forward(ctx, x, src_layout, dst_layout, cu_seqlens, group, padded_cu=None):
        ctx.args = (dst_layout, src_layout, cu_seqlens, group, padded_cu)
        return _redistribute(x, src_layout, dst_layout, cu_seqlens, group, padded_cu)

    @staticmethod
    def backward(ctx, grad_output):
        dst_layout, src_layout, cu_seqlens, group, padded_cu = ctx.args
        grad = _redistribute(grad_output, dst_layout, src_layout, cu_seqlens, group, padded_cu)
        return grad, None, None, None, None, None


def convert_layout(x, src_layout, dst_layout, cu_seqlens, group, padded_cu=None):
    """Differentiable layout conversion between CP conventions."""
    if src_layout == dst_layout:
        return x
    if _skip_convert():
        return x
    return _LayoutConvert.apply(x, src_layout, dst_layout, cu_seqlens, group, padded_cu)


def _skip_convert():
    import os

    return os.environ.get("VIME_CP_SKIP_CONVERT") == "1"


def contiguous_to_zigzag(x, cu_seqlens, group=None, *, padded_cu=None):
    return convert_layout(x, "contiguous", "zigzag", cu_seqlens, group, padded_cu)


def zigzag_to_contiguous(x, cu_seqlens, group=None, *, padded_cu=None):
    return convert_layout(x, "zigzag", "contiguous", cu_seqlens, group, padded_cu)

# ----------------------------------------------------------------------------
# 2. FLA assembly: cross-rank summary / merge on AscendC
# ----------------------------------------------------------------------------

def chunk_cp_fwd_h(
    k,
    w,
    u,
    hm,
    g=None,
    gk=None,
    bg=None,
    v=None,
    cu_seqlens=None,
    chunk_size=64,
    **_ignored,
):
    """AscendC replacement for FLA's ``chunk_cp_fwd_h`` (writes ``hm`` in place).

    FLA hands over ``[B, T, H, D]``; the AscendC kernel wants ``[B, H, T, D]``.
    """
    out = npu_pre_process_fwd_kernel_merged(
        k.transpose(1, 2).contiguous(),
        w.transpose(1, 2).contiguous(),
        u.transpose(1, 2).contiguous(),
        g=None if g is None else g.transpose(1, 2).contiguous(),
        gk=None if gk is None else gk.transpose(1, 2).contiguous(),
        bg=bg,
        v=v,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
    )
    if tuple(out.shape) != tuple(hm.shape):
        out = out.reshape(hm.shape)
    hm.copy_(out.to(hm.dtype))
    return hm


def chunk_cp_merge(
    h,
    ag_hm,
    num_ranks,
    rank,
    state_v_first=False,
    forward=True,
    h_seq_idx=None,
    use_graph=False,
    **_ignored,
):
    """AscendC replacement for FLA's ``merge_fwd_bwd_kernel`` (in-place fold)."""
    del h_seq_idx, use_graph
    npu_merge_fwd_bwd_kernel(
        h,
        ag_hm,
        num_ranks,
        rank,
        forward=forward,
        state_v_first=state_v_first,
    )
    return h


def chunk_cp_bwd_dhu_pre_process(
    q,
    k,
    w,
    d_o,
    dv,
    scale,
    chunk_size,
    g=None,
    gk=None,
    cu_seqlens=None,
    **_ignored,
):
    """AscendC replacement for the CP backward state pre-process."""
    return npu_pre_process_bwd_kernel_merged(
        q,
        k,
        w,
        d_o,
        dv,
        float(scale),
        int(chunk_size),
        g=g,
        gk=gk,
        cu_seqlens=cu_seqlens,
    )


_PATCHED = False


def install(verbose: bool = True) -> bool:
    """Patch ``fla.ops.cp`` to use the AscendC kernels. Idempotent."""
    global _PATCHED
    if _PATCHED:
        return True

    try:
        import fla.ops.cp.chunk_delta_h as cp_delta_h
    except ImportError as exc:  # pragma: no cover - fla present in this env
        warnings.warn(f"fla_npu_cp: cannot import fla.ops.cp.chunk_delta_h: {exc}")
        return False

    patched = []
    for name, impl in (
        ("chunk_cp_fwd_h", chunk_cp_fwd_h),
        ("chunk_cp_merge", chunk_cp_merge),
        ("chunk_cp_bwd_dhu_pre_process", chunk_cp_bwd_dhu_pre_process),
    ):
        if hasattr(cp_delta_h, name):
            setattr(cp_delta_h, name, impl)
            patched.append(name)

    _PATCHED = True
    if verbose:
        print(f"[fla_npu_cp] patched fla.ops.cp.chunk_delta_h: {patched}")
        missing = [
            n
            for n in ("chunk_cp_fwd_h", "chunk_cp_merge", "chunk_cp_bwd_dhu_pre_process")
            if n not in patched
        ]
        if missing:
            print(f"[fla_npu_cp] NOT FOUND (check the fla revision): {missing}")
    return True

# ----------------------------------------------------------------------------
# 3. AscendC backend: pre-process / merge kernel bindings
# ----------------------------------------------------------------------------

_PATCHED = False


def _npu():
    from fla_npu.ops.ascendc._aclnn_ctypes import (
        npu_merge_fwd_bwd_kernel,
        npu_pre_process_bwd_kernel_merged,
        npu_pre_process_fwd_kernel_merged,
    )

    return (
        npu_pre_process_fwd_kernel_merged,
        npu_pre_process_bwd_kernel_merged,
        npu_merge_fwd_bwd_kernel,
    )


def _to_bh(kw, key):
    t = kw.get(key)
    if t is None or t.dim() != 4:
        return t
    return t.transpose(1, 2).contiguous()


def _install_preprocess(module):
    fwd_op, bwd_op, _ = _npu()
    orig = module._launch_preprocess_kernel
    fwd_kernel = getattr(module, "pre_process_fwd_kernel_merged_npu", None)
    bwd_kernel = getattr(module, "pre_process_bwd_kernel_merged_npu", None)

    def _launch_preprocess_kernel(kernel, *, nv_chunks, nh_total, kernel_kwargs):
        kw = kernel_kwargs
        is_fwd = kernel is fwd_kernel
        is_bwd = kernel is bwd_kernel
        if not (is_fwd or is_bwd):
            return orig(kernel, nv_chunks=nv_chunks, nh_total=nh_total, kernel_kwargs=kernel_kwargs)

        # The AscendC ops consume the whole tensor, so only launch once and let
        # the caller's v/nh chunk loops become no-ops.
        if kw.get("V_OFFSET", 0) != 0 or kw.get("NH_OFFSET", 0) != 0:
            return
        if kw.get("PART", 0) == 2:
            return

        cu = kw.get("cu_seqlens")
        cu = [int(x) for x in cu] if cu is not None else None

        if is_fwd:
            # IEEE-FP32 affine chain, matching FLA's Triton-Ascend backend.
            out = fwd_op(
                _to_bh(kw, "k"),
                _to_bh(kw, "w"),
                _to_bh(kw, "u"),
                g=kw.get("g"),
                gk=kw.get("gk"),
                bg=kw.get("bg"),
                v=None,
                cu_seqlens=cu,
                chunk_size=int(kw.get("BT", 64)),
            )
            hm = kw["hm"]
            hm.copy_(out.reshape(hm.shape).to(hm.dtype))
            return

        out = bwd_op(
            _to_bh(kw, "q"),
            _to_bh(kw, "k"),
            _to_bh(kw, "w"),
            _to_bh(kw, "do"),
            _to_bh(kw, "dv"),
            float(kw.get("scale") or 1.0),
            int(kw.get("BT", 64)),
            g=kw.get("g"),
            gk=kw.get("gk"),
            cu_seqlens=cu,
        )
        dhm = kw["dhm"] if kw.get("dhm") is not None else kw["hm"]
        dhm.copy_(out.reshape(dhm.shape).to(dhm.dtype))

    module._launch_preprocess_kernel = _launch_preprocess_kernel
    return module


class _MergeShim:
    """Stand-in for ``merge_fwd_bwd_kernel_npu`` (ignores the Triton grid)."""

    def __getitem__(self, grid):  # noqa: D105 - mimic kernel[grid]
        return self

    def __call__(self, **kw):  # noqa: D102
        _, _, merge_op = _npu()
        merge_op(
            kw["h"],
            kw["ag_hm"],
            kw["pre_or_post_num_ranks"],
            kw["rank"],
            forward=bool(kw.get("FORWARD", True)),
            state_v_first=bool(kw.get("STATE_V_FIRST", False)),
        )
        return None


def install_ascendc_cp(verbose: bool = True) -> bool:
    global _PATCHED
    if _PATCHED:
        return True

    try:
        import fla.ops.cp.backends.triton_ascend.chunk_delta_h as cp_npu
    except ImportError as exc:  # pragma: no cover
        print(f"[fla_npu_cp_backend] import failed: {exc}")
        return False

    _install_preprocess(cp_npu)
    cp_npu.merge_fwd_bwd_kernel_npu = _MergeShim()

    _PATCHED = True
    if verbose:
        print("[fla_npu_cp_backend] patched: _launch_preprocess_kernel, merge_fwd_bwd_kernel_npu")
    return True

# ----------------------------------------------------------------------------
# 4. KCP operator: local prepare -> fwd_h -> fwd_o with state hand-off
# ----------------------------------------------------------------------------

def _npu_ops():
    from fla_npu.ops.ascendc._aclnn_ctypes import (
        _chunk_indices_from_cu_seqlens as chunk_idx,
        npu_chunk_fwd_o as fwd_o,
        npu_chunk_gated_delta_rule_fwd_h as fwd_h,
        npu_chunk_gated_delta_rule_fwd_prepare as prepare,
    )

    return prepare, fwd_h, fwd_o, chunk_idx


class CPGatedDeltaRuleFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, beta, scale, cp_context, chunk_size):
        
        install_ascendc_cp(verbose=False)

        from fla.ops.cp.chunk_delta_h import chunk_gated_delta_rule_fwd_h_pre_process

        prepare, fwd_h, fwd_o, chunk_idx = _npu_ops()

        t_local = int(q.shape[2])
        # Use the rank-local, per-document boundaries from the CP context; a
        # contiguous shard is usually several packed documents, not one.
        ctx_cu = getattr(cp_context, "cu_seqlens", None) if cp_context is not None else None
        if ctx_cu is None:
            cu = [0, t_local]
        else:
            cu = [int(v) for v in (ctx_cu.tolist() if hasattr(ctx_cu, "tolist") else ctx_cu)]
            if cu[-1] != t_local:
                import torch.distributed as _d
                import os as _os

                _r = _d.get_rank(cp_context.group) if cp_context.group is not None else 0
                raise RuntimeError(
                    f"[gdn-cp] cu_seqlens mismatch on rank {_r}: cu[-1]={cu[-1]} "
                    f"tokens={t_local} cu={cu}; refusing to drop document boundaries"
                )
        ci = chunk_idx(cu, chunk_size)

        # fla_npu's public contract is g/beta = [B, T, H]; the AscendC kernels
        # want [B, HV, T].  Convert only for the kernel calls.
        g_bh = g.transpose(1, 2).contiguous() if g.dim() == 3 else g
        beta_bh = beta.transpose(1, 2).contiguous() if beta.dim() == 3 else beta

        # Same as ChunkGatedDeltaRuleFunction: normalise in Python, then use the
        # normalised tensors for the whole chain (prepare / fwd_h / fwd_o / bwd).
        from fla_npu.ops.triton import l2norm_fwd as _l2norm_fwd

        q_n, q_rstd = _l2norm_fwd(q)
        k_n, k_rstd = _l2norm_fwd(k)
        q_n = q_n.to(q.dtype)
        k_n = k_n.to(k.dtype)

        _qh, _kh, _qr2, _kr2, beta_out, g_cumsum, w, u, A = prepare(
            q_n, k_n, v, g_bh, beta_bh,
            chunk_size=chunk_size,
            use_qk_l2norm_in_kernel=False,
            cu_seqlens=cu,
        )

        h0 = chunk_gated_delta_rule_fwd_h_pre_process(
            # cross-rank state must be built from the SAME normalised k the
            # local recurrence uses, otherwise the merged h0 is inconsistent
            # with the chunks that consume it
            k=k_n.transpose(1, 2).contiguous(),
            w=w.transpose(1, 2).contiguous(),
            u=u.transpose(1, 2).contiguous(),
            g=g_cumsum.transpose(1, 2).contiguous(),
            cu_seqlens=cu,
            initial_state=None,
            context=cp_context,
            state_v_first=False,
            chunk_size=chunk_size,
        )
        if h0 is not None:
            want_tail = (k.shape[-1], v.shape[-1])
            if tuple(h0.shape[-2:]) != want_tail:
                h0 = h0.reshape(h0.shape[0], h0.shape[1], *want_tail)
            # Keep fp32: the fused path also accumulates its state in fp32,
            # and rounding h0 to bf16 makes every downstream token inherit the
            # rounding error.
            if h0.dtype not in (torch.float32, k.dtype):
                h0 = h0.float()


        h, v_new, final_state = fwd_h(
            k_n, w, u,
            g=g_cumsum,
            gk=None,
            initial_state=h0,
            output_final_state=True,
            chunk_size=chunk_size,
            cu_seqlens=cu,
            chunk_indices=ci,
        )

        o = fwd_o(
            q_n, k_n, v_new, h,
            float(scale),
            g=g_cumsum,
            cu_seqlens=cu,
            chunk_indices=ci,
            chunk_size=chunk_size,
        )
        # A3 only supports BNSD output from ChunkFwdO (BSND/TND need A5).
        o = o.transpose(1, 2).contiguous()

        # The backward expects the *cumsum'd* gate (as fla_npu's own
        # autograd Function saves), in [B, T, H] layout.
        # w/u and the row-major g_cumsum are NOT read by backward (verified):
        # `flash_chunk_gated_delta_rule_bwd` recomputes w internally, and only
        # the transposed g is consumed. Keeping them here only extends their
        # lifetime by ~0.57 GiB/card at 8K/CP=2 (0.8B).
        ctx.save_for_backward(
            q_n, k_n, v, g_cumsum.transpose(1, 2).contiguous(), beta, A, h0
        )
        ctx.q_rstd = q_rstd
        ctx.k_rstd = k_rstd
        ctx.scale = float(scale)
        ctx.cp_context = cp_context
        ctx.chunk_size = int(chunk_size)
        ctx.cu = cu
        ctx.chunk_idx = ci
        return o

    @staticmethod
    def backward(ctx, do):
        from fla.ops.cp.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu_pre_process

        from vime_plugins.models.gdn.fla_npu import flash_chunk_gated_delta_rule_bwd

        q, k, v, g, beta, A, h0 = ctx.saved_tensors
        cu = ctx.cu
        cp_context = ctx.cp_context
        chunk_size = ctx.chunk_size

        do_bh = do  # the backward helper transposes do internally

        # fla_npu expects per-chunk-size chunk-index metadata (a dict), because
        # recompute_w_u / bwd_dv_local / bwd_dhu may use different block sizes.
        from fla_npu.ops.ascendc._aclnn_ctypes import (
            _chunk_indices_from_cu_seqlens as _ci,
        )

        ci_dict = {str(s): _ci(cu, s) for s in (32, 64, 128, chunk_size)}

        def dht_provider(*, q, k, w, do, dv, g, scale, chunk_size):
            res = chunk_gated_delta_rule_bwd_dhu_pre_process(
                q=q.transpose(1, 2).contiguous(),
                k=k.transpose(1, 2).contiguous(),
                w=w.transpose(1, 2).contiguous(),
                do=do.transpose(1, 2).contiguous(),
                dv=dv.transpose(1, 2).contiguous(),
                g=g.transpose(1, 2).contiguous(),
                scale=scale,
                cu_seqlens=cu,
                context=cp_context,
                chunk_size=chunk_size,
            )
            dht = res[0] if isinstance(res, (tuple, list)) else res
            if dht is not None and dht.dtype != q.dtype:
                dht = dht.to(q.dtype)
            try:
                import torch.distributed as _d

                _r = _d.get_rank(cp_context.group)
                _m = 0.0 if dht is None else float(dht.abs().max())
                print(f"[cp] rank={_r} dht is None={dht is None} absmax={_m:.3e}", flush=True)
            except Exception as _e:  # pragma: no cover
                print(f"[cp] dht debug failed: {_e}", flush=True)
            return dht

        dq, dk, dv, db, dg, _dh0 = flash_chunk_gated_delta_rule_bwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A=A,
            scale=ctx.scale,
            do=do_bh,
            cu_seqlens=None,
            cu_seqlens_list=cu,
            chunk_indices=None,
            chunk_indices_list=ci_dict,
            chunk_size=chunk_size,
            initial_state=h0,
            cp_dht_provider=dht_provider,
        )
        from fla_npu.ops.triton import l2norm_bwd as _l2norm_bwd

        if getattr(ctx, "q_rstd", None) is not None:
            dq = _l2norm_bwd(ctx.saved_tensors[0], ctx.q_rstd, dq)
        if getattr(ctx, "k_rstd", None) is not None:
            dk = _l2norm_bwd(ctx.saved_tensors[1], ctx.k_rstd, dk)
        return dq, dk, dv, dg, db, None, None, None


def flash_gated_delta_rule_cp(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    cp_context=None,
    chunk_size: int = 64,
):
    """CP forward (differentiable) for one GDN layer on the local shard."""
    if scale is None:
        scale = k.shape[-1] ** -0.5
    return CPGatedDeltaRuleFunction.apply(
        q, k, v, g, beta, float(scale), cp_context, int(chunk_size)
    ), None