"""Fused TP-sharded Qwen3.5 GDN module (opt-in via ``--qwen-gdn-implementation fused_tp``).

This module keeps the self-developed TP-sharded GatedDeltaNet: unlike the
replicated HF-style wrapper in ``qwen3_5.py``, all fused weights
(``in_proj`` q/k/v/z/b/a rows, ``conv1d`` q/k/v rows) are physical TP shards
whose sub-matrices are each sharded by head. The standard weight-pipeline
files consume the generic ``partition_sections`` attribute (the same
mechanism Megatron's native sharded GDN uses), so no weight code needs to
know about this module's layout.

Backend differences (kernel, conv/norm companions, head-first layout) are
resolved once in ``__init__`` from ``--qwen-gdn-backend``; ``forward`` reads
only the resulting capability flags.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from megatron.core import parallel_state
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
from megatron.core.utils import divide, init_method_normal
from transformers.activations import ACT2FN

from vime.utils import accelerator

from ..qwen_gdn_backend import get_chunk_gated_delta_rule

try:
    from fla.modules import FusedRMSNormGated, ShortConvolution
except ImportError:
    FusedRMSNormGated = None
    ShortConvolution = None


def _fused_tp_sharded_factory(
    param,
    key,
    part_names,
    local_part_sizes,
    *,
    tp_rank,
    tp_size,
    dp_cp_rank,
    sharded_offsets=(),
):
    """Build a ShardedTensorFactory for a fused GDN weight.

    The fused ``in_proj.weight`` (q/k/v/z/b/a rows) and ``conv1d.weight``
    (q/k/v rows) are stored physically as one local tensor whose
    sub-matrices are each TP-sharded by head, so no uniform contiguous
    sharding (what Megatron derives from param attributes or
    ColumnParallelLinear defaults) can describe them. Following Megatron's
    fused SwiGLU ``linear_fc1`` pattern
    (megatron/core/transformer/mlp.py:apply_swiglu_sharded_factory), the
    factory splits the fused weight into one independently TP-sharded
    checkpoint entry per sub-matrix on save, and cats the loaded chunks back
    into the fused layout on load. ``data`` stays the original parameter, so
    the optimizer's id-based model-state mapping keeps working.
    """
    from megatron.core.dist_checkpointing.mapping import ShardedTensor, ShardedTensorFactory
    from megatron.core.transformer.utils import cat_with_oom_fallback

    prepend_axis_num = len(sharded_offsets)
    tp_axis = prepend_axis_num  # fused rows live on the first tensor axis

    @torch.no_grad()
    def build_fn(key, tensor, replica_id, flattened_range):
        # ``flattened_range`` (flat distributed-optimizer buffers) is ignored,
        # matching Megatron's own fused SwiGLU factory.
        sh_tens = []
        start = 0
        for local_size, part_name in zip(local_part_sizes, part_names, strict=True):
            part = tensor.narrow(0, start, local_size)
            sh_tens.append(
                ShardedTensor.from_rank_offsets(
                    f"{key}.{part_name}",
                    part,
                    *sharded_offsets,
                    (tp_axis, tp_rank, tp_size),
                    replica_id=replica_id,
                    prepend_axis_num=prepend_axis_num,
                )
            )
            start += local_size
        assert start == tensor.shape[0], (
            f"{key}: fused GDN parts {part_names} with local sizes {local_part_sizes} "
            f"do not cover the local rows {tensor.shape[0]}"
        )
        return sh_tens

    return ShardedTensorFactory(
        key,
        param,
        build_fn,
        cat_with_oom_fallback,
        replica_id=(0, 0, dp_cp_rank),
    )


# Adapted from Qwen3NextGatedDeltaNet but with a merged in_proj (qkv/z/b/a)
# and head-sharded TP layout.
class Qwen3_5GatedDeltaNetTP(nn.Module):
    """
    TP-sharded Qwen3.5 GatedDeltaNet with varlen support.

    Unlike the replicated wrapper (separate in_proj_qkv/z/b/a), the four HF
    projections live in one merged ``in_proj`` ColumnParallelLinear whose
    sub-matrices are each TP-sharded by head, and ``conv1d`` q/k/v rows are
    likewise head-sharded.
    """

    def __init__(self, config, layer_idx: int, args=None, megatron_config=None):
        super().__init__()
        # Backend selection: kernel callable, companion norm/conv modules and
        # the input-layout contract used by ``forward``.
        self.gdn_backend = getattr(args, "qwen_gdn_backend", "fla")
        self.chunk_gated_delta_rule = get_chunk_gated_delta_rule(self.gdn_backend)
        if self.gdn_backend == "fla_npu":
            from .fla_npu import QwenStyleRMSNormGated
            from .fla_npu import ShortConvolution as NpuShortConvolution

            norm_module = QwenStyleRMSNormGated
            conv_module = NpuShortConvolution
            self.conv_head_first = True
            self.head_first_qkv = True
            self.require_contiguous = False
        else:
            if FusedRMSNormGated is None or ShortConvolution is None:
                raise ImportError(
                    "Qwen GDN backends 'fla'/'flashqla' require flash-linear-attention. "
                    "Install it with: pip install --no-deps einops 'fla-core==0.5.2' 'flash-linear-attention==0.5.2'"
                )
            norm_module = FusedRMSNormGated
            conv_module = ShortConvolution
            self.conv_head_first = False
            self.head_first_qkv = False
            self.require_contiguous = self.gdn_backend == "flashqla"
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads

        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.layer_idx = layer_idx
        self.activation = config.hidden_act
        self.act = ACT2FN[config.hidden_act]
        # Qwen3.8-Next gates the output norm with sigmoid (output_gate_type)
        # while hidden_act stays silu; Qwen3.5/3.6 have no output_gate_type and
        # keep gating with hidden_act.
        self.output_gate_activation = getattr(config, "output_gate_type", None) or config.hidden_act
        self.layer_norm_epsilon = config.rms_norm_eps

        # --- TP-sharding (tensor parallel) ---
        self.tp_size = parallel_state.get_tensor_model_parallel_world_size()
        if self.tp_size > 1 and not getattr(megatron_config, "sequence_parallel", False):
            raise ValueError("Qwen fused_tp GDN requires --sequence-parallel when tensor parallel size > 1")
        self.num_v_heads_local_tp = divide(self.num_v_heads, self.tp_size)
        self.num_k_heads_local_tp = divide(self.num_k_heads, self.tp_size)
        self.key_dim_local_tp = self.head_k_dim * self.num_k_heads_local_tp
        self.value_dim_local_tp = self.head_v_dim * self.num_v_heads_local_tp

        # QKV conv dimension (TP-local)
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv_dim_local_tp = self.key_dim_local_tp * 2 + self.value_dim_local_tp

        # Head-first conv rows when the conv companion emits them (fla_npu)
        # and the head dims align; conv_head_num is the TP-local head count,
        # or 0 for the flat layout.
        self.conv_head_num = 0
        if self.conv_head_first and self.head_k_dim == self.head_v_dim and self.head_k_dim % 16 == 0:
            self.conv_head_num = 2 * self.num_k_heads_local_tp + self.num_v_heads_local_tp
        conv_kwargs = {"head_num": self.conv_head_num} if self.conv_head_first else {}
        self.conv1d = conv_module(
            hidden_size=self.conv_dim_local_tp,
            bias=False,
            kernel_size=self.conv_kernel_size,
            **conv_kwargs,
        )
        # Full (pre-TP) sub-matrix sizes of the fused GDN weights, declared
        # via the generic partition_sections attribute that the weight
        # pipeline (TP shard, all-gather merge, HF convert) already consumes
        # for fused projections (e.g. Megatron's native GDN in_proj). Also
        # kept as a module-level map keyed by weight suffix so runs whose
        # DDP wrapping drops parameter attributes can recover it.
        self._partition_sections = {
            "conv1d.weight": (self.key_dim, self.key_dim, self.value_dim),  # q, k, v
            "in_proj.weight": (  # qkv: q, k, v, then z, b, a
                self.key_dim,
                self.key_dim,
                self.value_dim,
                self.value_dim,
                self.num_v_heads,
                self.num_v_heads,
            ),
        }
        # conv1d.weight is TP-sharded along dim 0; its q/k/v sub-matrices
        # are each sharded by head independently.
        self.conv1d.weight.tensor_model_parallel = True
        self.conv1d.weight.partition_dim = 0
        self.conv1d.weight.partition_stride = 1
        self.conv1d.weight.partition_sections = self._partition_sections["conv1d.weight"]

        # --- Input projection (merged qkv+z+b+a CPL; the converters cat/split
        # the four HF weights and TP shards each sub-matrix by head) ---
        init_method = getattr(megatron_config, "init_method", init_method_normal(0.02))
        output_init_method = getattr(megatron_config, "output_layer_init_method", init_method_normal(0.02))

        self.in_proj = ColumnParallelLinear(
            self.hidden_size,
            sum(self._partition_sections["in_proj.weight"]),
            config=megatron_config,
            init_method=init_method,
            bias=False,
            gather_output=False,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
            is_expert=False,
        )
        self.in_proj.sequence_parallel = False
        self.in_proj.weight.partition_sections = self._partition_sections["in_proj.weight"]

        # time step projection (TP-local)
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads_local_tp))
        self.dt_bias.tensor_model_parallel = True
        self.dt_bias.partition_dim = 0
        self.dt_bias.partition_stride = 1

        A = torch.empty(self.num_v_heads_local_tp).uniform_(0, 16)
        # Qwen3.8-Next holds A_log in fp32 to match its rollout
        # implementation, which keeps A_log in fp32 regardless of the HF
        # dtype (same policy as the replicated Qwen3.8 GDN);
        # Qwen3.5/3.6 keep the default dtype.
        if getattr(config, "output_gate_type", None) is not None:
            A = A.to(torch.float32)
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log.tensor_model_parallel = True
        self.A_log.partition_dim = 0
        self.A_log.partition_stride = 1

        self.norm = norm_module(
            self.head_v_dim,
            eps=self.layer_norm_epsilon,
            activation=self.output_gate_activation,
            device=accelerator.current_device(),
            dtype=config.dtype if config.dtype is not None else torch.get_default_dtype(),
        )
        # Each TP rank sees different heads; Megatron must SUM their shared norm gradients.
        self.norm.weight.sequence_parallel = getattr(megatron_config, "sequence_parallel", False)

        # --- Output projection (RowParallelLinear) ---
        self.out_proj = RowParallelLinear(
            self.value_dim,  # full input dim; RPL handles the split
            self.hidden_size,
            config=megatron_config,
            init_method=output_init_method,
            bias=False,
            input_is_parallel=True,
            skip_bias_add=True,
            is_expert=False,
        )
        self.out_proj.sequence_parallel = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor = None,
        cp_context=None,
    ):
        batch_size, seq_len, _ = hidden_states.shape

        # Single merged projection: split TP-local output back into qkv,z,b,a.
        merged, _ = self.in_proj(hidden_states)
        qkv_dim = self.key_dim_local_tp * 2 + self.value_dim_local_tp
        z_dim = self.value_dim_local_tp
        ba_dim = self.num_v_heads_local_tp * 2
        mixed_qkv, z, ba = merged.split([qkv_dim, z_dim, ba_dim], dim=-1)
        b, a = ba.chunk(2, dim=-1)

        z = z.reshape(batch_size, seq_len, -1, self.head_v_dim)

        # Convolution on the TP-local QKV; head-first output when conv_head_num > 0.
        if cp_context is not None:
            # fla's conv CP owns the halo exchange for the contiguous layout,
            # but the packed document boundaries still have to reach the kernel:
            # without them a shard that holds several documents convolves across
            # the document switch (measured: first 3 tokens of every document
            # after the first one were wrong).
            _cu_before = None
            mixed_qkv, _ = self.conv1d(
                x=mixed_qkv, cu_seqlens=cu_seqlens, cp_context=cp_context
            )
        else:
            mixed_qkv, _ = self.conv1d(x=mixed_qkv, cu_seqlens=cu_seqlens)

        if self.conv_head_num > 0:
            # Head-first output: leading 2*nk heads are Q+K, trailing nv are V.
            num_k_heads = self.num_k_heads_local_tp
            num_v_heads = self.num_v_heads_local_tp
            q_heads, k_heads, v_heads = mixed_qkv.split(
                (num_k_heads, num_k_heads, num_v_heads),
                dim=1,
            )
            # [B, T, H, D//H] for the downstream [B, T, H, D] contract.
            query = q_heads.transpose(1, 2).contiguous()
            key = k_heads.transpose(1, 2).contiguous()
            value = v_heads.transpose(1, 2).contiguous()
        else:
            # Flat output: split along the last dim, matching HF layout.
            query, key, value = torch.split(
                mixed_qkv,
                [self.key_dim_local_tp, self.key_dim_local_tp, self.value_dim_local_tp],
                dim=-1,
            )
            query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
            key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
            value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

        beta = b.sigmoid()
        # If the model is loaded in fp16, without the .float() here, A might be -inf
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        # GQA: repeat_interleave query/key to match value head count
        if self.num_v_heads // self.num_k_heads > 1:
            query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

        if self.require_contiguous:
            query = query.contiguous()
            key = key.contiguous()
            value = value.contiguous()
            g = g.contiguous()
            beta = beta.contiguous()

        if self.head_first_qkv:
            # head-first kernels expect q/k/v: [B, H, T, D].
            query = query.transpose(1, 2).contiguous()
            key = key.transpose(1, 2).contiguous()
            value = value.transpose(1, 2).contiguous()

        if cp_context is not None and str(getattr(self, "gdn_backend", "")).startswith("fla_npu"):
            # AscendC affine-chain CP: segment summary / merge run on fla_npu
            # kernels, and the local prepare/fwd_h/fwd_o/backward are AscendC.
            from .fla_npu_cp import flash_gated_delta_rule_cp

            core_attn_out, last_recurrent_state = flash_gated_delta_rule_cp(
                query,
                key,
                value,
                g=g,
                beta=beta,
                cp_context=cp_context,
            )
        else:
            kernel_kwargs = {"g": g, "beta": beta, "use_qk_l2norm_in_kernel": True}
            if cp_context is not None:
                kernel_kwargs["cp_context"] = cp_context
            else:
                kernel_kwargs["cu_seqlens"] = cu_seqlens
            core_attn_out, last_recurrent_state = self.chunk_gated_delta_rule(
                query,
                key,
                value,
                **kernel_kwargs,
            )

        z_shape_og = z.shape
        # reshape input data into 2D tensor
        core_attn_out = core_attn_out.reshape(-1, core_attn_out.shape[-1])
        z = z.reshape(-1, z.shape[-1])
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(z_shape_og)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)

        output, _ = self.out_proj(core_attn_out)
        return output

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Describe the true TP layout of the GDN weights for torch_dist.

        Megatron's default handling for a plain ``nn.Module`` reports every
        parameter as replicated across TP, and the fused in_proj/conv1d
        weights match no uniform contiguous sharding either. A checkpoint
        converted at TP=1 would then fail the global shape check (or load
        wrong bytes) when training loads it at TP>1: the converted
        torch_dist path breaks while the direct HF load works. Report the
        real layout instead:
        - ``dt_bias``/``A_log``: uniform TP sharding along dim 0;
        - ``in_proj.weight``/``conv1d.weight``: one independently TP-sharded
          checkpoint entry per fused sub-matrix (see
          ``_fused_tp_sharded_factory``);
        - everything else (``out_proj``, ``norm``): default Megatron handling.
        """
        from megatron.core.dist_checkpointing.mapping import ShardedTensor
        from megatron.core.transformer.utils import ensure_metadata_has_dp_cp_group, sharded_state_dict_default
        from megatron.core.utils import get_pg_rank

        metadata = ensure_metadata_has_dp_cp_group(metadata)
        tp_rank = parallel_state.get_tensor_model_parallel_rank()
        tp_size = parallel_state.get_tensor_model_parallel_world_size()
        dp_cp_rank = get_pg_rank(metadata["dp_cp_group"])
        prepend_axis_num = len(sharded_offsets)

        sharded_state_dict = {}

        # Per-head parameters: uniform TP sharding along dim 0.
        for param_name in ("dt_bias", "A_log"):
            param = getattr(self, param_name)
            key = f"{prefix}{param_name}"
            sharded_state_dict[key] = ShardedTensor.from_rank_offsets(
                key,
                param,
                *sharded_offsets,
                (prepend_axis_num, tp_rank, tp_size),
                replica_id=(0, 0, dp_cp_rank),
                prepend_axis_num=prepend_axis_num,
            )

        # Fused projections: one independently TP-sharded entry per sub-matrix.
        fused = (
            (
                "in_proj",
                ("q", "k", "v", "z", "b", "a"),
                (
                    self.key_dim_local_tp,
                    self.key_dim_local_tp,
                    self.value_dim_local_tp,
                    self.value_dim_local_tp,
                    self.num_v_heads_local_tp,
                    self.num_v_heads_local_tp,
                ),
            ),
            (
                "conv1d",
                ("q", "k", "v"),
                (
                    self.key_dim_local_tp,
                    self.key_dim_local_tp,
                    self.value_dim_local_tp,
                ),
            ),
        )
        for module_name, part_names, local_part_sizes in fused:
            # The fused modules hold exactly one tensor each (no bias); assert
            # so a future change cannot silently drop state from checkpoints.
            extra = [
                name
                for name in getattr(self, module_name).state_dict()
                if name != "weight" and not name.endswith("_extra_state")
            ]
            assert not extra, f"Unexpected state on fused GDN module {module_name}: {extra}"
            weight = getattr(self, module_name).weight
            key = f"{prefix}{module_name}.weight"
            sharded_state_dict[key] = _fused_tp_sharded_factory(
                weight,
                key,
                part_names,
                local_part_sizes,
                tp_rank=tp_rank,
                tp_size=tp_size,
                dp_cp_rank=dp_cp_rank,
                sharded_offsets=sharded_offsets,
            )

        # Everything else (out_proj, norm) keeps the default Megatron handling.
        fused_module_names = {module_name for module_name, _, _ in fused}
        for name, child in self.named_children():
            if child is None or name in fused_module_names:
                continue
            sharded_state_dict.update(
                sharded_state_dict_default(
                    child,
                    f"{prefix}{name}.",
                    sharded_offsets,
                    metadata,
                    tp_group=parallel_state.get_tensor_model_parallel_group(),
                )
            )
        return sharded_state_dict
