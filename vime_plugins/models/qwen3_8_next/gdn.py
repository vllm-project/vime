"""Qwen3.8-Next runs its GDN through the HF-attention shim, either fused
TP-sharded (``gdn/qwen3_5_tp.py``, the ``fla_npu`` AscendC path on NPU, like
Qwen3.5/3.6) or replicated on every TP rank with the HF layout (the ``fla``
GPU path, default).

Ported from miles' ``qwen3_8_next/gdn.py``. Differences to miles:
kernel dispatch goes through vime's ``qwen_gdn_backend.get_chunk_gated_delta_rule``
(``fla`` / ``fla_npu`` / ``flashqla``), so Ascend NPU picks up the
flash-linear-attention-npu AscendC kernels via ``--qwen-gdn-backend fla_npu``
(see ``vime_plugins/models/gdn/fla_npu.py``); device selection uses vime's
accelerator abstraction instead of ``torch.cuda``; GDN context parallelism is
not supported (vime's GDN path has no CP context).

Upstream's ``gdn/fla_npu.flash_gated_delta_rule`` is head-first ([B, H, T, K])
and takes no recurrent-state kwargs (its fused-TP caller matches that
contract); this model's replicated GDN keeps the fla contract ([B, T, H, K]
plus ``initial_state`` / ``output_final_state`` passed unconditionally by all
model callers), so the ``fla_npu`` backend is dispatched through the
fla-compatible adapter below instead of ``get_chunk_gated_delta_rule``.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.activations import ACT2FN

from vime.utils import accelerator

try:
    from fla.modules import FusedRMSNormGated, ShortConvolution
except ImportError:
    pass

from ..qwen3_5 import Attention as Qwen35Attention
from ..qwen3_5 import _get_text_config
from ..qwen_gdn_backend import get_chunk_gated_delta_rule


def _get_flacompat_chunk_gated_delta_rule(backend: str):
    """Dispatch like ``qwen_gdn_backend.get_chunk_gated_delta_rule`` but expose
    the fla call contract for the ``fla_npu`` backend.

    The AscendC kernels are head-first; the adapter translates from the fla
    [B, T, H, D] contract at this boundary (grads flow back through the
    transposes) and accepts ``initial_state`` / ``output_final_state`` for
    call-site signature compatibility, rejecting anything beyond the
    no-recurrent-state defaults loudly.
    """
    if backend != "fla_npu":
        return get_chunk_gated_delta_rule(backend)

    from ..gdn.fla_npu import flash_gated_delta_rule

    def _chunk_gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        scale=None,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=None,
        chunk_size=64,
        initial_state=None,
        output_final_state=False,
    ):
        if initial_state is not None:
            raise NotImplementedError("fla_npu flash_gated_delta_rule does not support initial_state.")
        if output_final_state:
            raise NotImplementedError("fla_npu flash_gated_delta_rule does not support output_final_state.")
        return flash_gated_delta_rule(
            q.transpose(1, 2).contiguous(),
            k.transpose(1, 2).contiguous(),
            v.transpose(1, 2).contiguous(),
            g=g,
            beta=beta,
            scale=scale,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
        )

    return _chunk_gated_delta_rule


# Adapted from Qwen3NextGatedDeltaNet but with separate in_proj_qkv and in_proj_z
class ReplicatedGatedDeltaNet(nn.Module):
    """
    Qwen3.5 GatedDeltaNet with varlen support.
    Unlike Qwen3Next which uses a combined in_proj_qkvz, Qwen3.5 uses
    separate in_proj_qkv (for Q,K,V) and in_proj_z (for Z).
    """

    def __init__(self, config, layer_idx: int, args=None):
        super().__init__()
        self.gdn_backend = getattr(args, "qwen_gdn_backend", "fla")
        self.chunk_gated_delta_rule = _get_flacompat_chunk_gated_delta_rule(self.gdn_backend)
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
        # Qwen3.8-Next gates the output norm with sigmoid while hidden_act stays silu
        self.output_gate_activation = config.output_gate_type or config.hidden_act
        self.layer_norm_epsilon = config.rms_norm_eps

        # QKV
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = ShortConvolution(
            hidden_size=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
        )

        # Separate projections for QKV and Z (unlike Qwen3Next which combines QKVZ)
        projection_size_qkv = self.key_dim * 2 + self.value_dim
        projection_size_z = self.value_dim
        self.in_proj_qkv = nn.Linear(self.hidden_size, projection_size_qkv, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, projection_size_z, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)

        # time step projection
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))

        A = torch.empty(self.num_v_heads).uniform_(0, 16)
        # Qwen3.5 ships A_log in fp32; Qwen3.6 reverted the HF weight to bf16.
        # We still hold it in fp32 here for engineering simplicity -- this matches
        # the rollout implementation, which also keeps A_log in fp32 regardless
        # of the HF dtype.
        self.A_log = nn.Parameter(torch.log(A).to(torch.float32))

        # HF stores this norm in fp32, but unlike A_log its precision impact is
        # negligible and the rollout side runs it in bf16 -- follow config.dtype
        # (bf16) to stay equivalent to rollout.
        self.norm = FusedRMSNormGated(
            self.head_v_dim,
            eps=self.layer_norm_epsilon,
            activation=self.output_gate_activation,
            device=accelerator.current_device(),
            dtype=config.dtype if config.dtype is not None else torch.get_default_dtype(),
        )

        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor = None,
    ):
        batch_size, seq_len, _ = hidden_states.shape

        # Projections (flat layout: [Q_all, K_all, V_all])
        mixed_qkv = self.in_proj_qkv(hidden_states)
        z = self.in_proj_z(hidden_states)
        z = z.reshape(batch_size, seq_len, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        # Convolution on the flat QKV
        mixed_qkv, _ = self.conv1d(
            x=mixed_qkv,
            cu_seqlens=cu_seqlens,
        )

        # Split into Q, K, V (flat split, matching HF layout)
        query, key, value = torch.split(
            mixed_qkv,
            [self.key_dim, self.key_dim, self.value_dim],
            dim=-1,
        )
        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

        beta = b.sigmoid()
        # If the model is loaded in fp16, without the .float() here, A might be -inf
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        if self.num_v_heads // self.num_k_heads > 1:
            query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

        if self.gdn_backend == "flashqla":
            query = query.contiguous()
            key = key.contiguous()
            value = value.contiguous()
            g = g.contiguous()
            beta = beta.contiguous()

        core_attn_out, _ = self.chunk_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu_seqlens,
        )

        z_shape_og = z.shape
        # reshape input data into 2D tensor
        core_attn_out = core_attn_out.reshape(-1, core_attn_out.shape[-1])
        z = z.reshape(-1, z.shape[-1])
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(z_shape_og)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)

        output = self.out_proj(core_attn_out)
        return output


class ReplicatedGDNAttention(Qwen35Attention):
    """Qwen3.5 GDN attention wrapper dispatching Qwen3.8-Next's GDN implementation.

    Mirrors Qwen3.5/3.6: ``--qwen-gdn-implementation fused_tp`` builds the
    fused TP-sharded GDN (``gdn/qwen3_5_tp.py``), the layout the ``fla_npu``
    AscendC kernels run on NPU; the default replicated GDN
    (``ReplicatedGatedDeltaNet`` below) keeps the HF layout with the ``fla``
    kernels so the checkpoint weights load verbatim.
    """

    def __init__(
        self,
        args,
        config,
        layer_number: int,
        cp_comm_type: str = "p2p",
        pg_collection=None,
        name: str | None = None,
        # newer Megatron TransformerLayer (e.g. ae76c60e) passes these to every
        # attention build; neither GDN implementation has MTP-specific behaviour.
        is_mtp_layer: bool = False,
        pp_layer_offset=None,
    ):
        # GDN implementation dispatch mirrors Qwen3.5/3.6 (qwen3_5.Attention):
        # --qwen-gdn-implementation fused_tp makes the base __init__ build the
        # fused TP-sharded GDN (gdn/qwen3_5_tp.py), the layout the fla_npu
        # AscendC kernels run on NPU; the default replicated GDN built there as
        # a throwaway is replaced by ReplicatedGatedDeltaNet right below (the
        # HF-layout fla/GPU path). Replicated + fla_npu is rejected loudly by
        # the base's throwaway guard (fla_npu requires fused_tp).
        super().__init__(
            args,
            config,
            layer_number,
            cp_comm_type,
            pg_collection,
        )
        # Qwen3.5 is a VLM model with nested text_config
        self.hf_config = _get_text_config(self.hf_config)
        self.hf_config._attn_implementation = "flash_attention_2"

        if getattr(args, "qwen_gdn_implementation", "replicated") != "fused_tp":
            self.linear_attn = ReplicatedGatedDeltaNet(self.hf_config, self.hf_layer_idx, args=args)
