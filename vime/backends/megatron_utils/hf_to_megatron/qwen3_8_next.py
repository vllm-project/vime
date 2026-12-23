from __future__ import annotations

import re

import torch

from .common import SafetensorReader, strip_mcore_wrappers
from .qwen3_5 import qwen3_5_hf_tensor

# Model-level HC head contraction (doubles as the final norm: the checkpoint has no
# separate final layernorm). HF ``Qwen4ExpForConditionalGeneration`` names it
# ``model.language_model.hyper_connection_mixer.*``.
_HEAD_CONTRACTION_MAPPING = {
    "decoder.hc_head_contraction.hc_norm_weight": "model.language_model.hyper_connection_mixer.hc_norm.weight",
    "decoder.hc_head_contraction.input_mix_weight_down": "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
    "decoder.hc_head_contraction.input_mix_weight_up": "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
}

# Per-layer Qwen3.8-Next-only names (hyper-connections, PLE, QSA indexer). Everything
# else (GDN linear attention, QSA-layer fused qkv, MoE, embeddings) is Qwen3.5-shaped
# and delegates to ``qwen3_5_hf_tensor``.
#
# The 102GB PLE n-gram table and its hash metadata are deliberately NOT mapped here:
# they are not Megatron parameters (host-resident, TP-row-sharded, frozen) and are
# read straight from the HF safetensors on first use (see
# vime_plugins/models/qwen3_8_next/ops/ple.py).
_OTHER_MAPPING = {
    # mcore's self_attention_hyper_connection slot is attn_hyper_connection in HF
    "self_attention_hyper_connection.hc_norm_weight": "attn_hyper_connection.hc_norm.weight",
    "self_attention_hyper_connection.input_mix_weight_down": "attn_hyper_connection.input_mix_weight_down.weight",
    "self_attention_hyper_connection.input_mix_weight_up": "attn_hyper_connection.input_mix_weight_up.weight",
    "self_attention_hyper_connection.block_inject_weight": "attn_hyper_connection.block_inject_weight.weight",
    "mlp_hyper_connection.hc_norm_weight": "mlp_hyper_connection.hc_norm.weight",
    "mlp_hyper_connection.input_mix_weight_down": "mlp_hyper_connection.input_mix_weight_down.weight",
    "mlp_hyper_connection.input_mix_weight_up": "mlp_hyper_connection.input_mix_weight_up.weight",
    "mlp_hyper_connection.block_inject_weight": "mlp_hyper_connection.block_inject_weight.weight",
    "self_attention_hyper_connection.ple.key_proj.weight": "ple.key_proj.weight",
    "self_attention_hyper_connection.ple.value_proj.weight": "ple.value_proj.weight",
    "self_attention_hyper_connection.ple.conv1d_weight": "ple.conv1d.weight",
    "self_attention_hyper_connection.ple.norm_conv": "ple.norm_conv.weight",
    "self_attention_hyper_connection.ple.norm_key": "ple.norm_key.weight",
    "self_attention_hyper_connection.ple.norm_query": "ple.norm_query.weight",
    "self_attention.indexer.index_qk_proj.weight": "self_attn.indexer.index_qk_proj.weight",
    # plain nn.Parameters on the mcore side; HF wraps each in a submodule
    "self_attention.indexer.q_layernorm": "self_attn.indexer.q_layernorm.weight",
    "self_attention.indexer.k_layernorm": "self_attn.indexer.k_layernorm.weight",
}


def qwen3_8_next_hf_tensor(name: str, reader: SafetensorReader, hf_config) -> torch.Tensor:
    """Return the full, unsharded MCore tensor for a Qwen3.8-Next parameter name.

    Replaces miles' mbridge ``Qwen38NextBridge``: the weight-name mapping is the same,
    but expressed through vime's ``hf_to_megatron`` converter interface.
    """

    name = strip_mcore_wrappers(name)

    if name in _HEAD_CONTRACTION_MAPPING:
        return reader.get_tensor(_HEAD_CONTRACTION_MAPPING[name])

    layer_match = re.fullmatch(r"decoder\.layers\.(\d+)\.(.+)", name)
    if layer_match:
        layer_idx, rest = layer_match.groups()
        if rest in _OTHER_MAPPING:
            hf_layer_prefix = f"model.language_model.layers.{layer_idx}"
            return reader.get_tensor(f"{hf_layer_prefix}.{_OTHER_MAPPING[rest]}")

    # No block or final layernorms exist in the checkpoint (each HC's hc_norm is the
    # pre-block norm and the head contraction's hc_norm is the final norm); the spec
    # builds IdentityOps there, so those names are never requested.
    return qwen3_5_hf_tensor(name, reader, hf_config)
