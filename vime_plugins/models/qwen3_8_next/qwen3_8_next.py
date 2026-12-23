"""Qwen3.8-Next block spec: the GPT decoder with Qwen3.8-Next hyper-connections.

Every block layernorm is dropped: the checkpoint has none (each HC's ``hc_norm`` is the
pre-block norm), and a leftover norm would load at init values.

Unlike miles (which passes this spec via ``--spec`` plus a ``--custom-model-provider-path``
hook installer), vime's spec function returns a model provider closure -- the pattern
``vime.backends.megatron_utils.model_provider`` uses for VLM models -- so the PLE
n-gram context hooks are installed on the built model in the same breath.
"""

import copy
import inspect
from contextlib import nullcontext

import torch
from megatron.core.extensions.transformer_engine import TEColumnParallelLinear
from megatron.core.models.gpt import GPTModel
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_block import get_num_layers_to_build
from megatron.core.transformer.transformer_layer import get_transformer_layer_offset

from ..hf_attention import _load_hf_config
from ..qwen3_5 import _get_text_config
from .gdn import ReplicatedGDNAttention as Qwen35LinearAttention
from .hyper_connection import Qwen38NextHCHeadContraction, Qwen38NextHyperConnection, Qwen38NextPLEHyperConnection
from .model_provider import _install_ple_context_hooks
from .ops.attention import Qwen38NextAttention


def _hc_spec(*, with_ple: bool = False):
    """The attention-site HC on the PLE layer also owns the PLE module.

    PLE's increment lands on the widened residual before the read gate, and the HC
    state is PLE's query.
    """
    return ModuleSpec(module=Qwen38NextPLEHyperConnection if with_ple else Qwen38NextHyperConnection)


def _strip_block_layernorms(layer_spec):
    """Replace the fused-layernorm qkv with a plain TE linear, and drop pre_mlp_layernorm."""
    submodules = layer_spec.submodules
    attn = submodules.self_attention
    if getattr(attn, "submodules", None) is not None and hasattr(
        attn.submodules, "linear_qkv"
    ):  # config-access-exempt: attention specs differ in submodule layout
        attn.submodules.linear_qkv = TEColumnParallelLinear
    submodules.input_layernorm = IdentityOp
    submodules.pre_mlp_layernorm = IdentityOp


class Qwen38NextLinearAttention(Qwen35LinearAttention):
    """Qwen3.5's gated-delta-net wrapper with its input layernorm removed.

    The attention HC's ``hc_norm`` already normalises the GDN input. Identity rather
    than deletion keeps ``hf_forward`` inherited unchanged.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.input_layernorm = torch.nn.Identity()


def _apply_qwen3_8_next_config(config, text_config) -> None:
    """Put the Qwen3.8-Next fields on a TransformerConfig built from argparse.

    Megatron has no CLI flags for them; mirrors the Qwen3.8-Next checkpoint converter's
    config building.
    """
    config.enable_hyper_connections = True
    config.num_residual_streams = text_config.hc_count
    config.qwen3_8_next_hc_lowrank = text_config.hc_lowrank

    # the native config keeps ple_layer_ids sorted, unique and 1-based
    config.qwen3_8_next_ple_layer_ids = [i - 1 for i in text_config.ple_layer_ids]
    config.qwen3_8_next_ple_embed_dim = text_config.ple_embed_dim
    config.qwen3_8_next_ngram_size = text_config.ngram_size
    config.qwen3_8_next_heads_per_ngram = text_config.heads_per_ngram
    config.qwen3_8_next_ngram_vocab_size_base = text_config.ngram_vocab_size_base
    config.qwen3_8_next_split_ngram_parts = text_config.split_ngram_parts
    config.qwen3_8_next_ple_conv_kernel_size = text_config.ple_conv_kernel_size
    config.qwen3_8_next_eos_token_id = text_config.eos_token_id

    config.qwen3_8_next_indexer_budget = text_config.indexer_budget
    config.qwen3_8_next_indexer_compress_ratio = text_config.indexer_compress_ratio
    config.qwen3_8_next_indexer_n_heads = text_config.indexer_n_heads
    config.qwen3_8_next_indexer_head_dim = text_config.indexer_head_dim
    config.qwen3_8_next_indexer_kv_heads = text_config.indexer_kv_heads


def _assert_hyper_connection_slots() -> None:
    """Qwen3.8-Next needs the hyper-connection spec slots on Megatron itself.

    The layer slots (``TransformerLayerSubmodules.self_attention_hyper_connection`` /
    ``mlp_hyper_connection``) and the ``HyperConnectionTransformerLayer`` class ship
    with Megatron's mHC support; the block-spec ``hc_head_contraction`` slot is the
    radixark/Megatron-LM#89 delta. Fail loudly rather than silently training a
    model without hyper-connections.
    """
    from megatron.core.transformer.transformer_block import TransformerBlockSubmodules
    from megatron.core.transformer.transformer_layer import TransformerLayerSubmodules

    missing = [
        name
        for name in ("self_attention_hyper_connection", "mlp_hyper_connection")
        if not hasattr(TransformerLayerSubmodules, name)
    ]
    if not hasattr(TransformerBlockSubmodules, "hc_head_contraction"):
        missing.append("hc_head_contraction (block spec)")
    if missing:
        raise RuntimeError(
            "This Megatron build lacks the hyper-connection spec slots required by "
            f"Qwen3.8-Flash-Next: {missing}. The layer slots ship with Megatron's "
            "mHC support; hc_head_contraction is the radixark/Megatron-LM#89 delta "
            "(NPU: apply the hyper-connection patch from docker/npu_patch on top "
            "of the pinned Megatron commit) before training Qwen3.8-Flash-Next."
        )


def _build_qwen3_8_next_block_spec(args, config, vp_stage=None):
    """Transformer block spec for Qwen3.8-Next."""
    hf_config = _load_hf_config(args.hf_checkpoint)
    text_config = _get_text_config(hf_config)

    _apply_qwen3_8_next_config(config, text_config)
    config.qwen3_8_next_hf_checkpoint = args.hf_checkpoint

    if getattr(
        config, "virtual_pipeline_model_parallel_size", None
    ):  # config-access-exempt: Megatron configs set virtual pipeline size only when enabled
        raise NotImplementedError(
            "Qwen3.8-Next + interleaved pipeline parallelism is unverified: "
            "megatron/core/pipeline_parallel/schedules.py widens every intermediate "
            "P2P buffer uniformly on the VPP path and flags its own logic as "
            "simplified. Run with --num-layers-per-virtual-pipeline-stage unset."
        )

    if not args.num_experts:
        config.moe_layer_freq = [0] * config.num_layers

    kwargs = {"use_transformer_engine": True}
    if vp_stage is not None:
        kwargs["vp_stage"] = vp_stage
    transformer_layer_spec = get_gpt_decoder_block_spec(config, **kwargs)

    # fail fast if Megatron lacks the hyper-connection spec slots (radixark#89)
    _assert_hyper_connection_slots()
    from megatron.core.transformer.transformer_layer import HyperConnectionTransformerLayer

    assert config.pipeline_model_parallel_layout is None, "not support this at the moment"

    num_layers_to_build = get_num_layers_to_build(config, vp_stage=vp_stage)
    offset = get_transformer_layer_offset(config, vp_stage=vp_stage)

    # the native config labels every layer linear_attention or indexed_attention (QSA)
    layer_types = text_config.layer_types

    ple_here = [i for i in config.qwen3_8_next_ple_layer_ids if offset <= i < offset + num_layers_to_build]
    if ple_here and offset > 0:
        raise NotImplementedError(
            f"PLE layers {ple_here} landed on pipeline stage starting at layer {offset}, "
            "not the first stage. PLE hashes input token ids, which are only available "
            "where the embedding is; a later stage has hidden states and nothing to hash."
        )

    for layer_id in range(num_layers_to_build):
        global_layer_id = layer_id + offset
        layer_spec = copy.deepcopy(transformer_layer_spec.layer_specs[layer_id])
        layer_spec.module = HyperConnectionTransformerLayer

        with_ple = global_layer_id in config.qwen3_8_next_ple_layer_ids
        layer_spec.submodules.self_attention_hyper_connection = _hc_spec(with_ple=with_ple)
        layer_spec.submodules.mlp_hyper_connection = _hc_spec()

        if layer_types[global_layer_id] == "linear_attention":
            layer_spec.submodules.self_attention = ModuleSpec(
                module=Qwen38NextLinearAttention,
                params={"args": args},
            )
        else:
            layer_spec.submodules.self_attention = ModuleSpec(
                module=Qwen38NextAttention,
                params=dict(layer_spec.submodules.self_attention.params or {}),
                submodules=layer_spec.submodules.self_attention.submodules,
            )

        _strip_block_layernorms(layer_spec)
        transformer_layer_spec.layer_specs[layer_id] = layer_spec

    transformer_layer_spec.hc_head_contraction = ModuleSpec(module=Qwen38NextHCHeadContraction)

    transformer_layer_spec.layer_norm = IdentityOp

    return transformer_layer_spec


def get_qwen3_8_next_spec(args, config, vp_stage=None):
    """Spec entry point: builds the block spec, returns a model provider.

    Returning a provider (rather than a bare block spec) lets the plugin install the
    PLE n-gram context hooks on the constructed ``GPTModel`` -- vime's provider
    closure pattern. Use via ``--spec vime_plugins.models.qwen3_8_next.qwen3_8_next get_qwen3_8_next_spec``.
    """
    transformer_layer_spec = _build_qwen3_8_next_block_spec(args, config, vp_stage=vp_stage)

    # Mirror vime's own GPTModel construction: fp8_param_gather builds inside
    # transformer_engine's fp8_model_init (a no-op context otherwise).
    build_model_context = nullcontext
    build_model_context_args = {}
    if getattr(args, "fp8_param_gather", False):
        from transformer_engine.pytorch import fp8_model_init

        build_model_context = fp8_model_init
        build_model_context_args["enabled"] = True
        if "preserve_high_precision_init_val" in inspect.signature(fp8_model_init).parameters:
            build_model_context_args["preserve_high_precision_init_val"] = True

    def model_provider(
        pre_process: bool = True,
        post_process: bool = True,
        vp_stage: int | None = None,
    ) -> GPTModel:
        kwargs = {
            "config": config,
            "transformer_layer_spec": transformer_layer_spec,
            "vocab_size": args.padded_vocab_size,
            "max_sequence_length": args.max_position_embeddings,
            "pre_process": pre_process,
            "post_process": post_process,
            "fp16_lm_cross_entropy": args.fp16_lm_cross_entropy,
            "parallel_output": True,
            "share_embeddings_and_output_weights": not args.untie_embeddings_and_output_weights,
            "position_embedding_type": args.position_embedding_type,
            "rotary_percent": args.rotary_percent,
            "rotary_base": args.rotary_base,
            "rope_scaling": args.use_rope_scaling,
        }
        if vp_stage is not None:
            kwargs["vp_stage"] = vp_stage
        with build_model_context(**build_model_context_args):
            model = GPTModel(**kwargs)
        _install_ple_context_hooks(model)
        return model

    return model_provider
