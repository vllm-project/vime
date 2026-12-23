import importlib.util
import inspect
import sys
import types
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file

# These mapping tests also run in the CPU CI image, which does not install
# Megatron. In that environment, mount the source package without executing
# megatron_utils' runtime patch initialization.
try:
    _has_megatron = importlib.util.find_spec("megatron.core") is not None
except ModuleNotFoundError:
    _has_megatron = False
if not _has_megatron:
    _megatron_utils = types.ModuleType("vime.backends.megatron_utils")
    _megatron_utils.__path__ = [str(Path(__file__).resolve().parents[1] / "vime/backends/megatron_utils")]
    sys.modules["vime.backends.megatron_utils"] = _megatron_utils

from vime.backends.megatron_utils import megatron_to_hf as megatron_to_hf_module
from vime.backends.megatron_utils.hf_to_megatron import _LOADERS
from vime.backends.megatron_utils.hf_to_megatron.common import SafetensorReader, shard_mcore_tensor
from vime.backends.megatron_utils.hf_to_megatron.deepseek import deepseek_hf_tensor
from vime.backends.megatron_utils.hf_to_megatron.glm import glm4_hf_tensor, glm4_moe_hf_tensor
from vime.backends.megatron_utils.hf_to_megatron.glm5_next import glm5_next_hf_tensor
from vime.backends.megatron_utils.hf_to_megatron.qwen import (
    mimo_hf_tensor,
    minimax_m2_hf_tensor,
    qwen_hf_tensor,
    qwen_moe_hf_tensor,
)
from vime.backends.megatron_utils.hf_to_megatron.qwen3_next import qwen3_next_hf_tensor
from vime.backends.megatron_utils.hf_to_megatron.qwen3_omni import qwen3_omni_hf_tensor
from vime.backends.megatron_utils.hf_to_megatron.qwen3_vl import qwen3_vl_hf_tensor
from vime.backends.megatron_utils.megatron_to_hf import _convert_to_hf_core, convert_to_hf
from vime.backends.megatron_utils.megatron_to_hf.deepseekv3 import convert_deepseekv3_to_hf
from vime.backends.megatron_utils.megatron_to_hf.glm4 import convert_glm4_to_hf
from vime.backends.megatron_utils.megatron_to_hf.glm4moe import convert_glm4moe_to_hf
from vime.backends.megatron_utils.megatron_to_hf.glm5_next import convert_glm5_next_to_hf
from vime.backends.megatron_utils.megatron_to_hf.mimo import convert_mimo_to_hf
from vime.backends.megatron_utils.megatron_to_hf.minimax_m2 import convert_minimax_m2_to_hf
from vime.backends.megatron_utils.megatron_to_hf.qwen2 import convert_qwen2_to_hf
from vime.backends.megatron_utils.megatron_to_hf.qwen3_next import convert_qwen3_next_to_hf
from vime.backends.megatron_utils.megatron_to_hf.qwen3_omni import convert_qwen3_omni_to_hf
from vime.backends.megatron_utils.megatron_to_hf.qwen3_vl import convert_qwen3vl_to_hf
from vime.backends.megatron_utils.megatron_to_hf.qwen3moe import convert_qwen3moe_to_hf

NUM_GPUS = 0


@pytest.mark.parametrize("prefix", ["", "module.module.language_model."])
def test_direct_hf_load_preserves_critic_value_head(tmp_path, monkeypatch, prefix):
    from vime.backends.megatron_utils.hf_to_megatron import common

    norm = torch.arange(4, dtype=torch.float32)
    save_file({"lm_head.weight": torch.ones(8, 4), "model.norm.weight": norm}, tmp_path / "model.safetensors")
    weight = torch.nn.Parameter(torch.full((1, 4), 0.125))
    bias = torch.nn.Parameter(torch.zeros(1))
    backbone = torch.nn.Parameter(torch.zeros(4))
    runtime = types.ModuleType("vime.backends.megatron_utils.update_weight.common")
    # Bias deliberately comes first; the loader must identify its owning head.
    runtime.named_params_and_buffers = lambda args, model: iter(
        [
            (prefix + "output_layer.bias", bias),
            (prefix + "output_layer.weight", weight),
            (prefix + "decoder.final_layernorm.weight", backbone),
        ]
    )
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    monkeypatch.setattr(common, "shard_mcore_tensor", lambda name, tensor, parameter: tensor)

    config = _config("qwen3_moe")
    lookup = Mock(wraps=qwen_moe_hf_tensor)
    common.load_model_hf_weights(_EXPORT_ARGS, [], tmp_path, config, lookup)
    assert [c.args[0] for c in lookup.call_args_list].count(prefix + "output_layer.weight") == 1

    torch.testing.assert_close(weight, torch.full((1, 4), 0.125), rtol=0, atol=0)
    torch.testing.assert_close(bias, torch.zeros(1), rtol=0, atol=0)
    torch.testing.assert_close(backbone, norm, rtol=0, atol=0)


def test_direct_hf_load_does_not_skip_language_model_head_bias(tmp_path, monkeypatch):
    from vime.backends.megatron_utils.hf_to_megatron import common

    tensors = {"output_layer.weight": torch.ones(8, 4), "output_layer.bias": torch.arange(8).float()}
    save_file(tensors, tmp_path / "model.safetensors")
    parameters = {name: torch.nn.Parameter(torch.zeros_like(tensor)) for name, tensor in tensors.items()}
    runtime = types.ModuleType("vime.backends.megatron_utils.update_weight.common")
    runtime.named_params_and_buffers = lambda args, model: iter(parameters.items())
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    monkeypatch.setattr(common, "shard_mcore_tensor", lambda name, tensor, parameter: tensor)
    monkeypatch.setattr(common, "_pad_vocab", lambda args, name, tensor: tensor)

    common.load_model_hf_weights(
        _EXPORT_ARGS, [], tmp_path, _config(), lambda name, reader, config: reader.get_tensor(name)
    )

    for name, tensor in tensors.items():
        torch.testing.assert_close(parameters[name], tensor, rtol=0, atol=0)


def test_direct_hf_load_preserves_fp32_expert_bias(tmp_path, monkeypatch):
    from vime.backends.megatron_utils.hf_to_megatron import common

    expected = torch.tensor([4.015285, -8.030753, 0.100123], dtype=torch.float32)
    key = "model.layers.3.mlp.gate.e_score_correction_bias"
    save_file({key: expected}, tmp_path / "model.safetensors")
    router = torch.nn.Module()
    router.register_buffer("expert_bias", torch.zeros_like(expected))
    router.bfloat16()
    name = "module.module.decoder.layers.3.mlp.router.expert_bias"
    runtime = types.ModuleType("vime.backends.megatron_utils.update_weight.common")
    runtime.named_params_and_buffers = lambda args, model: iter([(name, router.expert_bias)])
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    monkeypatch.setattr(common, "shard_mcore_tensor", lambda name, tensor, parameter: tensor)

    common.load_model_hf_weights(_EXPORT_ARGS, [router], tmp_path, _config("deepseek_v3"), deepseek_hf_tensor)

    assert router.expert_bias.dtype == torch.float32
    torch.testing.assert_close(router.expert_bias, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "name,shape",
    [
        ("self_attention.q_conv1d.weight", (8, 1, 4)),
        ("self_attention.A_log", (4,)),
        ("self_attention.f_a_proj.weight", (4, 8)),
        ("self_attention.indexer.index_kpool_compress_ape", (4, 128)),
        ("self_attention.indexer.index_kpool_compress_gate", (128, 8)),
        ("self_attention.indexer.wq_b.weight", (128, 8)),
        ("self_attention.kv_b_proj.weight", (16, 8)),
        ("hc_attn_fn", (24, 32)),
        ("hc_ffn_base", (24,)),
        ("mlp.experts.linear_fc1.weight287", (16, 8)),
        ("pre_mlp_layernorm.weight", (8,)),
    ],
)
def test_glm5_next_conditional_checkpoint_roundtrip(name, shape):
    parameter = torch.arange(torch.tensor(shape).prod().item(), dtype=torch.float32).reshape(shape)
    full_name = f"module.module.language_model.decoder.layers.43.{name}"
    exported = convert_glm5_next_to_hf(_EXPORT_ARGS, full_name, parameter)
    assert all(key.startswith("model.language_model.layers.43.") for key, _ in exported)
    tensors = dict(exported)
    config = types.SimpleNamespace(text_config=_config("glm5_next_text"))
    restored = glm5_next_hf_tensor(full_name, Reader(**tensors), config)
    torch.testing.assert_close(restored, parameter, rtol=0, atol=0)


class Reader:
    def __init__(self, **tensors):
        self.tensors = tensors

    def __contains__(self, name):
        return name in self.tensors

    def get_tensor(self, name):
        return self.tensors[name]


def _config(model_type="qwen3"):
    return types.SimpleNamespace(
        model_type=model_type,
        hidden_size=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=2,
        num_hidden_layers=2,
        tie_word_embeddings=False,
    )


_EXPORT_ARGS = types.SimpleNamespace(
    kv_channels=2,
    hidden_size=8,
    num_attention_heads=4,
    num_query_groups=2,
    num_layers=2,
    q_lora_rank=None,
    vocab_size=1024,
)


def test_vllm_fp8_weight_transfer_defaults_to_raw_ue8m0_scale(monkeypatch):
    captured = {}
    param = torch.ones(1, dtype=torch.bfloat16)
    monkeypatch.setattr(megatron_to_hf_module, "remove_padding", lambda name, value, vocab_size: value)
    monkeypatch.setattr(
        megatron_to_hf_module,
        "_convert_to_hf_core",
        lambda args, model_name, name, value: [("model.weight", value)],
    )
    monkeypatch.setattr(
        megatron_to_hf_module,
        "quantize_params",
        lambda args, name, tensors, config, transform_ue8m0: captured.setdefault("transform_ue8m0", transform_ue8m0)
        or tensors,
    )

    convert_to_hf(types.SimpleNamespace(vocab_size=1), "qwen3", "model.weight", param, {"quant_method": "fp8"})

    assert captured["transform_ue8m0"] is False
    assert inspect.signature(convert_to_hf).parameters["transform_ue8m0"].default is False


@pytest.mark.unit
@pytest.mark.parametrize(
    ("loader", "exporter", "model_type", "name", "shape"),
    [
        (
            qwen_hf_tensor,
            convert_qwen2_to_hf,
            "qwen3",
            "module.module.decoder.layers.0.self_attention.linear_qkv.weight",
            (16, 8),
        ),
        (
            qwen_moe_hf_tensor,
            convert_qwen3moe_to_hf,
            "qwen3_moe",
            "module.module.decoder.layers.0.mlp.experts.linear_fc1.weight3",
            (12, 8),
        ),
        (
            mimo_hf_tensor,
            convert_mimo_to_hf,
            "mimo",
            "module.module.mtp.layers.0.eh_proj.weight",
            (8, 8),
        ),
        (
            minimax_m2_hf_tensor,
            convert_minimax_m2_to_hf,
            "minimax_m2",
            "module.module.decoder.layers.0.mlp.experts.linear_fc1.weight3",
            (12, 8),
        ),
        (
            deepseek_hf_tensor,
            convert_deepseekv3_to_hf,
            "deepseek_v32",
            "module.module.decoder.layers.0.self_attention.wq_b.weight",
            (256, 8),
        ),
        (
            deepseek_hf_tensor,
            convert_deepseekv3_to_hf,
            "deepseek_v3",
            "module.module.mtp.layers.0.transformer_layer.mlp.experts.linear_fc1.weight3",
            (12, 8),
        ),
        (
            glm4_hf_tensor,
            convert_glm4_to_hf,
            "glm4",
            "module.module.decoder.layers.0.self_attention.linear_qkv.weight",
            (16, 8),
        ),
        (
            glm4_moe_hf_tensor,
            convert_glm4moe_to_hf,
            "glm4_moe",
            "module.module.decoder.layers.0.mlp.shared_experts.linear_fc1.weight",
            (12, 8),
        ),
        (
            qwen3_next_hf_tensor,
            convert_qwen3_next_to_hf,
            "qwen3_next",
            "module.module.decoder.layers.0.self_attention.linear_qkv.weight",
            (24, 8),
        ),
    ],
)
def test_hf_and_megatron_mappings_round_trip(loader, exporter, model_type, name, shape):
    parameter = torch.arange(torch.tensor(shape).prod()).reshape(shape)
    hf_tensors = dict(exporter(_EXPORT_ARGS, name, parameter))
    config = types.SimpleNamespace(
        model_type=model_type,
        hidden_size=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=2,
        num_hidden_layers=2,
        tie_word_embeddings=False,
    )

    loaded = loader(name, Reader(**hf_tensors), config)

    assert torch.equal(loaded, parameter)


@pytest.mark.unit
@pytest.mark.parametrize(
    "name",
    [
        "module.module.language_model.decoder.layers.0.self_attention.linear_qkv.weight",
        "module.module.language_model.decoder.layers.0.mlp.experts.linear_fc1.weight3",
    ],
)
def test_qwen3_omni_language_mapping_round_trip(name):
    parameter = torch.arange(16 * 8).reshape(16, 8)
    tensors = dict(convert_qwen3_omni_to_hf(_EXPORT_ARGS, name, parameter))
    text_config = _config("qwen3_moe")
    text_config.hidden_size = 8
    text_config.num_attention_heads = 4
    text_config.num_key_value_heads = 2
    loaded = qwen3_omni_hf_tensor(
        name,
        Reader(**tensors),
        types.SimpleNamespace(thinker_config=types.SimpleNamespace(text_config=text_config)),
    )
    assert torch.equal(loaded, parameter)


@pytest.mark.unit
def test_qwen3_omni_encoder_mapping_is_replicated():
    parameter = torch.randn(4, 8)
    name = "module.module.audio_model.layers.0.weight"
    tensors = dict(convert_qwen3_omni_to_hf(_EXPORT_ARGS, name, parameter))
    loaded = qwen3_omni_hf_tensor(name, Reader(**tensors), types.SimpleNamespace())
    assert loaded is parameter


@pytest.mark.unit
@pytest.mark.parametrize("mtp_module", ["transformer_layer", "mtp_model_layer"])
@pytest.mark.parametrize(
    ("component", "shape", "hf_suffixes"),
    [
        ("mlp.linear_fc1.layer_norm_weight", (8,), ["post_attention_layernorm.weight"]),
        ("mlp.linear_fc1.weight", (12, 8), ["mlp.gate_proj.weight", "mlp.up_proj.weight"]),
        ("mlp.linear_fc2.weight", (8, 6), ["mlp.down_proj.weight"]),
    ],
)
@pytest.mark.parametrize(
    ("model_type", "hf_prefix"),
    [
        ("mimo", "model.mtp_layers.1"),
        ("deepseek_v3", "model.layers.3"),
        ("glm4_moe", "model.layers.3"),
        ("qwen3_next", "mtp.layers.1"),
        ("qwen3_5_moe", "mtp.layers.1"),
    ],
)
def test_mtp_live_module_names_export_and_load(model_type, hf_prefix, mtp_module, component, shape, hf_suffixes):
    if model_type == "qwen3_next" and component.endswith(".weight"):
        component = component.replace("mlp.", "mlp.experts.") + "3"
        hf_suffixes = [suffix.replace("mlp.", "mlp.experts.3.") for suffix in hf_suffixes]
    parameter = torch.arange(torch.tensor(shape).prod()).reshape(shape)
    name = f"module.module.mtp.layers.1.{mtp_module}.{component}"

    converted = convert_to_hf(_EXPORT_ARGS, model_type, name, parameter)

    assert [key for key, _ in converted] == [f"{hf_prefix}.{suffix}" for suffix in hf_suffixes]
    config = types.SimpleNamespace(
        model_type=model_type,
        hidden_size=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=2,
        num_hidden_layers=2,
        tie_word_embeddings=False,
    )
    loaded = _LOADERS[model_type](name, Reader(**dict(converted)), config)
    assert torch.equal(loaded, parameter)


@pytest.mark.unit
@pytest.mark.parametrize("model_name", ["deepseekv32config", "kimik2config", "glm4moeliteconfig"])
def test_deepseek_family_parameter_updates_use_the_direct_exporter(model_name):
    parameter = torch.randn(8, 8)

    converted = _convert_to_hf_core(
        _EXPORT_ARGS,
        model_name,
        "module.module.decoder.layers.0.self_attention.linear_proj.weight",
        parameter,
    )

    assert len(converted) == 1
    assert converted[0][0] == "model.layers.0.self_attn.o_proj.weight"
    assert converted[0][1] is parameter


@pytest.mark.unit
def test_qwen2_moe_parameter_updates_use_the_moe_exporter():
    parameter = torch.randn(12, 8)

    converted = _convert_to_hf_core(
        _EXPORT_ARGS,
        "qwen2_moe",
        "module.module.decoder.layers.0.mlp.experts.linear_fc1.weight3",
        parameter,
    )

    assert [name for name, _ in converted] == [
        "model.layers.0.mlp.experts.3.gate_proj.weight",
        "model.layers.0.mlp.experts.3.up_proj.weight",
    ]
    assert torch.equal(converted[0][1], parameter[:6])
    assert torch.equal(converted[1][1], parameter[6:])


@pytest.mark.unit
@pytest.mark.parametrize(
    "rest,shape",
    [
        ("input_layernorm.weight", (8,)),
        ("self_attention.linear_q_down_proj.weight", (4, 8)),
        ("self_attention.linear_q_up_proj.weight", (8, 4)),
        ("self_attention.linear_q_up_proj.layer_norm_weight", (4,)),
        ("self_attention.linear_kv_down_proj.weight", (6, 8)),
        ("self_attention.linear_kv_up_proj.weight", (8, 4)),
        ("self_attention.linear_kv_up_proj.layer_norm_weight", (4,)),
        ("self_attention.linear_proj.weight", (8, 8)),
        ("pre_mlp_layernorm.weight", (8,)),
        ("mlp.linear_fc1.weight", (12, 8)),
        ("mlp.linear_fc2.weight", (8, 6)),
        ("mlp.shared_experts.linear_fc1.weight", (12, 8)),
        ("mlp.shared_experts.linear_fc2.weight", (8, 6)),
        ("mlp.experts.linear_fc1.weight3", (12, 8)),
        ("mlp.experts.linear_fc2.weight3", (8, 6)),
        ("mlp.router.weight", (4, 8)),
        ("mlp.router.expert_bias", (4,)),
    ],
)
@pytest.mark.parametrize("mtp", [False, True])
def test_glm_lite_native_mla_and_moe_round_trip(rest, shape, mtp):
    prefix = "mtp.layers.0.transformer_layer" if mtp else "decoder.layers.1"
    name = f"module.module.{prefix}.{rest}"
    parameter = torch.randn(shape)
    exported = _convert_to_hf_core(_EXPORT_ARGS, "glm4moeliteconfig", name, parameter)
    loaded = _LOADERS["glm4_moe_lite"](name, Reader(**dict(exported)), _config("glm4_moe_lite"))
    assert torch.equal(loaded, parameter)


@pytest.mark.unit
@pytest.mark.parametrize(
    "rest,hf_rest,shape",
    [
        ("eh_proj.weight", "eh_proj.weight", (8, 16)),
        ("enorm.weight", "enorm.weight", (8,)),
        ("hnorm.weight", "hnorm.weight", (8,)),
        ("final_layernorm.weight", "shared_head.norm.weight", (8,)),
    ],
)
def test_glm_lite_native_mtp_projection_and_norm_round_trip(rest, hf_rest, shape):
    name = f"module.module.mtp.layers.0.{rest}"
    parameter = torch.randn(shape)
    exported = _convert_to_hf_core(_EXPORT_ARGS, "glm4moeliteconfig", name, parameter)
    assert [key for key, _ in exported] == [f"model.layers.{_EXPORT_ARGS.num_layers}.{hf_rest}"]
    loaded = _LOADERS["glm4_moe_lite"](name, Reader(**dict(exported)), _config("glm4_moe_lite"))
    assert torch.equal(loaded, parameter)


@pytest.mark.unit
def test_qwen_and_llama_share_the_basic_qkv_mapping():
    q = torch.arange(16).view(4, 4)
    k = torch.arange(8).view(2, 4) + 100
    v = torch.arange(8).view(2, 4) + 200
    reader = Reader(
        **{
            "model.layers.3.self_attn.q_proj.weight": q,
            "model.layers.3.self_attn.k_proj.weight": k,
            "model.layers.3.self_attn.v_proj.weight": v,
        }
    )

    loaded = qwen_hf_tensor(
        "module.module.decoder.layers.3.self_attention.linear_qkv.weight",
        reader,
        _config(),
    )

    assert torch.equal(loaded, torch.cat((q, k, v)))
    assert _LOADERS["qwen3"] is _LOADERS["llama"] is qwen_hf_tensor


@pytest.mark.unit
def test_qwen_moe_merges_one_global_expert():
    gate = torch.randn(4, 3)
    up = torch.randn(4, 3)
    reader = Reader(
        **{
            "model.layers.1.mlp.experts.9.gate_proj.weight": gate,
            "model.layers.1.mlp.experts.9.up_proj.weight": up,
        }
    )

    loaded = qwen_moe_hf_tensor(
        "module.module.decoder.layers.1.mlp.experts.linear_fc1.weight9",
        reader,
        _config(),
    )

    assert torch.equal(loaded, torch.cat((gate, up)))


@pytest.mark.unit
def test_deepseek_mapping_handles_kimi_and_dsa_layouts():
    mla = torch.randn(8, 4)
    kimi = deepseek_hf_tensor(
        "module.module.decoder.layers.0.self_attention.linear_kv_down_proj.weight",
        Reader(**{"model.layers.0.self_attn.kv_a_proj_with_mqa.weight": mla}),
        _config("kimi_k2"),
    )
    assert kimi is mla

    dsa = torch.arange(128 * 2).view(128, 2)
    reordered = deepseek_hf_tensor(
        "module.module.decoder.layers.0.self_attention.wk.weight",
        Reader(**{"model.layers.0.self_attn.indexer.wk.weight": dsa}),
        _config("glm_moe_dsa"),
    )
    assert torch.equal(reordered, torch.cat((dsa[64:], dsa[:64])))


@pytest.mark.unit
def test_glm_dense_and_moe_mtp_use_native_mappings():
    fused = torch.randn(8, 4)
    dense = glm4_hf_tensor(
        "module.module.decoder.layers.1.mlp.linear_fc1.weight",
        Reader(**{"model.layers.1.mlp.gate_up_proj.weight": fused}),
        _config("glm4"),
    )
    assert dense is fused

    mtp = torch.randn(4, 4)
    moe = glm4_moe_hf_tensor(
        "module.module.mtp.layers.0.eh_proj.weight",
        Reader(**{"model.layers.2.eh_proj.weight": mtp}),
        _config("glm4_moe"),
    )
    assert moe is mtp

    gate = torch.randn(4, 3)
    up = torch.randn(4, 3)
    shared = glm4_moe_hf_tensor(
        "module.module.decoder.layers.0.mlp.shared_experts.linear_fc1.weight",
        Reader(
            **{
                "model.layers.0.mlp.shared_experts.gate_proj.weight": gate,
                "model.layers.0.mlp.shared_experts.up_proj.weight": up,
            }
        ),
        _config("glm4_moe"),
    )
    assert torch.equal(shared, torch.cat((gate, up)))


@pytest.mark.unit
def test_minimax_and_mimo_keep_their_small_qwen_deltas():
    gate = torch.randn(4, 3)
    up = torch.randn(4, 3)
    minimax = minimax_m2_hf_tensor(
        "module.module.decoder.layers.0.mlp.experts.linear_fc1.weight2",
        Reader(
            **{
                "model.layers.0.block_sparse_moe.experts.2.w1.weight": gate,
                "model.layers.0.block_sparse_moe.experts.2.w3.weight": up,
            }
        ),
        _config("minimax_m2"),
    )
    assert torch.equal(minimax, torch.cat((gate, up)))

    hf_eh = torch.arange(24).view(3, 8)
    mimo = mimo_hf_tensor(
        "module.module.mtp.layers.0.eh_proj.weight",
        Reader(**{"model.mtp_layers.0.input_proj.weight": hf_eh}),
        _config("mimo"),
    )
    assert torch.equal(mimo, torch.cat((hf_eh[:, 4:], hf_eh[:, :4]), dim=1))


@pytest.mark.unit
def test_loader_scope_stays_explicit():
    assert set(_LOADERS) == {
        "deepseek_v3",
        "deepseek_v32",
        "glm4",
        "glm4_moe",
        "glm4_moe_lite",
        "glm5_next",
        "glm_moe_dsa",
        "kimi_k2",
        "llama",
        "mimo",
        "minimax_m2",
        "nemotron_h",
        "nemotron_h_omni",
        "qwen2",
        "qwen2_moe",
        "qwen3",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen3_moe",
        "qwen3_next",
        "qwen3_omni_moe",
        "qwen3_vl",
        "qwen4_exp",
    }


@pytest.mark.unit
@pytest.mark.parametrize(("model_name", "prefix"), [("qwen3", ""), ("qwen3_vl", "language_model.")])
@pytest.mark.parametrize(
    ("name", "shape", "is_vocab"),
    [
        ("embedding.word_embeddings.weight", (16, 8), True),
        ("output_layer.weight", (16, 8), True),
        ("decoder.final_layernorm.weight", (16,), False),
    ],
)
def test_native_export_removes_only_vocab_padding(model_name, prefix, name, shape, is_vocab):
    args = types.SimpleNamespace(vocab_size=8)
    weight = torch.randn(shape)
    [(_, exported)] = convert_to_hf(args, model_name, "module.module." + prefix + name, weight)
    expected = weight[: args.vocab_size] if is_vocab else weight
    assert torch.equal(exported, expected)
    if not is_vocab:
        assert exported is weight


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "shape"),
    [
        ("embedding.word_embeddings.weight", (16, 8)),
        ("output_layer.weight", (16, 8)),
        ("decoder.final_layernorm.weight", (8,)),
        ("decoder.layers.0.self_attention.linear_qkv.weight", (16, 8)),
        ("decoder.layers.0.self_attention.linear_qkv.bias", (16,)),
        ("decoder.layers.0.self_attention.linear_proj.weight", (8, 8)),
        ("decoder.layers.0.self_attention.linear_qkv.layer_norm_weight", (8,)),
        ("decoder.layers.0.self_attention.q_layernorm.weight", (2,)),
        ("decoder.layers.0.self_attention.k_layernorm.weight", (2,)),
        ("decoder.layers.0.mlp.linear_fc1.weight", (24, 8)),
        ("decoder.layers.0.mlp.linear_fc2.weight", (8, 12)),
        ("decoder.layers.0.mlp.linear_fc1.layer_norm_weight", (8,)),
    ],
)
def test_qwen3_vl_language_round_trip(name, shape):
    name = "module.module.language_model." + name
    weight = torch.randn(shape)
    config = types.SimpleNamespace(
        tie_word_embeddings=False,
        text_config=types.SimpleNamespace(
            hidden_size=8, num_attention_heads=4, num_key_value_heads=2, head_dim=2, tie_word_embeddings=False
        ),
    )
    reader = Reader(**dict(convert_qwen3vl_to_hf(_EXPORT_ARGS, name, weight)))
    assert torch.equal(qwen3_vl_hf_tensor(name, reader, config), weight)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("top_tied", "text_tied", "has_head"), [(True, False, True), (False, True, True), (False, False, False)]
)
def test_qwen3_vl_tied_output_uses_language_embedding(top_tied, text_tied, has_head):
    embedding = torch.randn(8, 4)
    tensors = {"model.language_model.embed_tokens.weight": embedding}
    if has_head:
        tensors["lm_head.weight"] = torch.zeros_like(embedding)
    config = types.SimpleNamespace(
        tie_word_embeddings=top_tied, text_config=types.SimpleNamespace(tie_word_embeddings=text_tied)
    )
    assert qwen3_vl_hf_tensor("output_layer.weight", Reader(**tensors), config) is embedding


@pytest.mark.unit
@pytest.mark.parametrize("platform", ["cuda", "npu"])
@pytest.mark.parametrize("expert", [False, True])
@pytest.mark.parametrize("parallel_size", [1, 2, 4])
def test_native_fc1_loading_uses_parameter_partition_metadata(monkeypatch, platform, expert, parallel_size):
    mpu = pytest.importorskip("megatron.core").mpu
    monkeypatch.setenv("VIME_PLATFORM", platform)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_world_size", lambda: 8 if expert else parallel_size)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda: 0 if expert else parallel_size - 1)
    monkeypatch.setattr(mpu, "get_expert_tensor_parallel_world_size", lambda: parallel_size if expert else 8)
    monkeypatch.setattr(mpu, "get_expert_tensor_parallel_rank", lambda: parallel_size - 1 if expert else 0)
    name = "decoder.layers.0.mlp." + ("experts.linear_fc1.weight0" if expert else "linear_fc1.weight")
    weight = torch.arange(16 * 8).reshape(16, 8)
    parameter = types.SimpleNamespace(tensor_model_parallel=True, partition_dim=0, partition_stride=1)
    shard = shard_mcore_tensor(name, weight, parameter)
    gate, up = weight.chunk(2)
    assert torch.equal(shard, torch.cat((gate.chunk(parallel_size)[-1], up.chunk(parallel_size)[-1])))


@pytest.mark.unit
@pytest.mark.parametrize("parallel_mode", [None, "duplicated"])
def test_native_loading_does_not_shard_replicated_parameters(monkeypatch, parallel_mode):
    pytest.importorskip("megatron.core")
    monkeypatch.setenv("VIME_PLATFORM", "npu")
    parameter = types.SimpleNamespace(tensor_model_parallel=parallel_mode is not None, parallel_mode=parallel_mode)
    weight = torch.randn(4, 8)
    assert shard_mcore_tensor("model.visual.blocks.0.mlp.linear_fc1.weight", weight, parameter) is weight


@pytest.mark.unit
def test_reader_dequantizes_block_scaled_fp8(tmp_path):
    weight = torch.linspace(-2, 2, 128 * 128).view(128, 128).to(torch.float8_e4m3fn)
    scale = torch.tensor([[2.0]])
    save_file(
        {"weight": weight, "weight_scale_inv": scale},
        tmp_path / "model.safetensors",
    )

    loaded = SafetensorReader(tmp_path).get_tensor("weight")

    assert loaded.dtype == torch.bfloat16
    assert torch.equal(loaded, weight.to(torch.bfloat16) * 2)


@pytest.mark.parametrize(
    "mode,transport,use_critic",
    [
        ("full", "nccl", True),
        ("full", "disk", True),
        ("delta", "disk", True),
        ("delta", "sparse_hccl", False),
    ],
)
def test_direct_hf_load_restores_matching_scalar_head(tmp_path, monkeypatch, mode, transport, use_critic):
    from vime.backends.megatron_utils.hf_to_megatron import common

    tensors = {"output_layer.weight": torch.ones(1, 4), "output_layer.bias": torch.tensor([0.75])}
    save_file(tensors, tmp_path / "model.safetensors")
    parameters = {name: torch.nn.Parameter(torch.zeros_like(tensor)) for name, tensor in tensors.items()}
    runtime = types.ModuleType("vime.backends.megatron_utils.update_weight.common")
    runtime.named_params_and_buffers = lambda args, model: iter(parameters.items())
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    monkeypatch.setattr(common, "shard_mcore_tensor", lambda name, tensor, parameter: tensor)
    monkeypatch.setattr(common, "_pad_vocab", lambda args, name, tensor: tensor)
    args = types.SimpleNamespace(update_weight_mode=mode, update_weight_transport=transport, use_critic=use_critic)
    lookup = Mock(side_effect=lambda name, reader, config: reader.get_tensor(name))
    common.load_model_hf_weights(args, [], tmp_path, _config(), lookup)
    assert [c.args[0] for c in lookup.call_args_list].count("output_layer.weight") == 1
    for name, tensor in tensors.items():
        torch.testing.assert_close(parameters[name], tensor, rtol=0, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
