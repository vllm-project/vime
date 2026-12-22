"""Native GDN import and serving export preserve heterogeneous TP sections."""

import ast
import importlib.util
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
NUM_GPUS = 0


def load_functions(relative, names, **namespace):
    path = ROOT / relative
    definitions = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec("from __future__ import annotations\n" + "\n\n".join(ast.unparse(n) for n in definitions), namespace)
    return namespace


def converter_modules():
    import re

    namespace = load_functions(
        "vime/backends/megatron_utils/hf_to_megatron/qwen3_5.py",
        {"qwen3_5_hf_tensor", "_merge_qkv"},
        torch=torch,
        re=re,
        strip_mcore_wrappers=lambda name: name.removeprefix("module.module."),
    )
    exported = load_functions(
        "vime/backends/megatron_utils/megatron_to_hf/qwen3_5.py",
        {"convert_qwen3_5_to_hf", "_convert_mtp_layer"},
        torch=torch,
        re=re,
    )
    shard = load_functions(
        "vime/backends/megatron_utils/hf_to_megatron/common.py", {"_tensor_parallel_shard"}, torch=torch
    )
    return namespace["qwen3_5_hf_tensor"], exported["convert_qwen3_5_to_hf"], shard["_tensor_parallel_shard"]


def checkpoint_conversion_functions():
    namespace = load_functions(
        "vime/backends/megatron_utils/megatron_to_hf/qwen3_5.py",
        {"group_qwen3_5_checkpoint_keys", "merge_gdn_checkpoint_parts"},
        torch=torch,
    )
    return load_functions(
        "vime/backends/megatron_utils/megatron_to_hf/__init__.py",
        {"group_checkpoint_keys", "prepare_checkpoint_params"},
        **namespace,
    )


@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize("with_layer_axis", [False, True])
@pytest.mark.parametrize(
    "names,sizes,tail",
    [
        (("q", "k", "v", "z", "b", "a"), (2, 2, 6, 6, 2, 2), (8,)),
        (("q", "k", "v"), (2, 2, 6), (1, 4)),
    ],
)
def test_fused_tp_checkpoint_preserves_model_and_optimizer_sections(tp_size, with_layer_axis, names, sizes, tail):
    checkpoint_optimizer = pytest.importorskip("megatron.core.dist_checkpointing.optimizer")
    factory_fn = load_functions("vime_plugins/models/qwen3_5_tp.py", {"_fused_tp_sharded_factory"})[
        "_fused_tp_sharded_factory"
    ]
    shape = (sum(sizes), *tail)
    param = torch.nn.Parameter(torch.arange(torch.tensor(shape).prod()).reshape(shape).bfloat16())
    offsets = ((0, 1, 3),) if with_layer_axis else ()
    factory = factory_fn(
        param,
        "decoder.layers.self_attention.linear_attn.in_proj.weight",
        names,
        sizes,
        tp_rank=tp_size - 1,
        tp_size=tp_size,
        dp_cp_rank=2,
        sharded_offsets=offsets,
    )
    assert factory.data is param
    optimizer_state = param.detach().float() + 0.25
    optimizer_factory = checkpoint_optimizer.make_sharded_optimizer_tensor(
        factory, optimizer_state, "optimizer.exp_avg"
    )
    for current, data in ((factory, param), (optimizer_factory, optimizer_state)):
        pieces = current.build()
        assert [piece.key for piece in pieces] == [f"{current.key}.{name}" for name in names]
        for piece, size in zip(pieces, sizes, strict=True):
            assert piece.local_shape == (size, *tail)
            assert piece.global_shape == ((3,) if with_layer_axis else ()) + (size * tp_size, *tail)
            assert piece.global_offset == ((1,) if with_layer_axis else ()) + (
                size * (tp_size - 1),
                *([0] * len(tail)),
            )
            assert piece.replica_id == (0, 0, 2)
            assert piece.dtype == data.dtype
        torch.testing.assert_close(current.merge_fn([piece.data for piece in pieces]), data)


@pytest.mark.parametrize("model_name", ["qwen3_5_moe", "Qwen3_5MoeConfig", "qwen3-5"])
def test_offline_qwen_checkpoint_groups_preserve_section_order(model_name):
    functions = checkpoint_conversion_functions()
    base = "decoder.layers.self_attention.linear_attn.conv1d.weight"
    # Deliberately use a different input order from the persisted q/k/v layout.
    params = {base + "." + part: torch.full((i + 1, 1, 4), i) for i, part in enumerate(("v", "q", "k"))}
    groups = functions["group_checkpoint_keys"](model_name, params)
    assert groups == [(base + ".q", base + ".k", base + ".v")]
    [(name, tensor)] = functions["prepare_checkpoint_params"](model_name, params.items())
    assert name == base
    assert tensor.partition_sections == (2, 3, 1)
    assert torch.equal(tensor, torch.cat([params[key] for key in groups[0]]))


@pytest.mark.parametrize("model_name", ["qwen3", "DeepseekV3Config", "glm4_moe_lite"])
def test_offline_other_models_keep_independent_keys_and_original_tensors(model_name):
    functions = checkpoint_conversion_functions()
    keys = [
        "decoder.layers.0.self_attention.linear_attn.conv1d.weight.q",
        "decoder.layers.0.self_attention.linear_q_down_proj.weight",
        "decoder.layers.0.self_attention.linear_kv_down_proj.weight",
    ]
    assert functions["group_checkpoint_keys"](model_name, keys) == []
    named_params = iter([(key, torch.ones(1)) for key in keys])
    assert functions["prepare_checkpoint_params"](model_name, named_params) is named_params


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize(
    "legacy_common,without_megatron",
    [(False, False), (True, False), (True, True)],
    ids=["new_common", "legacy_common", "legacy_without_megatron"],
)
def test_fused_tp_checkpoint_offline_export(tmp_path, parallel, legacy_common, without_megatron):
    import safetensors.torch
    import torch.distributed.checkpoint as dist_cp

    prefix = "decoder.layers.self_attention.linear_attn."
    checkpoint = {}
    expected = {}
    for weight, parts, sizes, tail in (
        ("in_proj.weight", ("q", "k", "v", "z", "b", "a"), (4, 4, 12, 12, 4, 4), (8,)),
        ("conv1d.weight", ("q", "k", "v"), (4, 4, 12), (1, 4)),
    ):
        segments = []
        for idx, (part, size) in enumerate(zip(parts, sizes, strict=True)):
            tensor = torch.arange(2 * size * torch.tensor(tail).prod()).reshape(2, size, *tail).float() + idx * 100
            checkpoint[prefix + weight + "." + part] = tensor
            segments.append(tensor)
        for layer in range(2):
            hf_prefix = f"model.language_model.layers.{layer}.linear_attn."
            if weight == "conv1d.weight":
                expected[hf_prefix + weight] = torch.cat([part[layer] for part in segments])
            else:
                expected[hf_prefix + "in_proj_qkv.weight"] = torch.cat([part[layer] for part in segments[:3]])
                for suffix, part in zip(("z", "b", "a"), segments[3:], strict=True):
                    expected[hf_prefix + f"in_proj_{suffix}.weight"] = part[layer]

    # An old replicated weight and an untrained source-only visual weight.
    checkpoint["decoder.layers.2.self_attention.linear_attn.in_proj_qkv.weight"] = torch.ones(20, 8)
    expected["model.language_model.layers.2.linear_attn.in_proj_qkv.weight"] = torch.ones(20, 8)
    ckpt_dir = tmp_path / "checkpoint"
    args = SimpleNamespace(num_layers=2, hidden_size=8, num_attention_heads=4, num_query_groups=2, vocab_size=8)
    if not legacy_common:
        checkpoint_core = pytest.importorskip("megatron.core.dist_checkpointing.core")
        from megatron.core.dist_checkpointing import ShardedObject

        common = io.BytesIO()
        torch.save([{"args": args}], common)
        common.seek(0)
        checkpoint[ShardedObject("common_state", None, (1,), (0,)).unique_key] = common
    dist_cp.save(checkpoint, checkpoint_id=ckpt_dir)
    if legacy_common:
        torch.save({"args": args}, ckpt_dir / "common.pt")
    else:
        checkpoint_core.save_config(checkpoint_core.CheckpointingConfig("torch_dist"), str(ckpt_dir))
    output = tmp_path / "hf"
    tool = "convert_torch_dist_to_hf_parallel.py" if parallel else "convert_torch_dist_to_hf.py"
    command = [
        sys.executable,
        str(ROOT / "tools" / tool),
        "--input-dir",
        str(ckpt_dir),
        "--output-dir",
        str(output),
        "--model-name",
        "qwen3_5_moe",
    ]
    if parallel:
        command += ["--load-max-workers", "2", "--save-max-workers", "2"]
    else:
        source = tmp_path / "source"
        source.mkdir()
        visual = torch.arange(4, dtype=torch.int8)
        safetensors.torch.save_file(
            {
                "model.visual.weight": visual,
                "model.language_model.layers.2.linear_attn.in_proj_qkv.weight": torch.zeros(20, 8),
            },
            source / "model.safetensors",
        )
        expected["model.visual.weight"] = visual
        command += ["--origin-hf-dir", str(source), "--add-missing-from-origin-hf"]
    if without_megatron:
        # Block imports in the converter and its workers even when Megatron is installed.
        (tmp_path / "sitecustomize.py").write_text(
            "import importlib.abc\n"
            "import sys\n"
            "class BlockMegatron(importlib.abc.MetaPathFinder):\n"
            "    def find_spec(self, fullname, path=None, target=None):\n"
            "        if fullname == 'megatron' or fullname.startswith('megatron.'):\n"
            "            raise ModuleNotFoundError('Megatron is unavailable in this test')\n"
            "sys.meta_path.insert(0, BlockMegatron())\n"
        )
    result = subprocess.run(
        command,
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": os.pathsep.join((str(tmp_path), str(ROOT))), "OMP_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    index = json.loads((output / "model.safetensors.index.json").read_text())
    actual = {}
    for filename in set(index["weight_map"].values()):
        actual.update(safetensors.torch.load_file(output / filename))
    assert actual.keys() == expected.keys() == index["weight_map"].keys()
    for name, tensor in expected.items():
        assert torch.equal(actual[name], tensor), name


@pytest.mark.parametrize("invalid", ["missing", "mixed"])
def test_fused_tp_checkpoint_rejects_incomplete_or_mixed_sections(invalid):
    functions = checkpoint_conversion_functions()
    base = "module.module.decoder.layers.0.self_attention.linear_attn.conv1d.weight"
    params = {base + "." + part: torch.ones(4, 1, 4) for part in ("q", "k", "v")}
    if invalid == "missing":
        del params[base + ".v"]
    else:
        params[base] = torch.ones(12, 1, 4)
    with pytest.raises(ValueError, match="GDN checkpoint"):
        functions["group_checkpoint_keys"]("qwen3_5_moe", params)
    with pytest.raises(ValueError, match="GDN checkpoint"):
        list(functions["prepare_checkpoint_params"]("qwen3_5_moe", params.items()))


@pytest.mark.parametrize("tp_size", [1, 2, 4])
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("implementation", ["megatron", "fused_tp"])
def test_native_checkpoint_to_shards_to_serving_roundtrip(tp_size, mode, implementation):
    load, export, shard = converter_modules()
    prefix = "model.language_model.layers.0."
    shapes = {
        "input_layernorm.weight": (8,),
        "linear_attn.in_proj_qkv.weight": (20, 8),
        "linear_attn.in_proj_z.weight": (12, 8),
        "linear_attn.in_proj_b.weight": (4, 8),
        "linear_attn.in_proj_a.weight": (4, 8),
        "linear_attn.conv1d.weight": (20, 1, 4),
        "linear_attn.A_log": (4,),
        "linear_attn.dt_bias": (4,),
        "linear_attn.norm.weight": (3,),
        "linear_attn.out_proj.weight": (8, 12),
    }
    tensors = {
        prefix + name: (torch.arange(torch.tensor(shape).prod()).reshape(shape) / 16).bfloat16()
        for name, shape in shapes.items()
    }
    # These directly stored norm scales must survive without a lossy +/-1 transform.
    tensors[prefix + "linear_attn.norm.weight"] = torch.tensor([0.003, 0.123, 1.75], dtype=torch.bfloat16)
    reader = SimpleNamespace(get_tensor=tensors.__getitem__)
    config = SimpleNamespace()
    args = SimpleNamespace(hidden_size=8, num_attention_heads=4, num_query_groups=2, kv_channels=2)
    parameters = {
        "in_proj.weight": (0, (4, 4, 12, 12, 4, 4)),
        "in_proj.layer_norm_weight": (None, None),
        "conv1d.weight": (0, (4, 4, 12)),
        "A_log": (0, None),
        "dt_bias": (0, None),
        "out_norm.weight": (None, None),
        "out_proj.weight": (1, None),
    }
    if implementation == "fused_tp":
        parameters = {
            (
                "input_layernorm.weight"
                if name == "in_proj.layer_norm_weight"
                else "linear_attn." + ("norm.weight" if name == "out_norm.weight" else name)
            ): metadata
            for name, metadata in parameters.items()
        }
    restored = {}
    for suffix, (dim, sections) in parameters.items():
        name = "module.module.decoder.layers.0.self_attention." + suffix
        full = load(name, reader, config)
        parts = [
            (
                shard(
                    name,
                    full,
                    parallel_size=tp_size,
                    parallel_rank=rank,
                    partition_dim=dim,
                    partition_stride=1,
                    partition_sections=sections,
                )
                if dim is not None
                else full.clone()
            )
            for rank in range(tp_size)
        ]
        local = torch.nn.Parameter(parts[0])
        local.tensor_model_parallel = dim is not None and tp_size > 1
        local.partition_dim = dim
        local.partition_stride = 1
        local.partition_sections = sections
        waits = []

        def all_gather(destinations, source, *, group, async_op=False, parts=parts, waits=waits):
            assert torch.equal(source, parts[0])
            for dst, src in zip(destinations, parts, strict=True):
                dst.copy_(src)
            return SimpleNamespace(wait=lambda: waits.append(True)) if async_op else None

        gather = load_functions(
            "vime/backends/megatron_utils/update_weight/common.py",
            {"_merge_param_partitions", "_effective_partition_dim", "all_gather_param", "all_gather_params_async"},
            torch=torch,
            dist=SimpleNamespace(all_gather=all_gather),
            mpu=SimpleNamespace(
                get_tensor_model_parallel_world_size=lambda: tp_size, get_tensor_model_parallel_group=lambda: None
            ),
        )
        if mode == "sync":
            result = gather["all_gather_param"](name, local)
        else:
            info = SimpleNamespace(name=name, attrs={"partition_sections": sections})
            (result,) = gather["all_gather_params_async"]([(info, local)])
            assert len(waits) == int(tp_size > 1 and dim is not None)
        assert torch.equal(result, full)
        restored.update(export(args, name, result))
    assert restored.keys() == tensors.keys()
    for name in tensors:
        assert torch.equal(restored[name], tensors[name]), name


@pytest.mark.parametrize("tp_size", [2, 4])
@pytest.mark.parametrize(
    "name,shape,dim,stride",
    [
        ("linear_fc1.weight", (16, 8), 0, 2),
        ("linear_fc1.bias", (16,), 0, 2),
        ("linear_fc2.weight", (8, 16), 0, 1),
        ("linear_qkv.weight", (16, 8), 0, 1),
    ],
)
def test_existing_tp_layouts_still_roundtrip(tp_size, name, shape, dim, stride):
    _, _, shard = converter_modules()
    merge = load_functions(
        "vime/backends/megatron_utils/update_weight/common.py",
        {"_merge_param_partitions", "_effective_partition_dim"},
        torch=torch,
    )["_merge_param_partitions"]
    full = torch.arange(torch.tensor(shape).prod()).reshape(shape)
    parts = [
        shard(name, full, parallel_size=tp_size, parallel_rank=rank, partition_dim=dim, partition_stride=stride)
        for rank in range(tp_size)
    ]
    assert torch.equal(merge(name, parts, dim), full)


def test_native_output_norm_uses_direct_scale(monkeypatch):
    import types

    class GDN(torch.nn.Module):
        def __init__(self, config, **kwargs):
            super().__init__()
            self.config = config
            self.tp_size = 2
            self.qk_dim, self.v_dim = 4, 12
            self.in_proj_split_sections = (2, 2, 6, 6, 2, 2)
            self.in_proj = torch.nn.Linear(8, 20)
            self.conv1d = torch.nn.Conv1d(10, 10, 4, groups=10)
            self.out_norm = torch.nn.LayerNorm(3)
            self.out_norm.zero_centered_gamma = True

    module = types.ModuleType("megatron.core.ssm.gated_delta_net.gdn")
    module.GatedDeltaNet = GDN
    monkeypatch.setitem(sys.modules, module.__name__, module)
    spec = importlib.util.spec_from_file_location("native_qwen_test", ROOT / "vime_plugins/models/qwen3_5_native.py")
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    config = SimpleNamespace(
        layernorm_zero_centered_gamma=True,
        linear_num_value_heads=32,
        tensor_model_parallel_size=2,
        sequence_parallel=True,
    )
    layer = native.Qwen3_5NativeAttention(config, {"linear_num_value_heads": 48})
    assert layer.config.linear_num_value_heads == 48 and config.linear_num_value_heads == 32
    assert layer.out_norm.zero_centered_gamma is False
    assert torch.equal(layer.out_norm.weight, torch.ones(3))
    assert layer.in_proj.weight.partition_sections == (4, 4, 12, 12, 4, 4)
    assert layer.conv1d.weight.partition_sections == (4, 4, 12)
    config.sequence_parallel = False
    with pytest.raises(ValueError, match="sequence-parallel"):
        native.Qwen3_5NativeAttention(config, {"linear_num_value_heads": 48})
    config.sequence_parallel = True
    config.layernorm_zero_centered_gamma = False
    with pytest.raises(ValueError, match="apply-layernorm-1p"):
        native.Qwen3_5NativeAttention(config, {"linear_num_value_heads": 48})


@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("inference", [False, True])
def test_native_packed_validation_reuses_offsets_and_rechecks_edits(monkeypatch, padded, inference):
    import types

    calls = []

    class GDN(torch.nn.Module):
        def _resolve_cu_seqlens(self, cu_padded, cu_actual, total, name, cp_size=1):
            cu = cu_padded if cu_padded is not None else cu_actual
            calls.append((total, cp_size))
            if int(cu[-1]) != total:
                raise ValueError("total length mismatch")
            if (cu.diff() % cp_size != 0).any():
                raise ValueError("length is not divisible")
            return cu

    module = types.ModuleType("megatron.core.ssm.gated_delta_net.gdn")
    module.GatedDeltaNet = GDN
    monkeypatch.setitem(sys.modules, module.__name__, module)
    spec = importlib.util.spec_from_file_location("native_offset_test", ROOT / "vime_plugins/models/qwen3_5_native.py")
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    layers = [native.Qwen3_5NativeAttention.__new__(native.Qwen3_5NativeAttention) for _ in range(2)]
    for layer in layers:
        torch.nn.Module.__init__(layer)
    with torch.inference_mode(inference):
        cu = torch.tensor([0, 8, 24])
        actual = torch.tensor([0, 5, 17]) if padded else cu
        padding = cu if padded else None
        for layer in layers * 3:
            assert layer._resolve_cu_seqlens(padding, actual, 24, "q", 2) is cu
        assert len(calls) == (6 if inference else 1)
        # A changed interpretation must still reject otherwise cached data.
        with pytest.raises(ValueError, match="total length"):
            layers[0]._resolve_cu_seqlens(padding, actual, 28, "kv", 2)
        # Edits through an alias share the version counter.
        cu.view(-1)[-1] = 28
        with pytest.raises(ValueError, match="total length"):
            layers[0]._resolve_cu_seqlens(padding, actual, 24, "q", 2)
        assert layers[1]._resolve_cu_seqlens(padding, actual, 28, "kv", 2) is cu
        with pytest.raises(ValueError, match="divisible"):
            layers[0]._resolve_cu_seqlens(padding, actual, 28, "q", 8)
        # A new tensor must undergo its own validation.
        before = len(calls)
        other = cu.clone()
        assert layers[0]._resolve_cu_seqlens(None, other, 28, "q", 2) is other
        assert len(calls) == before + 1


@pytest.mark.parametrize("implementation", ["replicated", "megatron"])
def test_spec_changes_only_linear_attention_layers(monkeypatch, implementation):
    import copy
    import types

    native_module = types.ModuleType("vime_plugins.models.qwen3_5_native")
    native_module.Qwen3_5NativeAttention = type("NativeAttention", (), {})
    monkeypatch.setitem(sys.modules, native_module.__name__, native_module)
    factory = types.ModuleType("megatron.core.models.gpt.experimental_attention_variant_module_specs")
    factory.get_gated_delta_net_module_spec = lambda config: SimpleNamespace(module=None, params={})
    monkeypatch.setitem(sys.modules, factory.__name__, factory)
    ordinary, replicated = object(), type("ReplicatedAttention", (), {})
    text_config = SimpleNamespace(
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=16,
        linear_num_value_heads=48,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )
    namespace = load_functions(
        "vime_plugins/models/qwen3_5.py",
        {"get_qwen3_5_spec"},
        __package__="vime_plugins.models",
        copy=copy,
        _load_hf_config=lambda path: text_config,
        _get_text_config=lambda value: value,
        get_num_layers_to_build=lambda config, vp_stage: 2,
        get_transformer_layer_offset=lambda config, vp_stage: 0,
        get_gpt_decoder_block_spec=lambda *args, **kwargs: SimpleNamespace(
            layer_specs=[SimpleNamespace(submodules=SimpleNamespace(self_attention=ordinary)) for _ in range(2)]
        ),
        Attention=replicated,
        ModuleSpec=SimpleNamespace,
    )
    args = SimpleNamespace(
        num_experts=None, hf_checkpoint="unused", qwen_gdn_implementation=implementation, qwen_gdn_backend="fla"
    )
    config = SimpleNamespace(num_layers=2, pipeline_model_parallel_layout=None)
    spec = namespace["get_qwen3_5_spec"](args, config, None)
    assert spec.layer_specs[1].submodules.self_attention is ordinary
    attention = spec.layer_specs[0].submodules.self_attention
    if implementation == "megatron":
        assert attention.module is native_module.Qwen3_5NativeAttention
        assert attention.params["linear_config"]["linear_num_value_heads"] == 48
    else:
        assert attention.module is replicated and attention.params["args"] is args


def test_invalid_projection_sections_are_rejected():
    _, export, shard = converter_modules()
    with pytest.raises(ValueError, match="divisible"):
        shard(
            "in_proj.weight",
            torch.zeros(8, 2),
            parallel_size=2,
            parallel_rank=0,
            partition_dim=0,
            partition_stride=1,
            partition_sections=(3, 5),
        )
    args = SimpleNamespace(hidden_size=8, num_attention_heads=4, num_query_groups=2, kv_channels=2)
    for projection in ("in_proj", "linear_attn.in_proj"):
        with pytest.raises(ValueError, match="partition sections"):
            export(args, f"module.module.decoder.layers.0.self_attention.{projection}.weight", torch.zeros(8, 2))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
