"""CPU tests for the External Draft weight manifest path."""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

_tests_root = Path(__file__).resolve().parents[1]
if str(_tests_root) not in sys.path:
    sys.path.insert(0, str(_tests_root))

import _unit_stubs
import pytest
import torch

from vime.utils.types import ParamInfo

MODULE_PATH = "vime.backends.megatron_utils.update_weight.update_weight_from_distributed"
COMMON_MODULE = "vime.backends.megatron_utils.update_weight.common"
DIRECT_MODULE = "vime.backends.megatron_utils.update_weight.hf_weight_iterator_direct"
CONVERTER_MODULE = "vime.backends.megatron_utils.megatron_to_hf"


@pytest.fixture(scope="module")
def update_module():
    module_names = (
        "megatron",
        "megatron.core",
        "megatron.core.parallel_state",
        "megatron.core.transformer",
        "megatron.core.transformer.transformer_layer",
        "ray",
        "ray.actor",
        "vime.utils.distributed_utils",
        COMMON_MODULE,
        MODULE_PATH,
    )
    saved = _unit_stubs.save_sys_modules(module_names)
    for name in module_names:
        sys.modules.pop(name, None)
    _unit_stubs.install_megatron_mpu_stub()
    _unit_stubs.install_ray_stub()
    _unit_stubs.install_vime_distributed_utils_stub()
    try:
        yield importlib.import_module(MODULE_PATH)
    finally:
        _unit_stubs.restore_sys_modules(saved)


@pytest.fixture
def weight_modules():
    module_names = (
        "megatron",
        "megatron.core",
        "megatron.core.parallel_state",
        "megatron.core.transformer",
        "megatron.core.transformer.transformer_layer",
        CONVERTER_MODULE,
        COMMON_MODULE,
        DIRECT_MODULE,
    )
    saved = _unit_stubs.save_sys_modules(module_names)
    for name in module_names:
        sys.modules.pop(name, None)
    _unit_stubs.install_megatron_mpu_stub()
    converter = types.ModuleType(CONVERTER_MODULE)
    converter.convert_to_hf = lambda *args, **kwargs: []
    sys.modules[CONVERTER_MODULE] = converter
    try:
        yield importlib.import_module(COMMON_MODULE), importlib.import_module(DIRECT_MODULE)
    finally:
        _unit_stubs.restore_sys_modules(saved)


@pytest.mark.unit
def test_iter_manifest_describes_the_full_tp_tensor(monkeypatch, weight_modules):
    _, direct = weight_modules
    monkeypatch.setattr(direct.mpu, "get_tensor_model_parallel_world_size", lambda: 4)
    info = ParamInfo(
        "module.module.decoder.layers.0.self_attention.linear_qkv.weight",
        torch.float32,
        torch.Size([1536, 2560]),
        {
            "tensor_model_parallel": True,
            "partition_dim": 0,
            "parallel_mode": None,
            "partition_sections": (4096, 1024, 1024),
        },
        1536 * 2560 * 4,
        0,
    )
    iterator = object.__new__(direct.HfWeightIteratorDirect)
    iterator.args = types.SimpleNamespace()
    iterator.model_name = "qwen3"
    iterator.quantization_config = None
    iterator.transform_ue8m0 = False
    iterator.megatron_local_param_info_buckets = [[info]]
    seen = []

    def convert(_args, _model_name, name, param, _quantization_config, transform_ue8m0=False):
        seen.append((tuple(param.shape), getattr(param, "partition_sections", None)))
        return [(name, param)]

    monkeypatch.setattr(direct, "convert_to_hf", convert)

    rows = list(iterator.iter_hf_manifest())

    assert rows == [(info.name, torch.float32, (6144, 2560))]
    assert seen == [((6144, 2560), (4096, 1024, 1024))]


@pytest.mark.unit
@pytest.mark.parametrize("tp_size", [1, 2, 4])
@pytest.mark.parametrize(
    ("relative_name", "partition_dim", "partition_stride", "scaled_dim"),
    [
        ("mlp.linear_fc1.weight", 0, 2, 0),
        ("mlp.linear_fc2.weight", 1, 1, 1),
        ("mlp.experts.linear_fc1.weight0", 0, 1, 0),
        # Megatron grouped MoE reports FC2's partition dimension as 0, but the
        # all-gather concatenates along dim 1.
        ("mlp.experts.linear_fc2.weight0", 0, 1, 1),
    ],
)
def test_meta_manifest_matches_grouped_moe_merge(
    monkeypatch,
    weight_modules,
    tp_size,
    relative_name,
    partition_dim,
    partition_stride,
    scaled_dim,
):
    common, direct = weight_modules
    name = f"module.module.decoder.layers.0.{relative_name}"
    shard_shape = (8, 12)
    param = torch.nn.Parameter(torch.empty(shard_shape, dtype=torch.bfloat16))
    param.tensor_model_parallel = True
    param.partition_dim = partition_dim
    param.partition_stride = partition_stride
    info = ParamInfo(
        name=name,
        dtype=param.dtype,
        shape=param.shape,
        attrs={
            "tensor_model_parallel": True,
            "partition_dim": partition_dim,
            "partition_stride": partition_stride,
            "partition_sections": None,
            "parallel_mode": None,
        },
        size=param.numel() * param.element_size(),
        src_rank=0,
    )

    for module in (common, direct):
        monkeypatch.setattr(module.mpu, "get_tensor_model_parallel_world_size", lambda: tp_size)
        monkeypatch.setattr(module.mpu, "get_expert_tensor_parallel_world_size", lambda: tp_size)
    monkeypatch.setattr(common.mpu, "get_tensor_model_parallel_group", lambda: "tp")
    monkeypatch.setattr(common.mpu, "get_expert_tensor_parallel_group", lambda: "etp")

    class Handle:
        def wait(self):
            pass

    def fake_all_gather(partitions, local, group, async_op=False):
        for partition in partitions:
            partition.copy_(local)
        return Handle() if async_op else None

    monkeypatch.setattr(common.dist, "all_gather", fake_all_gather)

    merged = common.all_gather_params_async([(info, param)])[0]
    inferred = direct._full_param_shape(info)
    expected = list(shard_shape)
    expected[scaled_dim] *= tp_size

    assert list(merged.shape) == inferred
    assert inferred == expected
    assert merged.dtype == info.dtype


@pytest.mark.unit
@pytest.mark.parametrize(
    ("external_draft", "quantization_config", "expected"),
    [
        pytest.param(
            False,
            None,
            [
                ("model.layers.0.mlp.gate_proj.weight", torch.bfloat16, (24, 32)),
                ("model.layers.0.mlp.down_proj.weight", torch.bfloat16, (32, 24)),
            ],
            id="draft-disabled-dense-bf16",
        ),
        pytest.param(
            False,
            None,
            [
                ("model.layers.0.mlp.experts.0.gate_proj.weight", torch.bfloat16, (24, 32)),
                ("model.layers.0.mlp.experts.0.down_proj.weight", torch.bfloat16, (32, 24)),
            ],
            id="draft-disabled-moe-bf16",
        ),
        pytest.param(
            False,
            {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic", "weight_block_size": [128, 128]},
            [
                ("model.layers.0.mlp.gate_proj.weight", torch.float8_e4m3fn, (24, 32)),
                ("model.layers.0.mlp.gate_proj.weight_scale_inv", torch.float32, (1, 2)),
            ],
            id="draft-disabled-dense-block-fp8",
        ),
        pytest.param(
            False,
            {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic", "weight_block_size": [128, 128]},
            [
                ("model.layers.0.mlp.experts.0.gate_proj.weight", torch.float8_e4m3fn, (24, 32)),
                ("model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv", torch.float32, (1, 2)),
            ],
            id="draft-disabled-moe-block-fp8",
        ),
        pytest.param(
            True,
            None,
            [
                ("model.embed_tokens.weight", torch.bfloat16, (16, 32)),
                ("model.layers.0.self_attn.q_proj.weight", torch.bfloat16, (16, 16)),
                ("model.layers.0.mlp.gate_proj.weight", torch.bfloat16, (24, 32)),
                ("lm_head.weight", torch.bfloat16, (16, 32)),
            ],
            id="external-draft-bf16-supported-model",
        ),
        pytest.param(
            True,
            {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic", "weight_block_size": [128, 128]},
            [
                ("model.layers.0.mlp.experts.0.gate_proj.weight", torch.float8_e4m3fn, (24, 32)),
                ("model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv", torch.float32, (1, 2)),
            ],
            id="external-draft-moe-block-fp8-falls-back",
        ),
    ],
)
def test_metadata_manifest_never_quantizes_meta_tensors(
    update_module,
    monkeypatch,
    external_draft,
    quantization_config,
    expected,
):
    class ParamMeta:
        def __init__(self, name, dtype, shape):
            self.name = name
            self.dtype = dtype
            self.shape = shape

    base_module = types.ModuleType("vllm.distributed.weight_transfer.base")
    base_module.ParamMeta = ParamMeta
    monkeypatch.setitem(sys.modules, "vllm.distributed.weight_transfer.base", base_module)

    kernel_calls = []

    def quant_kernel(tensor):
        # The real block-FP8/Triton kernels cannot quantize a meta tensor.
        assert not tensor.is_meta, "meta tensor reached the real quantization kernel"
        kernel_calls.append(tensor)

    manifest = expected

    class Iterator:
        def __init__(self):
            self.quantization_config = quantization_config
            self.manifest_calls = 0
            self.chunk_calls = 0

        def iter_hf_manifest(self):
            self.manifest_calls += 1
            for name, dtype, shape in manifest:
                fake = torch.empty(shape, dtype=dtype, device="meta")
                if self.quantization_config is not None:
                    quant_kernel(fake)
                yield name, dtype, shape

        def get_hf_weight_chunks(self, weights):
            self.chunk_calls += 1
            yield [(name, torch.empty(shape, dtype=dtype)) for name, dtype, shape in manifest]

    iterator = Iterator()
    source = update_module.HfWeightSource(iterator, lambda: {}, meta_manifest=external_draft)

    metadata = source.metadata()

    assert [(item.name, item.dtype, tuple(item.shape)) for item in metadata] == expected
    assert kernel_calls == []
    if external_draft and quantization_config is None:
        assert iterator.manifest_calls == 1
        assert iterator.chunk_calls == 0
    else:
        assert iterator.manifest_calls == 0
        assert iterator.chunk_calls == 1


@pytest.mark.unit
@pytest.mark.parametrize("external_draft", [False, True])
def test_weight_updater_scopes_meta_manifest_to_external_draft(update_module, monkeypatch, external_draft):
    seen = {}

    class Iterator:
        def __init__(self, **kwargs):
            pass

    def fake_source(iterator, weights_getter, draft_weights_getter=None, **kwargs):
        seen.update(kwargs)
        return types.SimpleNamespace()

    monkeypatch.setattr(update_module, "HfWeightIteratorDirect", Iterator)
    monkeypatch.setattr(update_module, "HfWeightSource", fake_source)
    args = types.SimpleNamespace(
        dspark_enabled=False,
        enable_external_draft_training=external_draft,
        dspark_pretrained_model=False,
    )

    update_module.UpdateWeightFromDistributed(
        args,
        model=[],
        weights_getter=lambda: {},
        model_name="qwen3",
        quantization_config=None,
    )

    assert seen == {"meta_manifest": external_draft}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "shape", "attrs", "expected"),
    [
        (
            "module.module.decoder.layers.0.self_attention.linear_qkv.weight",
            torch.Size([1536, 2560]),
            {"tensor_model_parallel": True, "partition_dim": 0, "parallel_mode": None},
            [6144, 2560],
        ),
        (
            "module.module.embedding.weight",
            torch.Size([16, 32]),
            {"tensor_model_parallel": False, "partition_dim": -1, "parallel_mode": None},
            [16, 32],
        ),
        (
            "module.module.decoder.layers.0.linear.weight",
            torch.Size([16, 32]),
            {"tensor_model_parallel": True, "partition_dim": 0, "parallel_mode": "duplicated"},
            [16, 32],
        ),
    ],
)
def test_meta_manifest_shapes(monkeypatch, weight_modules, name, shape, attrs, expected):
    _, direct = weight_modules
    monkeypatch.setattr(direct.mpu, "get_tensor_model_parallel_world_size", lambda: 4)
    info = ParamInfo(name, torch.float32, shape, attrs, shape.numel() * 4, 0)

    assert direct._full_param_shape(info) == expected
