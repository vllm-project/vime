from __future__ import annotations

import ast
import importlib
import sys
import types
from dataclasses import dataclass
from itertools import accumulate, pairwise
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_GPUS = 0

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def install_megatron_stubs() -> None:
    if "megatron" in sys.modules:
        return

    megatron_mod = types.ModuleType("megatron")
    core_mod = types.ModuleType("megatron.core")
    models_mod = types.ModuleType("megatron.core.models")
    gpt_mod = types.ModuleType("megatron.core.models.gpt")
    gpt_layer_specs_mod = types.ModuleType("megatron.core.models.gpt.gpt_layer_specs")
    inference_mod = types.ModuleType("megatron.core.inference")
    inference_contexts_mod = types.ModuleType("megatron.core.inference.contexts")
    packed_seq_mod = types.ModuleType("megatron.core.packed_seq_params")
    parallel_state_mod = types.ModuleType("megatron.core.parallel_state")
    tensor_parallel_layers_mod = types.ModuleType("megatron.core.tensor_parallel.layers")
    transformer_mod = types.ModuleType("megatron.core.transformer")
    transformer_module_mod = types.ModuleType("megatron.core.transformer.module")
    spec_utils_mod = types.ModuleType("megatron.core.transformer.spec_utils")
    transformer_block_mod = types.ModuleType("megatron.core.transformer.transformer_block")
    transformer_layer_mod = types.ModuleType("megatron.core.transformer.transformer_layer")
    utils_mod = types.ModuleType("megatron.core.utils")

    @dataclass
    class PackedSeqParams:
        cu_seqlens_q: torch.Tensor | None = None
        cu_seqlens_kv: torch.Tensor | None = None
        max_seqlen_q: int | None = None
        max_seqlen_kv: int | None = None
        qkv_format: str | None = None

    class MegatronModule(nn.Module):
        def __init__(self, config=None):
            super().__init__()
            self.config = config

    class ModuleSpec:
        def __init__(self, module=None, params=None):
            self.module = module
            self.params = params or {}

    mpu_stub = types.SimpleNamespace(
        get_context_parallel_world_size=lambda: 1,
        get_context_parallel_group=lambda: None,
        get_context_parallel_rank=lambda: 0,
        get_tensor_model_parallel_group=lambda: None,
    )
    tensor_parallel_stub = types.SimpleNamespace(
        gather_from_sequence_parallel_region=lambda x, group=None: x,
        scatter_to_sequence_parallel_region=lambda x, group=None: x,
    )

    gpt_layer_specs_mod.get_gpt_decoder_block_spec = lambda *args, **kwargs: None
    inference_contexts_mod.BaseInferenceContext = type("BaseInferenceContext", (), {})
    packed_seq_mod.PackedSeqParams = PackedSeqParams
    parallel_state_mod.get_tensor_model_parallel_world_size = lambda: 1
    tensor_parallel_layers_mod.ColumnParallelLinear = FakeParallelLinear
    tensor_parallel_layers_mod.RowParallelLinear = FakeParallelLinear
    transformer_module_mod.MegatronModule = MegatronModule
    spec_utils_mod.ModuleSpec = ModuleSpec
    transformer_block_mod.get_num_layers_to_build = lambda *args, **kwargs: 0
    transformer_layer_mod.get_transformer_layer_offset = lambda *args, **kwargs: 0
    utils_mod.divide = lambda x, y: x // y
    utils_mod.init_method_normal = lambda std: (lambda tensor: tensor)

    core_mod.mpu = mpu_stub
    core_mod.tensor_parallel = tensor_parallel_stub

    sys.modules["megatron"] = megatron_mod
    sys.modules["megatron.core"] = core_mod
    sys.modules["megatron.core.models"] = models_mod
    sys.modules["megatron.core.models.gpt"] = gpt_mod
    sys.modules["megatron.core.models.gpt.gpt_layer_specs"] = gpt_layer_specs_mod
    sys.modules["megatron.core.inference"] = inference_mod
    sys.modules["megatron.core.inference.contexts"] = inference_contexts_mod
    sys.modules["megatron.core.packed_seq_params"] = packed_seq_mod
    sys.modules["megatron.core.parallel_state"] = parallel_state_mod
    sys.modules["megatron.core.tensor_parallel.layers"] = tensor_parallel_layers_mod
    sys.modules["megatron.core.transformer"] = transformer_mod
    sys.modules["megatron.core.transformer.module"] = transformer_module_mod
    sys.modules["megatron.core.transformer.spec_utils"] = spec_utils_mod
    sys.modules["megatron.core.transformer.transformer_block"] = transformer_block_mod
    sys.modules["megatron.core.transformer.transformer_layer"] = transformer_layer_mod
    sys.modules["megatron.core.utils"] = utils_mod


class FakeParallelLinear(nn.Module):
    def __init__(self, in_features, out_features, config=None, init_method=None, bias=True, **kwargs):
        super().__init__()
        self.config = config
        self.weight = nn.Parameter(torch.zeros(out_features, in_features))

    def forward(self, x):
        return F.linear(x, self.weight), None


class FakeShortConvolution(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.head_num = kwargs.get("head_num", 0)
        self.weight = nn.Parameter(torch.zeros(1))

    def forward(self, x, cu_seqlens=None, **kwargs):
        if self.head_num:
            return x.unflatten(-1, (self.head_num, -1)).transpose(1, 2).contiguous(), None
        return x, None


class FakeFusedRMSNormGated(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(args[0]))

    def forward(self, x, z):
        return x


def make_fla_npu_stub(kernel=None) -> types.ModuleType:
    fla_npu_mod = types.ModuleType("vime_plugins.ascend.gdn")
    fla_npu_mod.QwenStyleRMSNormGated = FakeFusedRMSNormGated
    fla_npu_mod.ShortConvolution = FakeShortConvolution
    fla_npu_mod.flash_gated_delta_rule = kernel
    return fla_npu_mod


def make_config() -> SimpleNamespace:
    return SimpleNamespace(
        hidden_size=32,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        dtype=torch.float32,
    )


def load_module(module_name: str):
    install_megatron_stubs()
    sys.modules.pop("vime_plugins.models.hf_attention", None)
    sys.modules.pop(module_name, None)
    return importlib.import_module(module_name)


@pytest.fixture
def ascend_gdn_cpu():
    # Exercise the Python/autograd boundary without loading the NPU runtime on CPU CI.
    path = Path(__file__).resolve().parents[1] / "vime_plugins/ascend/gdn.py"
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))]
    module = types.ModuleType("ascend_gdn_cpu")
    module.__dict__.update(torch=torch, nn=nn, F=F)
    for decorator in ("input_guard", "autocast_custom_fwd", "autocast_custom_bwd", "_disable_compile"):
        module.__dict__[decorator] = lambda fn: fn
    exec(compile(tree, str(path), "exec"), module.__dict__)
    return module


@pytest.mark.parametrize("device,dtype", [("cpu", torch.float64), ("meta", torch.bfloat16)])
def test_npu_gated_norm_honors_parameter_placement(ascend_gdn_cpu, device, dtype):
    norm = ascend_gdn_cpu.QwenStyleRMSNormGated(8, device=device, dtype=dtype)
    assert norm.weight.device == torch.device(device)
    assert norm.weight.dtype == dtype


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("head_num", [0, 1, 2])
def test_npu_conv_backward_layout(ascend_gdn_cpu, monkeypatch, packed, head_num):
    offsets = (0, 3, 7) if packed else None
    cu = torch.tensor(offsets, dtype=torch.int32) if packed else None
    x = torch.randn(1 if packed else 2, 7, 16, requires_grad=True)
    weight = torch.randn(16, 4, requires_grad=True)

    def conv(x, weight, bias, states, *, query_start_loc, activation, head_num, **kwargs):
        if packed:
            assert query_start_loc.data_ptr() == cu.data_ptr()
        else:
            assert query_start_loc is None
        y = F.silu(x) if activation == "silu" else x
        return y.unflatten(-1, (head_num, -1)).transpose(-3, -2) if head_num else y

    def backward(*, x, y, weight, dy, query_start_loc, input_layout, **kwargs):
        assert query_start_loc == offsets
        assert input_layout == ("NTD" if packed else "BNSD")
        heads = head_num or 1
        expected = x.unflatten(-1, (heads, -1)).transpose(-3, -2)
        torch.testing.assert_close(y, expected)
        assert dy.shape == y.shape
        return torch.ones_like(x), torch.ones_like(weight), None, None

    monkeypatch.setattr(ascend_gdn_cpu, "ascendc_causal_conv1d_fn", conv, raising=False)
    monkeypatch.setattr(ascend_gdn_cpu, "ascendc_causal_conv1d_bwd", backward, raising=False)
    out = ascend_gdn_cpu.AscendCCausalConv1dFunction.apply(x, weight, head_num, cu, offsets)
    flat = out.transpose(1, 2).reshape_as(x) if head_num else out
    torch.testing.assert_close(flat, F.silu(x))
    flat.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
    torch.testing.assert_close(weight.grad, torch.ones_like(weight))


@pytest.mark.parametrize("packed,chunk_size", [(False, 64), (True, 64), (True, 128)])
def test_npu_gdn_reuses_host_metadata_in_backward(ascend_gdn_cpu, monkeypatch, packed, chunk_size):
    # Cover a short sequence and one crossing both GDN and reverse-cumsum chunks.
    cu_seqlens = torch.tensor([0, 63, 2113], dtype=torch.int32) if packed else None
    expected_cu = [0, 63, 2113] if packed else None
    expected_chunks = (
        ([0, 0] + [value for i in range(33 if chunk_size == 64 else 17) for value in (1, i)]) if packed else None
    )
    expected_cumsum = ([0, 0, 1, 0, 1, 1] + ([1, 2] if chunk_size == 128 else [])) if packed else None
    host_reads = []
    original_tolist = torch.Tensor.tolist

    def tolist(tensor):
        host_reads.append(tensor.numel())
        return original_tolist(tensor)

    monkeypatch.setattr(torch.Tensor, "tolist", tolist)
    forward_metadata = []

    def forward(q, k, v, g, beta, scale, cu_seqlens_list, chunk_indices, chunk_size):
        assert cu_seqlens_list == expected_cu
        assert chunk_indices == expected_chunks
        forward_metadata.extend((cu_seqlens_list, chunk_indices))
        return g, v.transpose(1, 2).contiguous(), torch.empty(0)

    def backward(q, k, v, g, beta, A, scale, do, cu_seqlens_list, chunk_indices, cumsum_chunk_indices, chunk_size):
        assert cu_seqlens_list is forward_metadata[0]
        assert chunk_indices is forward_metadata[1]
        assert cumsum_chunk_indices == expected_cumsum
        return tuple(torch.ones_like(tensor) for tensor in (q, k, v, beta, g))

    monkeypatch.setattr(ascend_gdn_cpu, "flash_chunk_gated_delta_rule_fwd", forward)
    monkeypatch.setattr(ascend_gdn_cpu, "flash_chunk_gated_delta_rule_bwd", backward)
    q, k, v = [torch.randn(1, 2, 2113, 8, dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
    g, beta = [torch.randn(1, 2113, 2, requires_grad=True) for _ in range(2)]
    output, state = ascend_gdn_cpu.flash_gated_delta_rule(
        q, k, v, g, beta, cu_seqlens=cu_seqlens, chunk_size=chunk_size
    )
    assert output.shape == (1, 2113, 2, 8)
    assert state is None
    output.sum().backward()
    for tensor in (q, k, v, g, beta):
        torch.testing.assert_close(tensor.grad, torch.ones_like(tensor))
    assert host_reads == ([3] if packed else [])


@pytest.mark.parametrize("device", ["cuda", "npu"])
@pytest.mark.parametrize("tp_size,sequence_parallel", [(1, False), (2, True), (2, False)])
def test_fused_tp_shared_norm_uses_megatron_sum(monkeypatch, device, tp_size, sequence_parallel):
    module = load_module("vime_plugins.models.qwen3_5_tp")
    monkeypatch.setattr(module.parallel_state, "get_tensor_model_parallel_world_size", lambda: tp_size)
    monkeypatch.setattr(module, "ColumnParallelLinear", FakeParallelLinear)
    monkeypatch.setattr(module, "RowParallelLinear", FakeParallelLinear)
    monkeypatch.setattr(module.accelerator, "current_device", lambda: "cpu")
    monkeypatch.setattr(module.accelerator, "device_type", lambda: device)
    monkeypatch.setattr(module, "ShortConvolution", FakeShortConvolution)
    monkeypatch.setattr(module, "FusedRMSNormGated", FakeFusedRMSNormGated)
    monkeypatch.setattr(module, "get_chunk_gated_delta_rule", lambda backend: None)
    monkeypatch.setitem(sys.modules, "vime_plugins.ascend.gdn", make_fla_npu_stub())
    kwargs = dict(
        config=make_config(),
        layer_idx=0,
        args=None,
        megatron_config=SimpleNamespace(sequence_parallel=sequence_parallel),
    )
    if tp_size > 1 and not sequence_parallel:
        with pytest.raises(ValueError, match="requires --sequence-parallel"):
            module.Qwen3_5GatedDeltaNetTP(**kwargs)
        return
    layer = module.Qwen3_5GatedDeltaNetTP(**kwargs)
    assert kwargs["megatron_config"].sequence_parallel == sequence_parallel
    assert layer.norm.weight.sequence_parallel == sequence_parallel
    assert not getattr(layer.norm.weight, "average_gradients_across_tp_domain", False)
    assert layer.norm.weight.shape == (make_config().linear_value_head_dim,)
    # The wrapper gathers the input sequence before these projections.
    assert layer.in_proj.config.sequence_parallel is False
    assert layer.out_proj.config.sequence_parallel is False


@pytest.mark.unit
@pytest.mark.parametrize(
    ("module_name", "class_name", "device", "backend", "expected_kernel"),
    [
        ("qwen3_5", "Qwen3_5GatedDeltaNet", "cuda", None, "fla"),
        ("qwen3_5", "Qwen3_5GatedDeltaNet", "npu", None, "fla"),
        ("qwen3_5", "Qwen3_5GatedDeltaNet", "cuda", "flashqla", "flashqla"),
        ("qwen3_5_tp", "Qwen3_5GatedDeltaNetTP", "cuda", None, "fla"),
        ("qwen3_5_tp", "Qwen3_5GatedDeltaNetTP", "cuda", "flashqla", "flashqla"),
        ("qwen3_5_tp", "Qwen3_5GatedDeltaNetTP", "npu", None, "fla_npu"),
        ("qwen3_5_tp", "Qwen3_5GatedDeltaNetTP", "npu", "fla", "fla_npu"),
        ("qwen3_next", "Qwen3NextGatedDeltaNet", "cuda", None, "fla"),
        ("qwen3_next", "Qwen3NextGatedDeltaNet", "npu", None, "fla"),
        ("qwen3_next", "Qwen3NextGatedDeltaNet", "cuda", "flashqla", "flashqla"),
    ],
)
def test_linear_attention_forwards_cu_seqlens_to_chunk_kernel(
    monkeypatch, module_name, class_name, device, backend, expected_kernel
):
    args = SimpleNamespace(qwen_gdn_backend=backend) if backend else None
    module = load_module(f"vime_plugins.models.{module_name}")

    monkeypatch.setattr(module.accelerator, "current_device", lambda: "cpu")
    monkeypatch.setattr(module.accelerator, "device_type", lambda: device)
    use_ascend = expected_kernel == "fla_npu"
    monkeypatch.setattr(module, "ShortConvolution", None if use_ascend else FakeShortConvolution, raising=False)
    monkeypatch.setattr(module, "FusedRMSNormGated", None if use_ascend else FakeFusedRMSNormGated, raising=False)

    if class_name == "Qwen3_5GatedDeltaNetTP":
        monkeypatch.setattr(module.parallel_state, "get_tensor_model_parallel_world_size", lambda: 1)
        monkeypatch.setattr(module, "ColumnParallelLinear", FakeParallelLinear)
        monkeypatch.setattr(module, "RowParallelLinear", FakeParallelLinear)
        config_kwargs = {"megatron_config": SimpleNamespace(sequence_parallel=False)}
    else:
        config_kwargs = {}

    chunk_calls = []
    selected_backends = []

    def fake_chunk_gated_delta_rule(
        q,
        k,
        v,
        *,
        g,
        beta,
        use_qk_l2norm_in_kernel,
        initial_state=None,
        output_final_state=False,
        cu_seqlens=None,
        **kwargs,
    ):
        chunk_calls.append(cu_seqlens)
        assert cu_seqlens is not None
        if use_ascend:
            assert q.shape == k.shape == v.shape == (1, 4, 7, config.linear_value_head_dim)
            return torch.zeros_like(v.transpose(1, 2)), None
        assert q.shape == k.shape == v.shape == (1, 7, 4, 8)
        return torch.zeros_like(v), None

    def fake_get_chunk_gated_delta_rule(backend):
        selected_backends.append(backend)
        return fake_chunk_gated_delta_rule

    def fake_ascend_kernel(*args, **kwargs):
        selected_backends.append("fla_npu")
        return fake_chunk_gated_delta_rule(*args, **kwargs)

    ascend = make_fla_npu_stub(fake_ascend_kernel) if use_ascend else None
    monkeypatch.setitem(sys.modules, "vime_plugins.ascend.gdn", ascend)
    monkeypatch.setattr(module, "get_chunk_gated_delta_rule", fake_get_chunk_gated_delta_rule)

    config = make_config()
    # Exercise both the flat fallback and the aligned head-first Ascend convolution.
    cached = use_ascend and backend == "fla"
    if cached:
        config.linear_key_head_dim = config.linear_value_head_dim = 16
    layer = getattr(module, class_name)(config, layer_idx=0, args=args, **config_kwargs)
    hidden_states = torch.randn(1, 7, 32)
    cu_seqlens = torch.tensor([0, 3, 7], dtype=torch.int32)

    offsets = (0, 3, 7)
    if cached:
        wrapper = SimpleNamespace(input_layernorm=nn.Identity(), linear_attn=layer, use_fused_tp=True)
        packed = SimpleNamespace(cu_seqlens_q=cu_seqlens, cu_seqlens_q_cpu=offsets)
        attention = load_module("vime_plugins.models.qwen3_5").Attention
        output = attention.hf_forward(wrapper, hidden_states, packed)
    else:
        output = layer(hidden_states, cu_seqlens=cu_seqlens)

    assert selected_backends == [expected_kernel]
    assert layer.gdn_backend == (backend or "fla")
    assert output.shape == hidden_states.shape
    assert len(chunk_calls) == 1
    if use_ascend:
        assert chunk_calls[0] == offsets
        if cached:
            assert chunk_calls[0] is offsets
    else:
        assert chunk_calls[0] is cu_seqlens


@pytest.mark.unit
@pytest.mark.parametrize("cp_size", [1, 2, 4])
@pytest.mark.parametrize("cached_offsets", [False, True])
@pytest.mark.parametrize("sequence_parallel", [False, True])
def test_cp_wrapper_preserves_packed_outputs_and_gradients(monkeypatch, cp_size, cached_offsets, sequence_parallel):
    module = load_module("vime_plugins.models.hf_attention")
    lengths = [8, 16]
    offsets = (0, 8, 24)

    class Attention(module.HuggingfaceAttention):
        def __init__(self):
            nn.Module.__init__(self)
            self.args = SimpleNamespace(sequence_parallel=sequence_parallel)
            self.weight = nn.Parameter(torch.tensor([0.7, -0.4, 0.2], dtype=torch.float64))

        def hf_forward(self, hidden_states, packed_seq_params):
            # A causal operation with independent sequence boundaries exercises
            # ordering as well as gradient contributions from later CP chunks.
            return torch.cat(
                [(seq * self.weight).tanh().cumsum(1) for seq in hidden_states.split(lengths, dim=1)], dim=1
            )

    def local_indices(rank):
        indices = []
        for start, end in zip(offsets[:-1], offsets[1:], strict=True):
            chunks = torch.arange(start, end).chunk(2 * cp_size)
            indices.extend([chunks[rank], chunks[-rank - 1]])
        return torch.cat(indices)

    torch.manual_seed(17)
    full = torch.randn(24, 1, 3, dtype=torch.float64, requires_grad=True)
    baseline = full.detach().clone().requires_grad_()
    attention = Attention()
    weight = attention.weight.detach().clone().requires_grad_()
    expected = torch.cat([(seq * weight).tanh().cumsum(0) for seq in baseline.split(lengths)], dim=0)
    gathered = tuple(full[local_indices(rank)] for rank in range(cp_size))
    monkeypatch.setattr(module.mpu, "get_context_parallel_world_size", lambda: cp_size)
    monkeypatch.setattr(module.mpu, "get_context_parallel_group", lambda: None)
    monkeypatch.setattr(module.mpu, "get_tensor_model_parallel_group", lambda: None)
    monkeypatch.setattr(module.dist_nn, "all_gather", lambda value, group: gathered)

    def sp_gather(value, *, tensor_parallel_output_grad, group):
        assert tensor_parallel_output_grad is False
        return value

    monkeypatch.setattr(module.tensor_parallel, "gather_from_sequence_parallel_region", sp_gather)
    monkeypatch.setattr(module.tensor_parallel, "scatter_to_sequence_parallel_region", lambda value, group: value)
    # A meta tensor cannot supply host scalars: the cached path must never read
    # or convert the GPU-style offset tensor while rearranging hidden states.
    packed = SimpleNamespace(
        cu_seqlens_q=torch.tensor(offsets, device="meta" if cached_offsets else "cpu"),
        cu_seqlens_q_cpu=offsets if cached_offsets else None,
    )
    losses = []
    for rank in range(cp_size):
        monkeypatch.setattr(module.mpu, "get_context_parallel_rank", lambda r=rank: r)
        output, bias = attention(gathered[rank], None, packed_seq_params=packed)
        torch.testing.assert_close(output, expected[local_indices(rank)])
        assert bias is None
        losses.append(output.square().sum())
    sum(losses).backward()
    expected.square().sum().backward()
    torch.testing.assert_close(full.grad, baseline.grad)
    torch.testing.assert_close(attention.weight.grad, weight.grad)


@pytest.mark.unit
@pytest.mark.parametrize("cp_size", [1, 2, 4])
@pytest.mark.parametrize("allgather_cp", [False, True])
@pytest.mark.parametrize("lengths", [(5,), (16,), (5, 8), (8, 24)])
def test_batch_keeps_host_offsets_aligned_with_padded_device_offsets(monkeypatch, cp_size, allgather_cp, lengths):
    install_megatron_stubs()
    from vime.backends.megatron_utils import data

    monkeypatch.setattr(data.mpu, "get_context_parallel_world_size", lambda: cp_size)
    monkeypatch.setattr(data.mpu, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(data.mpu, "get_tensor_model_parallel_world_size", lambda: 2, raising=False)
    monkeypatch.setattr(data.accelerator, "device", lambda: "cpu")
    tokens = [torch.arange(1, length + 1) + 32 * index for index, length in enumerate(lengths)]
    batch = {
        "tokens": tokens,
        "loss_masks": [torch.ones(length - 2) for length in lengths],
        "total_lengths": list(lengths),
        "response_lengths": [length - 2 for length in lengths],
    }
    result = data.get_batch(SimpleNamespace(get_next=lambda keys: batch.copy()), list(batch), 4, allgather_cp)
    packed = result["packed_seq_params"]
    assert packed.cu_seqlens_q_cpu == tuple(packed.cu_seqlens_q.tolist())
    assert packed.cu_seqlens_q_cpu[-1] == result["tokens"].numel() * cp_size
    assert packed.max_seqlen_q == max(torch.diff(packed.cu_seqlens_q).tolist())
    assert packed.max_seqlen_kv == packed.max_seqlen_q
    assert result["full_loss_masks"].shape == result["tokens"].shape
    full_input_ids = packed.get_full_input_ids()
    if allgather_cp:
        assert packed.cu_seqlens_q_cpu[1 : len(lengths) + 1] == tuple(accumulate(lengths))
        assert full_input_ids is None
    else:
        multiple = 2 * cp_size if cp_size > 1 else 1
        padded_lengths = [(length + multiple - 1) // multiple * multiple for length in lengths]
        offsets = packed.cu_seqlens_q_cpu
        assert [end - start for start, end in pairwise(offsets[: len(lengths) + 1])] == padded_lengths
        if cp_size == 1:
            assert full_input_ids is None
        else:
            from vime_plugins.models.qwen3_5_vl_utils import get_packed_cp_local_indices

            assert full_input_ids is not None
            expected = torch.zeros_like(full_input_ids)
            for start, sample in zip(offsets[: len(tokens)], tokens, strict=True):
                expected[0, start : start + sample.numel()] = sample
            torch.testing.assert_close(full_input_ids, expected, rtol=0, atol=0)

            for rank in range(cp_size):
                monkeypatch.setattr(data.mpu, "get_context_parallel_rank", lambda rank=rank: rank)
                rank_batch = data.get_batch(SimpleNamespace(get_next=lambda keys: batch.copy()), list(batch), 4)
                local_indices = get_packed_cp_local_indices(offsets, cp_size, rank, full_input_ids.device)
                torch.testing.assert_close(full_input_ids[:, local_indices], rank_batch["tokens"], rtol=0, atol=0)


def _get_multimodal_batch(monkeypatch, inputs):
    install_megatron_stubs()
    from vime.backends.megatron_utils import data

    monkeypatch.setattr(data.mpu, "get_context_parallel_world_size", lambda: 1)
    monkeypatch.setattr(data.mpu, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(data.mpu, "get_tensor_model_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(data.accelerator, "device", lambda: "cpu")
    batch = {
        "tokens": [torch.arange(4) for _ in inputs],
        "loss_masks": [torch.ones(2) for _ in inputs],
        "total_lengths": [4] * len(inputs),
        "response_lengths": [2] * len(inputs),
        "multimodal_train_inputs": inputs,
    }
    return data.get_batch(SimpleNamespace(get_next=lambda keys: batch), list(batch), 1)["multimodal_train_inputs"]


@pytest.mark.parametrize("layout", ["tensor", "list", "tuple", "mixed", "ragged", "single"])
def test_multimodal_batch_preserves_sample_and_image_order(monkeypatch, layout):
    images = [torch.full((1, 3, 2 + (layout == "ragged" and i == 1), 4), float(i)) for i in range(3)]
    if layout == "tensor":
        values = [torch.cat(images[:2]), images[2]]
    elif layout == "tuple":
        values = [tuple(images[:2]), (images[2],)]
    elif layout == "mixed":
        values = [images[:2], images[2]]
    elif layout == "single":
        values = [images]
    else:
        values = [images[:2], [images[2]]]
    inputs = [None, *[{"pixel_values": value} for value in values], None]
    result = _get_multimodal_batch(monkeypatch, inputs)["pixel_values"]
    if layout == "ragged":
        assert len(result) == 3
        for actual, expected in zip(result, images, strict=True):
            torch.testing.assert_close(actual, expected)
    else:
        torch.testing.assert_close(result, torch.cat(images))


def test_multimodal_audio_lists_keep_padding_and_numeric_metadata(monkeypatch):
    features = [torch.full((1, 2, length), float(i + 1)) for i, length in enumerate([3, 5, 4])]
    masks = [torch.ones(1, feature.shape[-1]) for feature in features]
    result = _get_multimodal_batch(
        monkeypatch,
        [
            {"input_features": features[:2], "feature_attention_mask": masks[:2], "lengths": [3, 5]},
            {"input_features": features[2], "feature_attention_mask": masks[2], "lengths": 4},
        ],
    )
    for key, values in [("input_features", features), ("feature_attention_mask", masks)]:
        expected = torch.cat([torch.nn.functional.pad(value, (0, 5 - value.shape[-1])) for value in values])
        torch.testing.assert_close(result[key], expected)
    assert result["lengths"].tolist() == [3, 5, 4]
    assert [value.shape[-1] for value in features] == [3, 5, 4]


def _cp_wrapper_collective_worker(rank, world_size, rendezvous):
    import torch.distributed as dist

    torch.set_num_threads(1)
    module = load_module("vime_plugins.models.hf_attention")
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size)
    try:
        module.mpu.get_context_parallel_world_size = lambda: world_size
        module.mpu.get_context_parallel_rank = lambda: rank
        module.mpu.get_context_parallel_group = lambda: dist.group.WORLD

        class Attention(module.HuggingfaceAttention):
            def __init__(self):
                nn.Module.__init__(self)
                self.args = SimpleNamespace(sequence_parallel=False)
                self.weight = nn.Parameter(torch.tensor(0.7, dtype=torch.float64))

            def hf_forward(self, hidden_states, packed_seq_params):
                return torch.cat(
                    [(seq * self.weight).tanh().cumsum(1) for seq in hidden_states.split([8, 16], dim=1)], dim=1
                )

        indices = torch.cat(
            [
                torch.arange(start, end).reshape(2 * world_size, -1)[[rank, 2 * world_size - rank - 1]].flatten()
                for start, end in [(0, 8), (8, 24)]
            ]
        )
        full = torch.linspace(-1.0, 1.0, 24 * 3, dtype=torch.float64).reshape(24, 1, 3).requires_grad_()
        weight = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
        expected = torch.cat([(seq * weight).tanh().cumsum(0) for seq in full.split([8, 16])])
        local = full.detach()[indices].clone().requires_grad_()
        attention = Attention()
        packed = SimpleNamespace(cu_seqlens_q=torch.tensor([0, 8, 24]), cu_seqlens_q_cpu=(0, 8, 24))
        output, _ = attention(local, None, packed_seq_params=packed)
        torch.testing.assert_close(output, expected[indices])
        output.square().sum().backward()
        expected.square().sum().backward()
        dist.all_reduce(attention.weight.grad)
        torch.testing.assert_close(local.grad, full.grad[indices])
        torch.testing.assert_close(attention.weight.grad, weight.grad)
    finally:
        dist.destroy_process_group()


@pytest.mark.integration
@pytest.mark.parametrize("cp_size", [2, 4])
def test_cp_wrapper_gradients_with_real_collectives(tmp_path, cp_size):
    torch.multiprocessing.spawn(
        _cp_wrapper_collective_worker,
        args=(cp_size, (tmp_path / "rendezvous").as_uri()),
        nprocs=cp_size,
        join=True,
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
