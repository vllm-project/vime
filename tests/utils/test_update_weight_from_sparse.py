# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Sparse export, CPU/Gloo gather and updater regressions without vLLM or Megatron."""

import importlib.util
import sys
import types
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

_tests_root = Path(__file__).resolve().parents[1]
if str(_tests_root) not in sys.path:
    sys.path.insert(0, str(_tests_root))

import _unit_stubs
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from test_sparse_weight_sync import make_updater, unpack_hf_experts

from vime.backends.megatron_utils.delta_sync import megatron_delta_export
from vime.backends.megatron_utils.delta_sync import sparse_gather as gather_module
from vime.backends.megatron_utils.delta_sync.megatron_delta_export import compact_shard_masks, shard_delta_mask

NUM_GPUS = 0
pytestmark = pytest.mark.unit


def test_nonempty_delta_always_uses_vime_converter(monkeypatch):
    """Cached slots must not bypass the converter for nonempty deltas."""
    local = torch.tensor([[11.0, 0.0], [0.0, 13.0]])
    calls = []

    def convert(probe):
        calls.append(probe.clone())
        return {"weight": probe * 2}

    monkeypatch.setattr(megatron_delta_export, "_device_shard", lambda record: local.view(-1))
    record = SimpleNamespace(
        param=local,
        probe=SimpleNamespace(megatron_to_hf=convert),
        megatron_name="weight",
        slots=[("weight", (2, 2))],
        contributes=True,
        gather_group=None,
    )
    entries = list(
        megatron_delta_export.iter_delta_entries(
            [record],
            {"weight": torch.zeros_like(local).view(-1)},
            batch_size=32,
        )
    )
    assert len(calls) == len(entries) == 1
    assert torch.isnan(calls[0].reshape(-1)[[1, 2]]).all()
    _slots, _dtype, counts, indices, values, _group = entries[0]
    assert counts.tolist() == [2]
    assert indices.tolist() == [0, 3]
    assert values.tolist() == [22.0, 26.0]


def test_snapshot_is_independent_and_requires_live_weights(monkeypatch):
    """Prevent stale CPU backups or shared storage from hiding real weight changes."""
    with pytest.raises(RuntimeError, match="live accelerator shard"):
        megatron_delta_export._device_shard(SimpleNamespace(param=torch.ones(4), megatron_name="weight"))
    local = torch.arange(4, dtype=torch.bfloat16)
    monkeypatch.setattr(megatron_delta_export, "_device_shard", lambda record: local)
    record = SimpleNamespace(param=local, contributes=True, megatron_name="weight")
    snapshots = {}
    megatron_delta_export.prime_delta_snapshots([record], snapshots)
    snapshot = snapshots["weight"]
    assert snapshot.device.type == "cpu"
    assert torch.equal(snapshot, local)
    local.add_(1)
    assert torch.equal(snapshot, torch.arange(4, dtype=torch.bfloat16))


def test_pp_placeholders_share_owner_dtype(monkeypatch):
    """Keep FP32 empty rows aligned; reject conflicting owner dtypes."""
    slots = [("weight", (4,))]
    from vime.utils import distributed_utils

    group = object()
    monkeypatch.setattr(distributed_utils, "get_gloo_group", lambda: group)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda **kw: 3)
    monkeypatch.setattr(megatron_delta_export.accelerator, "device_name", lambda: "cpu")
    for conflicting in (False, True):
        record = SimpleNamespace(param=None, megatron_name="remote", gather_group=None)
        rows = [[None], [(slots, torch.float32)], [(slots, torch.bfloat16 if conflicting else torch.float32)]]
        monkeypatch.setattr(
            torch.distributed,
            "all_gather_object",
            lambda output, local, rows=rows, **kw: output.__setitem__(slice(None), rows),
        )
        if conflicting:
            with pytest.raises(ValueError, match="inconsistent owner dtypes"):
                megatron_delta_export.exchange_slot_tables([record])
            continue
        megatron_delta_export.exchange_slot_tables([record])
        assert record.dtype == torch.float32 and record.slots == slots
        entries = list(megatron_delta_export.iter_delta_entries([record], {}))
        assert entries[0][1] == "float32"
        assert entries[0][4].dtype == torch.float32
        assert entries[0][4].numel() == 0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_compact_shard_masks_is_bit_exact(dtype):
    """Preserve BF16/FP32 changed bits; unchanged shards must emit no payload."""
    torch.manual_seed(0)
    previous = torch.randn(1000, dtype=dtype)
    current = previous.clone()
    changed = torch.tensor([3, 17, 500, 999], dtype=torch.int64)
    current[changed] += 0.5

    indices, values = compact_shard_masks([current], [shard_delta_mask(current, previous)])[0]

    assert torch.equal(indices, changed)
    integer_dtype = torch.int16 if dtype == torch.bfloat16 else torch.int32
    assert torch.equal(values.view(integer_dtype), current[changed].view(integer_dtype))
    indices, values = compact_shard_masks([current.clone()], [shard_delta_mask(current, current)])[0]
    assert indices.numel() == values.numel() == 0


def test_root_payload_lengths_and_returned_buffer_ownership(monkeypatch):
    """Receive actual peer lengths; workspace reuse must not corrupt returned payloads."""
    # CPU-only transport mock: do not trigger the production NPU normalization.
    monkeypatch.setattr(gather_module, "torch", SimpleNamespace(empty=torch.empty, cat=torch.cat))
    calls = []
    counts = [[1, 0], [2, 3], [0, 1], [0, 0]]
    peer_indices = torch.tensor([10, 11, 20, 21, 22], dtype=torch.int32)
    peer_values = peer_indices.float()

    def batch(operations):
        for operation, tensor, peer, _group in operations:
            assert operation == "recv" and peer in (11, 12)
            assert tensor.numel() == (5 if peer == 11 else 1)
            source = peer_indices if tensor.dtype == torch.int32 else peer_values
            tensor.copy_(source if peer == 11 else torch.tensor([30], dtype=tensor.dtype))
        calls.append(operations)
        return [SimpleNamespace(wait=lambda: None)]

    monkeypatch.setattr(
        gather_module,
        "dist",
        SimpleNamespace(
            get_rank=lambda group: 0,
            get_world_size=lambda group: 4,
            get_global_rank=lambda group, rank: 10 + rank,
            get_backend=lambda group: "gloo",
            irecv="recv",
            isend="send",
            P2POp=lambda *args: args,
            batch_isend_irecv=batch,
        ),
    )
    workspace = gather_module.GatherWorkspace()
    result = gather_module.gather_slot_entries_to_rank0(
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([1.0]),
        torch.tensor([1, 0]),
        group=object(),
        workspace=workspace,
        _counts_cpu=counts,
    )
    assert result[0][0].tolist() == [1, 10, 11]
    assert result[1][0].tolist() == [20, 21, 22, 30]
    assert torch.equal(result[0][1], result[0][0].float())
    saved = [(indices.clone(), values.clone()) for indices, values in result]
    assert calls
    # Reuse scratch; previously returned slot payloads must remain independent.
    for buffer in workspace.buffers.values():
        buffer.zero_()
    for actual, expected in zip(result, saved, strict=True):
        assert torch.equal(actual[0], expected[0])
        assert torch.equal(actual[1], expected[1])


def test_empty_hccl_peer_does_not_enqueue_p2p(monkeypatch):
    """An empty sender must not enqueue a transfer that would leave peers waiting."""
    monkeypatch.setattr(gather_module, "torch", SimpleNamespace(empty=torch.empty, cat=torch.cat))
    monkeypatch.setattr(
        gather_module,
        "dist",
        SimpleNamespace(
            get_rank=lambda group: 1,
            get_world_size=lambda group: 2,
            get_global_rank=lambda group, rank: rank,
            get_backend=lambda group: "gloo",
            batch_isend_irecv=lambda operations: pytest.fail("empty peer must not send padding"),
        ),
    )
    assert (
        gather_module.gather_slot_entries_to_rank0(
            torch.empty(0, dtype=torch.int32),
            torch.empty(0),
            torch.tensor([0]),
            group=object(),
            _counts_cpu=[[3], [0]],
        )
        is None
    )


def test_tiny_checkpoint_unpacks_every_expert():
    prefix = "model.layers.0.mlp.experts"
    fused = torch.arange(48, dtype=torch.float32).reshape(2, 6, 4)
    down = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
    other = torch.ones(4)
    expected_gate, expected_up = fused.chunk(2, dim=1)
    unpacked = unpack_hf_experts(
        {f"{prefix}.gate_up_proj": fused, f"{prefix}.down_proj": down, "model.norm.weight": other}
    )
    assert set(unpacked) == {
        "model.norm.weight",
        *(
            f"{prefix}.{expert}.{projection}.weight"
            for expert in range(2)
            for projection in ("gate_proj", "up_proj", "down_proj")
        ),
    }
    for expert in range(2):
        assert torch.equal(unpacked[f"{prefix}.{expert}.gate_proj.weight"], expected_gate[expert])
        assert torch.equal(unpacked[f"{prefix}.{expert}.up_proj.weight"], expected_up[expert])
        assert torch.equal(unpacked[f"{prefix}.{expert}.down_proj.weight"], down[expert])
    assert unpacked["model.norm.weight"] is other
    assert unpack_hf_experts(unpacked).keys() == unpacked.keys()
    fused.zero_()
    down.zero_()
    assert unpacked[f"{prefix}.1.gate_proj.weight"].sum() > 0
    assert unpacked[f"{prefix}.1.down_proj.weight"].sum() > 0


@pytest.fixture
def coordinate_converter():
    names = (
        "megatron",
        "megatron.core",
        "megatron.core.parallel_state",
        "megatron.core.transformer",
        "megatron.core.transformer.transformer_layer",
        "ray",
        "ray.actor",
        "vime.utils.model_config",
        "vime.backends.megatron_utils.update_weight.common",
    )
    with _unit_stubs.isolated_sys_modules(names):
        _unit_stubs.install_megatron_mpu_stub()
        _unit_stubs.install_ray_stub()
        config = types.ModuleType("vime.utils.model_config")
        config.load_hf_config = lambda *a, **k: pytest.fail("HF config loading is outside coordinate conversion")
        sys.modules[config.__name__] = config
        probe = importlib.import_module("vime.backends.megatron_utils.delta_sync.sparse_hf_export")
        common = importlib.import_module("vime.backends.megatron_utils.update_weight.common")
        converter = importlib.import_module("vime.backends.megatron_utils.megatron_to_hf")
        yield probe, common, converter


CASES = [
    ("embedding.word_embeddings.weight", (8, 4), 0, None),
    ("output_layer.weight", (8, 4), 0, None),
    ("decoder.final_layernorm.weight", (4,), None, None),
    ("decoder.layers.3.self_attention.linear_qkv.weight", (16, 4), 0, None),
    ("decoder.layers.3.self_attention.linear_qkv.bias", (16,), 0, None),
    ("decoder.layers.3.self_attention.linear_proj.weight", (4, 8), 1, None),
    ("decoder.layers.3.mlp.linear_fc1.weight", (16, 4), 0, None),
    ("decoder.layers.3.mlp.experts.linear_fc1.weight7", (16, 4), 0, None),
    ("decoder.layers.3.mlp.experts.linear_fc2.weight7", (4, 8), 0, None),
    ("decoder.layers.3.self_attention.q_layernorm.weight", (2,), None, None),
    ("decoder.layers.3.mlp.linear_fc1.weight", (16, 4), 0, (8, 8)),
]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tp_size", [1, 2, 4])
@pytest.mark.parametrize("name,shape,partition_dim,sections", CASES)
def test_coordinates_match_full_native_conversion(
    coordinate_converter, dtype, tp_size, name, shape, partition_dim, sections
):
    probe_module, common, converter = coordinate_converter
    args = SimpleNamespace(vocab_size=7, kv_channels=2, hidden_size=4, num_attention_heads=4, num_query_groups=2)
    name = "module.module." + name
    # Grouped expert FC2 records dimension zero but is actually column-sharded.
    dim = 1 if "linear_fc2.weight" in name and partition_dim == 0 else partition_dim
    if dim is not None:
        assert shape[dim] % tp_size == 0
    complete = (torch.arange(torch.tensor(shape).prod().item()).reshape(shape).float() / 8).to(dtype)
    if dim is None:
        shards = [complete.clone()]
        effective_tp = 1
    elif "linear_fc1.weight" in name:
        gate, up = complete.chunk(2, dim=0)
        shards = [torch.cat(pair) for pair in zip(gate.chunk(tp_size), up.chunk(tp_size), strict=True)]
        effective_tp = tp_size
    else:
        shards = [part.clone() for part in complete.chunk(tp_size, dim=dim)]
        effective_tp = tp_size
    attrs = {
        "tensor_model_parallel": dim is not None,
        "partition_dim": partition_dim,
        "partition_stride": 1,
        "partition_sections": sections,
    }
    infos = [SimpleNamespace(name=name, attrs=attrs, shape=s.shape) for s in shards]
    expected_before = dict(converter.convert_to_hf(args, "qwen3moe", name, complete, None))
    actual = {key: value.clone() for key, value in expected_before.items()}
    changed_shards = []
    emitted = 0
    for rank, (shard, info) in enumerate(zip(shards, infos, strict=True)):
        # Include boundaries, zero values, negative zero and sparse interior changes.
        flat = shard.flatten().clone()
        positions = torch.unique(torch.tensor([0, flat.numel() // 2, flat.numel() - 1]))
        flat[positions] = -0.0
        if positions.numel() > 1:
            flat[positions[-1]] = -3.0
        changed_shards.append(flat.reshape(shard.shape))
        sparse = torch.full_like(shard, float("nan"))
        sparse.flatten()[positions] = flat[positions]
        before_probe = sparse.clone()
        probe = probe_module.SparseHFProbe(args, "qwen3moe", info, rank, effective_tp)
        for key, value in probe.megatron_to_hf(sparse).items():
            mask = ~torch.isnan(value)
            actual[key][mask] = value[mask]
            emitted += mask.sum().item()
        integer = torch.int16 if dtype == torch.bfloat16 else torch.int32
        assert torch.equal(sparse.view(integer), before_probe.view(integer))
    rebuilt = (
        changed_shards[0]
        if dim is None
        else common._merge_param_partitions(name, changed_shards, partition_dim, sections)
    )
    expected = dict(converter.convert_to_hf(args, "qwen3moe", name, rebuilt, None))
    assert actual.keys() == expected.keys()
    assert emitted > 0
    integer = torch.int16 if dtype == torch.bfloat16 else torch.int32
    for key in expected:
        assert actual[key].shape == expected[key].shape
        assert torch.equal(actual[key].contiguous().view(integer), expected[key].contiguous().view(integer)), key


def test_coordinates_tp1_gdn_preserves_partition_sections(coordinate_converter):
    probe_module, common, converter = coordinate_converter
    args = SimpleNamespace(vocab_size=8, kv_channels=2, num_attention_heads=2, num_query_groups=1)
    name = "module.module.decoder.layers.0.self_attention.in_proj.weight"
    sections = (2, 2, 4, 4, 1, 1)
    info = SimpleNamespace(name=name, attrs={"tensor_model_parallel": True, "partition_sections": sections})
    weight = torch.arange(sum(sections) * 4, dtype=torch.float32).view(-1, 4)
    full = common._merge_param_partitions(name, [weight], 0, sections)
    expected = dict(converter.convert_to_hf(args, "qwen3_5", name, full))
    actual = probe_module.SparseHFProbe(args, "qwen3_5", info, 0, 1).megatron_to_hf(weight.clone())
    assert len(actual) == 4
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_coordinates_need_no_bridge_or_collective(coordinate_converter, monkeypatch):
    probe_module, common, converter = coordinate_converter
    monkeypatch.setitem(sys.modules, "megatron.bridge", None)
    monkeypatch.setattr(torch.distributed, "all_gather", lambda *a, **k: pytest.fail("dense gather"))
    monkeypatch.setattr(torch.distributed, "broadcast", lambda *a, **k: pytest.fail("dense broadcast"))
    args = SimpleNamespace(vocab_size=4)
    info = SimpleNamespace(
        name="module.module.embedding.word_embeddings.weight",
        attrs={"tensor_model_parallel": True, "partition_dim": 0},
    )
    result = probe_module.SparseHFProbe(args, "qwen3moe", info, 1, 2).megatron_to_hf(torch.ones(2, 4))
    value = result["model.embed_tokens.weight"]
    assert torch.isnan(value[:2]).all() and torch.equal(value[2:], torch.ones(2, 4))
    empty = probe_module.SparseHFProbe(args, "qwen3moe", info, 1, 2).megatron_to_hf(torch.full((2, 4), float("nan")))
    assert torch.isnan(empty["model.embed_tokens.weight"]).all()


@pytest.mark.parametrize("invalid", ["duplicate", "dtype"])
def test_coordinates_reject_ambiguous_or_dtype_changing_output(coordinate_converter, monkeypatch, invalid):
    probe_module, _, converter = coordinate_converter
    output = (
        [("hf", torch.ones(2)), ("hf", torch.zeros(2))] if invalid == "duplicate" else [("hf", torch.ones(2).half())]
    )
    monkeypatch.setattr(converter, "convert_to_hf", lambda *a, **k: output)
    info = SimpleNamespace(name="weight", attrs={})
    with pytest.raises(ValueError, match="Unsupported sparse conversion output"):
        probe_module.SparseHFProbe(SimpleNamespace(), "qwen3moe", info, 0, 1).megatron_to_hf(torch.ones(2))


@pytest.mark.parametrize(
    "expert,sharded,tp_rank,tp_size,replica,rank,owner,local,expected",
    [
        (False, True, 1, 2, 0, 1, 1, True, True),
        (False, False, 1, 2, 0, 1, 1, True, False),
        (False, True, 0, 2, 1, 0, 0, True, False),
        (False, True, 0, 2, 0, 2, 2, False, False),
        (True, True, 0, 1, 0, 1, 1, True, True),
        (True, True, 1, 2, 0, 3, 3, True, True),
        (True, False, 1, 2, 0, 3, 3, True, False),
        (False, True, 0, 2, 0, 2, 0, True, False),
    ],
)
def test_coordinates_directory_retains_shards_and_deduplicates_replicas(
    coordinate_converter,
    monkeypatch,
    expert,
    sharded,
    tp_rank,
    tp_size,
    replica,
    rank,
    owner,
    local,
    expected,
):
    mpu = sys.modules["megatron.core.parallel_state"]
    monkeypatch.setattr(sys.modules["megatron.core"], "parallel_state", mpu)
    for prefix in ("tensor_model", "expert_tensor"):
        monkeypatch.setattr(mpu, f"get_{prefix}_parallel_rank", lambda: tp_rank, raising=False)
        monkeypatch.setattr(mpu, f"get_{prefix}_parallel_world_size", lambda: tp_size, raising=False)
    monkeypatch.setattr(mpu, "get_data_parallel_rank", lambda **kw: replica, raising=False)
    monkeypatch.setattr(mpu, "get_expert_data_parallel_rank", lambda: replica, raising=False)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)
    monkeypatch.setattr(megatron_delta_export, "mcore_hf_delta_entry", lambda *a: ([("hf", (4,))],))
    name = "mlp.experts.linear_fc1.weight7" if expert else "embedding.word_embeddings.weight"
    info = SimpleNamespace(
        name=name, dtype=torch.float32, src_rank=owner, attrs={"tensor_model_parallel": sharded, "partition_dim": 0}
    )
    iterator = SimpleNamespace(
        args=SimpleNamespace(),
        model_name="qwen3moe",
        hf_vocab_size=4,
        param_infos=[info],
        local_weights=lambda: {name: torch.zeros(4)} if local else {},
    )
    (record,) = megatron_delta_export.build_local_export_index(iterator)
    assert record.contributes is expected
    assert (record.param is not None) is local


@pytest.mark.parametrize(
    "options",
    [
        {"quantization_config": {"quant_method": "fp8"}},
        {"dspark_enabled": True},
        {"enable_mtp_training": True},
    ],
)
def test_coordinates_reject_unsupported_conversion_before_initialization(coordinate_converter, options):
    probe_module, _, _ = coordinate_converter
    options = options.copy()
    quantization = options.pop("quantization_config", None)
    with pytest.raises(ValueError):
        probe_module.SparseHFExporter(
            SimpleNamespace(**options), [], model_name="qwen3moe", quantization_config=quantization
        )


def _cpu_gather_worker(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        for rows in ([[0], [31]], [[1, 13, 0], [3, 0, 2]], [[0, 0], [0, 0]]):
            for dtype in (torch.bfloat16, torch.float32):
                for budget in (12, 128):
                    pieces = [
                        [torch.arange(n, dtype=torch.int32) + r * 100 + s * 40 for s, n in enumerate(row)]
                        for r, row in enumerate(rows)
                    ]
                    indices = torch.cat(pieces[rank])
                    values = indices.to(dtype)

                    class Workspace(gather_module.GatherWorkspace):
                        def tensor(self, key, size, reference, budget=budget, indices=indices, values=values):
                            if key in {"recv_indices", "recv_values"}:
                                assert size * (indices.element_size() + values.element_size()) <= budget
                            return super().tensor(key, size, reference)

                    workspace = Workspace()
                    previous = None
                    for _ in range(2):
                        result = gather_module.gather_slot_entries_to_rank0(
                            indices,
                            values,
                            torch.tensor(rows[rank]),
                            max_round_bytes=budget,
                            workspace=workspace,
                        )
                        if rank == 0:
                            for s, (actual_indices, actual_values) in enumerate(result):
                                expected = torch.cat([pieces[r][s] for r in range(2)])
                                assert torch.equal(actual_indices, expected)
                                assert torch.equal(actual_values, expected.to(dtype))
                                if previous is not None:
                                    assert torch.equal(previous[s][0], expected)
                                    assert torch.equal(previous[s][1], expected.to(dtype))
                            previous = result
                        else:
                            assert result is None
    finally:
        dist.destroy_process_group()


def test_sparse_gather_cpu_oversized_slots_and_total_receive_budget(tmp_path):
    mp.spawn(_cpu_gather_worker, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=2, join=True)


def _load_cpu_module(name, stubs):
    """Keep stubbed dependencies local to this test."""
    spec = importlib.util.find_spec(f"vime.backends.megatron_utils.{name}")
    module = importlib.util.module_from_spec(spec)
    with _unit_stubs.isolated_sys_modules((*stubs, "ray", "ray.actor")):
        _unit_stubs.install_ray_stub()
        sys.modules.update(stubs)
        spec.loader.exec_module(module)
    return module


def _cpu_updater_module():
    return _load_cpu_module(
        "update_weight.update_weight_from_sparse",
        {
            "vime.backends.megatron_utils.update_weight.common": SimpleNamespace(VimeRayWeightSyncClient=None),
            "vllm.distributed.weight_transfer.factory": SimpleNamespace(WeightTransferTrainerFactory=None),
            "vllm.distributed.weight_transfer.sparse_nccl_engine": SimpleNamespace(SparseWeightPatch=SimpleNamespace),
        },
    )


@pytest.mark.parametrize("offload,fail_update", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("with_ref,with_teacher", [(False, False), (True, False), (False, True), (True, True)])
def test_sparse_update_restores_actor_before_seed_and_snapshot(
    coordinate_converter, monkeypatch, offload, fail_update, with_ref, with_teacher
):
    probe_module, _, converter = coordinate_converter
    live = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0, 4.0]))
    original = live.detach().clone()
    name = "module.module.decoder.final_layernorm.weight"
    events = []

    class Base:
        def init(self, args, role, *unused):
            self.args, self.role = args, role

    class Backuper:
        def __init__(self, source_getter):
            self.source_getter, self.weights = source_getter, {}

        @property
        def backup_tags(self):
            return list(self.weights)

        def backup(self, tag):
            self.weights[tag] = {k: v.detach().clone() for k, v in self.source_getter()}

        def get(self, tag):
            return self.weights[tag]

        def restore(self, tag):
            events.append(tag)
            with torch.no_grad():
                for key, value in self.source_getter():
                    value.copy_(self.weights[tag][key])

    stubs = {
        f"vime.backends.megatron_utils.{module}": MagicMock()
        for module in ("checkpoint", "cp_utils", "data", "hf_checkpoint_saver", "initialize", "loss", "model")
    }
    stubs.update(
        {
            "torch_memory_saver": SimpleNamespace(torch_memory_saver=SimpleNamespace(disable=nullcontext)),
            "transformers": MagicMock(),
            "vime.observability.logging_utils": MagicMock(),
            "vime.observability.train_metric_utils": MagicMock(),
            "vime.ray.train_actor": SimpleNamespace(TrainRayActor=Base),
            "vime.utils.data": MagicMock(),
        }
    )
    module = _load_cpu_module("actor", stubs)
    module.TensorBackuper = Backuper
    module.mpu = MagicMock()
    module.mpu.get_virtual_pipeline_model_parallel_world_size.return_value = 1
    module.dist = SimpleNamespace(get_rank=lambda: 0, barrier=lambda **kw: None)
    module.megatron_lifecycle = MagicMock()
    module.is_megatron_main_rank = lambda: False
    module.TrainProfiler = MagicMock()
    module.load_hf_config = lambda *a, **kw: SimpleNamespace()
    module.get_gloo_group = lambda: None
    module.initialize_model_and_optimizer = lambda *a: ([live], None, None, -1)
    module.named_params_and_buffers = lambda *a: [(name, live)]
    module.create_weight_updater = MagicMock()
    module.clear_memory = module.print_memory = MagicMock()
    module.monkey_patch_torch_dist = module.register_default_process_group = MagicMock()
    module.reload_process_groups = lambda: events.append("reload")
    actor = module.MegatronTrainRayActor()

    def load_other(tag, path):
        with torch.no_grad():
            live.fill_(10 if tag == "ref" else 20)
        actor.weights_backuper.backup(tag)
        actor._active_model_tag = tag

    actor.load_other_checkpoint = load_other
    actor.sleep = lambda: events.append("sleep")
    args = SimpleNamespace(
        debug_rollout_only=False,
        offload_train=offload,
        distributed_timeout_minutes=1,
        num_gpus_per_node=1,
        hf_checkpoint="unused",
        ref_load="ref",
        opd_teacher_load="teacher",
        vocab_size=4,
        start_rollout_id=None,
        model_name="qwen3",
        rollout_data_postprocess_path=None,
        kv_channels=2,
        hidden_size=4,
        num_attention_heads=2,
        num_query_groups=1,
    )
    # Skip the training timer started by @with_defer.
    module.MegatronTrainRayActor.init.__wrapped__(actor, args, "actor", with_ref, with_teacher)
    events.clear()
    # Already-active actor weights can be newer than their CPU backup. Do not
    # restore that stale backup at the resident-actor update boundary.
    if not offload and not with_ref and not with_teacher:
        with torch.no_grad():
            live.add_(5)
        original = live.detach().clone()
    args.debug_train_only = False
    args.rollout_external = True
    args.use_fault_tolerance = False
    args.use_critic = False
    args.colocate = False
    args.dspark_enabled = False
    actor.rollout_manager = SimpleNamespace(
        get_updatable_engines_and_lock=SimpleNamespace(remote=lambda: ([object()], None, 0, [1], [0], [{}]))
    )
    sent = []

    def send(*, resume_generation):
        assert not resume_generation
        events.append("send")
        if fail_update:
            raise RuntimeError("sparse update failed")
        sent.append(live.detach().clone())

    actor.weight_updater = SimpleNamespace(update_weights=send, requires_live_weights=True)

    def wake():
        events.append("wake")
        actor._switch_model("actor")

    actor.wake_up = wake
    if fail_update:
        with pytest.raises(RuntimeError, match="sparse update failed"):
            actor.update_weights(resume_generation=False)
        assert events == ["wake", "actor", "send", "sleep"]
        return

    actor.update_weights(resume_generation=False)
    assert actor._active_model_tag == "actor"
    assert torch.equal(sent[0], original)
    expected_events = (
        ["wake", "actor", "send", "sleep"] if offload else (["actor"] if with_ref or with_teacher else []) + ["send"]
    )
    assert events == expected_events

    seed = dict(converter.convert_to_hf(args, "qwen3", name, live.detach().clone(), quantization_config=None))
    info = SimpleNamespace(name=name, attrs={})
    record = SimpleNamespace(
        param=live,
        contributes=True,
        megatron_name=name,
        slots=None,
        hf_vocab_size=4,
        module=None,
        gather_group=None,
        probe=probe_module.SparseHFProbe(args, "qwen3", info, 0, 1),
    )
    # Only the accelerator access boundary is replaced for this CPU regression.
    monkeypatch.setattr(megatron_delta_export, "_device_shard", lambda record: record.param.detach().view(-1))
    snapshots = {}
    megatron_delta_export.prime_delta_snapshots([record], snapshots)
    assert torch.equal(snapshots[name], original)
    assert snapshots[name].data_ptr() != live.data_ptr()
    with torch.no_grad():
        live[1] = 0
        live[3] = 11
    entries = list(megatron_delta_export.iter_delta_entries([record], snapshots))
    slots, _, counts, indices, values, _ = entries[0]
    assert counts.tolist() == [2]
    assert indices.tolist() == [1, 3]
    reconstructed = next(iter(seed.values())).clone().view(-1)
    reconstructed[indices.long()] = values
    expected = dict(converter.convert_to_hf(args, "qwen3", name, live.detach(), quantization_config=None))
    assert torch.equal(reconstructed, expected[slots[0][0]].view(-1))
    assert torch.equal(snapshots[name], live.detach())


@pytest.mark.parametrize(
    "args, pin", [({}, True), ({"pin_cpu_params": True}, True), ({"pin_cpu_params": False}, False)]
)
def test_sparse_seed_respects_cpu_pinning(monkeypatch, args, pin):
    module = _cpu_updater_module()
    module.accelerator = SimpleNamespace(synchronize=lambda: None)
    updater = make_updater(module, offload_train=False, **args)
    updater._seeded = False
    updater._begin_update = updater._finish_update = updater._send_seed = MagicMock()
    updater._sync_update_state = lambda error: (error is not None, False)
    local = torch.ones(2)
    updater._index = [SimpleNamespace(param=local, contributes=True, megatron_name="weight")]
    monkeypatch.setattr(megatron_delta_export, "_device_shard", lambda record: local)
    allocate = MagicMock()
    monkeypatch.setattr(torch, "empty_like", allocate)

    updater.update_weights()

    allocate.assert_called_once_with(local, device="cpu", pin_memory=pin)
    allocate.return_value.copy_.assert_called_once_with(local, non_blocking=pin)


@pytest.mark.parametrize("resume_generation", [True, False])
@pytest.mark.parametrize(
    "interval,version,recovering,flush",
    [(0, 5, False, True), (0, 6, False, False), (2, 6, False, False), (2, 7, False, True), (0, 6, True, True)],
)
def test_sparse_cache_policy(interval, version, recovering, flush, resume_generation):
    module = _cpu_updater_module()
    module.dist = SimpleNamespace(get_rank=lambda: 0)
    module.ray = SimpleNamespace(get=lambda refs: refs)
    module.accelerator = SimpleNamespace(synchronize=lambda: None)
    updater = make_updater(module, flush_cache_interval=interval, update_weight_start_version=4)
    updater.weight_version = version
    updater._requires_full_seed = recovering
    engine = MagicMock()
    updater.rollout_engines = [engine]
    updater._client = MagicMock()
    updater._begin_update(resume_generation=resume_generation)
    expected_mode = "abort" if flush or not resume_generation else "in_place"
    engine.pause_generation.remote.assert_called_once_with(mode=expected_mode)
    assert engine.flush_cache.remote.call_count == int(flush)
    updater._client.start_weight_update.assert_called_once_with()
    engine.get_weight_version.remote.return_value = str(version)
    updater._finish_update(resume_generation=resume_generation)
    updater._client.finish_weight_update.assert_called_once_with(str(version))
    assert engine.continue_generation.remote.call_count == int(resume_generation)


def _local_failure_worker(rank, rendezvous):
    module = _cpu_updater_module()
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=15))
    module.get_gloo_group = lambda: dist.group.WORLD
    try:

        def probe(iterator):
            if rank == 1:
                raise ValueError("bad local probe")
            return []

        def entries(*args, **kwargs):
            if rank == 1:
                raise ValueError("missing local snapshot")
            yield [("w", (1,))], "float32", torch.tensor([1]), torch.tensor([0]), torch.ones(1), dist.group.WORLD

        def snapshot(*args, **kwargs):
            if rank == 1:
                raise RuntimeError("injected snapshot failure")

        module.build_local_export_index = probe
        module.iter_delta_entries = entries
        module.exchange_slot_tables = MagicMock()
        module.gather_and_consume = MagicMock()
        module.prime_delta_snapshots = snapshot
        module.accelerator = SimpleNamespace(synchronize=lambda: None)
        for stage in ("probe", "validation", "delta", "snapshot"):
            updater = make_updater(
                module,
                offload_train=False,
                update_weight_delta_batch_gather=1,
                update_weight_delta_batch_diff=1,
                update_weight_buffer_size=128,
            )
            updater._iterator = object()
            value = float("nan") if rank == 1 and stage == "validation" else 1.0
            updater._index = None if stage == "probe" else [SimpleNamespace(param=torch.tensor([value]))]
            updater._begin_update = lambda resume_generation: None
            updater._recover_before_payload = MagicMock()
            updater._seeded = stage != "snapshot"
            updater._send_seed = lambda u=updater: setattr(u, "_payload_started", rank == 0)
            module.logger = MagicMock()
            local_error = RuntimeError if stage == "snapshot" else ValueError
            with pytest.raises(local_error if rank == 1 else module._PeerUpdateError):
                updater.update_weights()
            if stage == "snapshot":
                updater._recover_before_payload.assert_not_called()
                assert updater._failed and updater._requires_full_seed
                if rank == 1:
                    assert module.logger.exception.call_args.args[1:] == (2, rank, "snapshot allocation/copy")
            else:
                updater._recover_before_payload.assert_called_once_with(resume_generation=True)
            assert module.logger.exception.call_count == int(rank == 1)
            module.exchange_slot_tables.assert_not_called()
            module.gather_and_consume.assert_not_called()
            # An unmatched collective on either rank prevents this barrier from completing.
            dist.barrier()
    finally:
        dist.destroy_process_group()


def test_sparse_local_failure_precedes_next_collective(tmp_path):
    mp.spawn(_local_failure_worker, args=(f"file://{tmp_path / 'local-failure'}",), nprocs=2, join=True)


def _seed_publication_worker(rank, rendezvous, capacity, fail):
    module = _cpu_updater_module()
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=15))
    visited, published = [], []
    try:

        def chunks():
            for number in range(2):
                # Models the next export's collective; entering this after a
                # peer has switched to error reduction is the reported bug.
                dist.barrier()
                visited.append(number)
                yield [(f"weight{number}", torch.tensor([1.0, 2.0]))] if rank == 0 else []

        def publish(patches):
            published.extend(p.name for p in patches)
            if fail:
                raise ValueError("injected first-chunk send failure")

        module.get_gloo_group = lambda: dist.group.WORLD
        updater = make_updater(module, update_weight_buffer_size=capacity)
        updater._iterator = SimpleNamespace(get_hf_weight_chunks=chunks)
        updater._publish_flush = publish
        if fail:
            with pytest.raises((ValueError, RuntimeError)):
                updater._send_seed()
            assert visited == [0]
            assert published == (["weight0"] if rank == 0 else [])
        else:
            updater._send_seed()
            assert visited == [0, 1]
            assert bool(published) == (rank == 0)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("capacity", [8, 128], ids=["bucket-add-send", "explicit-flush-send"])
@pytest.mark.parametrize("fail", [False, True], ids=["success", "first-chunk-failure"])
def test_seed_publication_result_precedes_next_export_collective(tmp_path, capacity, fail):
    mp.spawn(
        _seed_publication_worker, args=(f"file://{tmp_path / 'seed-rendezvous'}", capacity, fail), nprocs=2, join=True
    )


@pytest.mark.parametrize("retry_failure", [None, "cleanup", "seed", "finish", "version"])
def test_partial_update_reconnect_stays_paused_until_full_seed(retry_failure):
    module = _cpu_updater_module()
    expected = torch.tensor([9.0, 8.0])
    receiver = torch.tensor([1.0, 2.0])
    state = {"active": False, "version": "1", "resumes": 0, "failure": None}
    events = []

    def remote(fn):
        return SimpleNamespace(remote=fn)

    def resume():
        assert torch.equal(receiver, expected), "resumed generation with mixed weights"
        state["resumes"] += 1
        events.append("resume")

    engine = SimpleNamespace(
        _actor_id="receiver",
        pause_generation=remote(lambda mode: events.append("pause")),
        flush_cache=remote(lambda: None),
        continue_generation=remote(resume),
        get_weight_version=remote(lambda: state["version"]),
    )

    class Client:
        def __init__(self, *a):
            pass

        def start_weight_update(self):
            if state["active"]:
                raise RuntimeError("old receiver session still active")
            state["active"] = True

        def finish_weight_update(self, version):
            if state["failure"] in {"cleanup", "finish"}:
                raise RuntimeError("injected finish/cleanup failure")
            state["active"] = False
            state["version"] = "wrong" if state["failure"] == "version" else version

    trainer = SimpleNamespace(shutdown=lambda: None)
    module.dist = SimpleNamespace(
        get_rank=lambda: 0, barrier=lambda **kw: None, broadcast_object_list=lambda *a, **kw: None
    )
    module.get_gloo_group = lambda: None
    module.VimeRayWeightSyncClient = Client
    module.accelerator = SimpleNamespace(weight_transfer_init_info=lambda *a, **kw: kw, synchronize=lambda: None)
    module.WeightTransferTrainerFactory = SimpleNamespace(trainer_init=lambda *a, **kw: trainer)
    module.validate_export_weights = lambda index: None
    module.prime_delta_snapshots = lambda index, snapshots, **kw: snapshots.update(weight=expected.clone())

    updater = make_updater(
        module, rollout_num_gpus_per_engine=1, vllm_pipeline_parallel_size=1, flush_cache_interval=1
    )
    updater._client = Client()
    updater._trainer = trainer
    updater._snapshots["weight"] = receiver.clone()
    updater.rollout_engines = [engine]
    updater._ensure_export_index = lambda: None
    updater._sync_update_state = lambda error: (error is not None, updater._payload_started)

    def partial_delta():
        updater._payload_started = True
        receiver[0] = expected[0]
        raise ValueError("second chunk validation failed")

    updater._send_sparse_delta = partial_delta
    with pytest.raises(ValueError, match="second chunk"):
        updater.update_weights()
    assert updater._requires_full_seed and updater._failed
    assert not torch.equal(receiver, expected)
    updater.connect_rollout_engines([engine], None)
    assert updater._requires_full_seed and not updater._seeded
    assert not updater._snapshots and state["resumes"] == 0
    state["failure"] = "cleanup" if retry_failure == "cleanup" else None
    with pytest.raises(RuntimeError, match="old receiver session"):
        updater.update_weights()
    assert updater._requires_full_seed and state["resumes"] == 0

    state["failure"] = retry_failure if retry_failure != "cleanup" else None
    updater.connect_rollout_engines([engine], None)
    # A failed cleanup still leaves the old session active. Clean it on the
    # next failed start; it must remain paused throughout.
    if state["active"]:
        with pytest.raises(RuntimeError, match="old receiver session"):
            updater.update_weights()
        assert state["resumes"] == 0
        updater.connect_rollout_engines([engine], None)

    def full_seed():
        events.append("seed")
        updater._payload_started = True
        if state["failure"] == "seed":
            raise ValueError("recovery seed failed")
        receiver.copy_(expected)

    updater._send_seed = full_seed
    updater._send_sparse_delta = lambda: pytest.fail("partial receiver requires full seed")
    if retry_failure in {"seed", "finish", "version"}:
        with pytest.raises((ValueError, RuntimeError)):
            updater.update_weights()
        assert updater._requires_full_seed and state["resumes"] == 0
        state["failure"] = None
        updater.connect_rollout_engines([engine], None)
        if state["active"]:
            with pytest.raises(RuntimeError, match="old receiver session"):
                updater.update_weights()
            assert updater._requires_full_seed and state["resumes"] == 0
            updater.connect_rollout_engines([engine], None)
        updater.update_weights()
        assert not updater._requires_full_seed and state["resumes"] == 1
        assert torch.equal(receiver, expected)
    else:
        updater.update_weights()
        assert events[-2:] == ["seed", "resume"]
        assert not updater._requires_full_seed and state["resumes"] == 1
        assert state["version"] == str(updater.weight_version)
        assert torch.equal(receiver, expected)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
