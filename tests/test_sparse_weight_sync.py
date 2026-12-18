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
"""Native sparse weight sync and transfer tests.

The Qwen3-MoE regression (TP2/PP2/EP2, ETP1) requires four GPUs or NPUs and Megatron Core.
The NCCL transfer tests use three GPUs for one sender and two TP receivers.
Selecting CUDA or NPU explicitly makes missing prerequisites an error.
"""

import importlib
import os
import pathlib
import sys
import time
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch as mock_patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

# Keep spawned workers on the checkout under test, not another editable installation.
_repo_root = str(pathlib.Path(__file__).resolve().parents[1])
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from vime.utils import accelerator

CheckpointWeightPatch = load_checkpoint_weight_patches = None
megatron_delta_export = updater_module = None
GatherWorkspace = gather_slot_entries_to_rank0 = None


def _require_accelerator():
    return os.getenv("VIME_ACCELERATOR", "").lower() in {"cuda", "npu"}


def _load_sparse_dependencies():
    global CheckpointWeightPatch, load_checkpoint_weight_patches
    global megatron_delta_export, updater_module
    global GatherWorkspace, gather_slot_entries_to_rank0
    if updater_module is not None:
        return
    if not _require_accelerator():
        pytest.importorskip("vllm", reason="Native sparse engine tests require vLLM")
    from vllm.model_executor.model_loader.checkpoint_weight_patch import (
        CheckpointWeightPatch,
        load_checkpoint_weight_patches,
    )

    # Adaptor must not parse pytest arguments, including inside spawned workers.
    with mock_patch.object(sys, "argv", [sys.argv[0]]):
        import vime.backends.megatron_utils  # noqa: F401

        if "megatron_adaptor" in sys.modules:
            from megatron_adaptor.utils.args_utils import get_mindspeed_args, set_full_args

            set_full_args(get_mindspeed_args(get_defaults=True))
    from vime.backends.megatron_utils.delta_sync import megatron_delta_export
    from vime.backends.megatron_utils.delta_sync.sparse_gather import GatherWorkspace, gather_slot_entries_to_rank0
    from vime.backends.megatron_utils.update_weight import update_weight_from_sparse as updater_module


@pytest.fixture(scope="module", autouse=True)
def sparse_dependencies():
    _load_sparse_dependencies()


TP = 2
PP = 2
EP = 2


def unpack_hf_experts(weights):
    """Keep the regression checkpoint in VIME's per-expert HF coordinates."""
    result = {}
    for name, weight in weights.items():
        if name.endswith(".experts.gate_up_proj"):
            prefix = name.removesuffix(".gate_up_proj")
            for expert, fused in enumerate(weight):
                gate, up = fused.chunk(2, dim=0)
                result[f"{prefix}.{expert}.gate_proj.weight"] = gate.clone()
                result[f"{prefix}.{expert}.up_proj.weight"] = up.clone()
        elif name.endswith(".experts.down_proj"):
            prefix = name.removesuffix(".down_proj")
            for expert, down in enumerate(weight):
                result[f"{prefix}.{expert}.down_proj.weight"] = down.clone()
        else:
            result[name] = weight
    return result


def _build_tiny_qwen3_moe_checkpoint(rank: int, cfg_dir: str) -> str:
    """Keep real Qwen3-MoE mappings while making four-rank tests inexpensive."""
    from transformers import AutoConfig

    hf_config = AutoConfig.for_model(
        "qwen3_moe",
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        vocab_size=512,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    hf_config.architectures = ["Qwen3MoeForCausalLM"]
    if rank == 0 and not pathlib.Path(cfg_dir, "model.safetensors").exists():
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_config(hf_config).to(torch.bfloat16)
        model.save_pretrained(cfg_dir, state_dict=unpack_hf_experts(model.state_dict()), safe_serialization=True)
        del model
    dist.barrier()
    return cfg_dir


def _compare_sparse_with_full_weights(model, cfg_dir, rank):
    """Require sparse reconstruction to equal full export, including untouched weights."""
    from vime.backends.megatron_utils.delta_sync.megatron_delta_export import (
        build_local_export_index,
        exchange_slot_tables,
        iter_delta_entries,
        prime_delta_snapshots,
        validate_export_weights,
    )
    from vime.backends.megatron_utils.delta_sync.sparse_gather import gather_and_consume, iter_gather_batches
    from vime.backends.megatron_utils.delta_sync.sparse_hf_export import SparseHFExporter

    args = SimpleNamespace(
        hf_checkpoint=cfg_dir,
        update_weight_buffer_size=4096,
        vocab_size=512,
        hidden_size=64,
        kv_channels=16,
        num_attention_heads=4,
        num_query_groups=2,
        num_experts=4,
        dspark_enabled=False,
    )
    iterator = SparseHFExporter(args, model, model_name="qwen3moe", quantization_config=None)
    index = build_local_export_index(iterator)
    exchange_slot_tables(index)
    assert all(record.param is None or record.param.device.type == accelerator.device_type() for record in index)

    # Exercise PP placeholders with FP32 owner rows alongside BF16 matrices.
    for record in index:
        if record.param is not None and record.param.ndim == 1:
            record.param.data = record.param.data.float()
    iterator = SparseHFExporter(args, model, model_name="qwen3moe", quantization_config=None)
    index = build_local_export_index(iterator)
    exchange_slot_tables(index)
    assert {record.dtype for record in index} == {torch.bfloat16, torch.float32}

    def export():
        return {
            name: weight.detach().cpu().clone() for chunk in iterator.get_hf_weight_chunks() for name, weight in chunk
        }

    accumulated = export()
    from safetensors.torch import load_file

    checkpoint_weights = load_file(str(pathlib.Path(cfg_dir, "model.safetensors")))
    assert accumulated.keys() == checkpoint_weights.keys(), "Full VIME export must cover every checkpoint parameter"
    for name, value in checkpoint_weights.items():
        actual = accumulated[name].to(value.dtype).contiguous()
        assert torch.equal(actual.view(torch.uint8), value.contiguous().view(torch.uint8)), name
    snapshots = {}
    prime_delta_snapshots(index, snapshots, pin=False)
    accelerator.synchronize()
    with torch.no_grad():
        for record in index:
            if record.param is not None:
                record.param.view(-1)[::97] += 0.25
    # Simulate the post-wake refresh against live shards while preserving the
    # pre-update baseline. The comparison below must still match full export.
    refreshed = make_updater(updater_module, offload_train=True)
    refreshed._iterator = iterator
    refreshed._index = index
    refreshed._snapshots = snapshots
    snapshot_ids = {name: id(value) for name, value in snapshots.items()}
    for record in index:
        record.gather_group = object()  # A retired process group must not survive.
    refreshed._ensure_export_index()
    assert refreshed._index is index
    assert all(record.gather_group is dist.group.WORLD for record in index)
    assert {name: id(value) for name, value in snapshots.items()} == snapshot_ids
    validate_export_weights(index)
    expected = export()
    updates = [0]

    def consume(name, dtype, shape, positions, values):
        assert tuple(accumulated[name].shape) == tuple(shape)
        accumulated[name].view(-1).index_copy_(0, positions.cpu().long(), values.cpu())
        updates[0] += values.numel()

    workspaces = {}
    for batch in iter_gather_batches(iter_delta_entries(index, snapshots), 4):
        _, _, _, _, positions, values = batch
        assert positions.device.type == values.device.type == accelerator.device_type()
        gather_and_consume(batch, 4096, workspaces, consume)
    if rank == 0:
        assert updates[0] > 0
        assert accumulated.keys() == expected.keys()
        for name, value in expected.items():
            actual = accumulated[name]
            assert actual.dtype == value.dtype and actual.shape == value.shape, name
            assert torch.equal(actual.view(torch.uint8), value.view(torch.uint8)), name
        print(f"SPARSE VS FULL PASS: tensors={len(expected)} updates={updates[0]} bitwise_equal=True", flush=True)
        print("SPARSE-OFFLOAD-REFRESH PASS: retained baseline diff matches full export", flush=True)
    dist.barrier()


def _run_sparse_full_comparison(rank, cfg_dir):
    """Exercise real process groups using native VIME-loaded local parameter shards."""
    from megatron.core import parallel_state as mpu
    from megatron.core.transformer.transformer_config import TransformerConfig
    from transformers import AutoConfig

    from vime.backends.megatron_utils.hf_to_megatron.common import SafetensorReader
    from vime.backends.megatron_utils.hf_to_megatron.qwen import qwen_moe_hf_tensor

    mpu.initialize_model_parallel(
        tensor_model_parallel_size=TP,
        pipeline_model_parallel_size=PP,
        expert_model_parallel_size=EP,
        expert_tensor_parallel_size=1,
    )
    cfg_dir = _build_tiny_qwen3_moe_checkpoint(rank, cfg_dir)
    hf_config = AutoConfig.from_pretrained(cfg_dir)
    reader = SafetensorReader(cfg_dir)
    config = TransformerConfig(
        num_layers=2,
        hidden_size=64,
        num_attention_heads=4,
        num_query_groups=2,
        ffn_hidden_size=128,
        num_moe_experts=4,
        moe_ffn_hidden_size=64,
        tensor_model_parallel_size=TP,
        pipeline_model_parallel_size=PP,
        pipeline_dtype=torch.bfloat16,
        expert_model_parallel_size=EP,
        expert_tensor_parallel_size=1,
    )
    root = torch.nn.Module()
    root.config = config

    def register(name, global_name, partition_dim=None, expert=False):
        full = qwen_moe_hf_tensor(global_name, reader, hf_config)
        size = mpu.get_expert_tensor_parallel_world_size() if expert else TP
        tp_rank = mpu.get_expert_tensor_parallel_rank() if expert else mpu.get_tensor_model_parallel_rank()
        value = full if partition_dim is None else full.chunk(size, dim=partition_dim)[tp_rank]
        parameter = torch.nn.Parameter(value.clone().to(accelerator.device()).to(torch.bfloat16))
        parameter.tensor_model_parallel = partition_dim is not None
        parameter.partition_dim = partition_dim if partition_dim is not None else -1
        parameter.partition_stride = 1
        module = root
        parts = ("module.module." + name).split(".")
        for part in parts[:-1]:
            if part not in module._modules:
                module.add_module(part, torch.nn.Module())
            module = module._modules[part]
        module.register_parameter(parts[-1], parameter)

    stage = mpu.get_pipeline_model_parallel_rank()
    if stage == 0:
        register("embedding.word_embeddings.weight", "embedding.word_embeddings.weight", 0)
    else:
        register("output_layer.weight", "output_layer.weight", 0)
        register("decoder.final_layernorm.weight", "decoder.final_layernorm.weight")
    for suffix, dim in [
        ("self_attention.linear_qkv.weight", 0),
        ("self_attention.linear_proj.weight", 1),
        ("self_attention.linear_qkv.layer_norm_weight", None),
        ("self_attention.q_layernorm.weight", None),
        ("self_attention.k_layernorm.weight", None),
        ("pre_mlp_layernorm.weight", None),
        ("mlp.router.weight", None),
    ]:
        register(f"decoder.layers.0.{suffix}", f"decoder.layers.{stage}.{suffix}", dim)
    for local_expert in range(2):
        expert = mpu.get_expert_model_parallel_rank() * 2 + local_expert
        for projection, dim in [(1, 0), (2, 1)]:
            register(
                f"decoder.layers.0.mlp.experts.linear_fc{projection}.weight{local_expert}",
                f"decoder.layers.{stage}.mlp.experts.linear_fc{projection}.weight{expert}",
                dim,
                expert=True,
            )
    try:
        _compare_sparse_with_full_weights([root], cfg_dir, rank)
    finally:
        mpu.destroy_model_parallel()


class _TPShardModel(torch.nn.Module):
    """Minimal loader fixture that owns one half of a full HF tensor."""

    def __init__(self, rank, shard=None):
        super().__init__()
        self.rank = rank
        if shard is None:
            shard = torch.arange(8, dtype=torch.bfloat16).reshape(4, 2)[rank * 2 : rank * 2 + 2].clone()
        self.weight = torch.nn.Parameter(shard)

    def load_weights(self, weights):
        if isinstance(weights, dict):
            weights = weights.items()
        for name, weight in weights:
            assert name == "weight"
            self.weight.data.copy_(weight.chunk(2)[self.rank])
        return {"weight"}


def make_updater(module, **args):
    cls = module.UpdateWeightFromSparse
    instance = cls.__new__(cls)
    instance.args = SimpleNamespace(**args)
    instance._client = object()
    instance._failed = False
    instance._requires_full_seed = False
    instance._seeded = True
    instance._needs_reconnect = False
    instance._payload_started = False
    instance.weight_version = 1
    instance._index, instance._snapshots, instance._gather_workspaces = [], {}, {}
    return instance


@pytest.fixture
def updater(monkeypatch):
    instance = make_updater(updater_module)
    instance._begin_update = lambda resume_generation: None
    instance._ensure_export_index = lambda: None
    monkeypatch.setattr(updater_module, "validate_export_weights", lambda index: None)
    instance._sync_update_state = lambda error: (error is not None, instance._payload_started)
    monkeypatch.setattr(updater_module.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(updater_module.dist, "barrier", lambda **kwargs: None)
    monkeypatch.setattr(updater_module, "get_gloo_group", lambda: None)
    return instance


@pytest.mark.unit
def test_offload_index_refresh_preserves_layout_and_snapshots(monkeypatch):
    instance = make_updater(updater_module, offload_train=True)
    instance._sync_update_state = lambda error: (error is not None, False)
    old = torch.nn.Parameter(torch.ones(2))
    restored = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    record = SimpleNamespace(megatron_name="weight", param=old, gather_group=object(), slots=[("weight", (2,))])
    instance._index = [record]
    instance._gather_workspaces = {("retired-group", "float32"): object()}
    instance._snapshots = {"weight": old.detach().clone()}
    snapshot = instance._snapshots["weight"]
    instance._iterator = SimpleNamespace(local_weights=lambda: {"weight": restored})
    monkeypatch.setattr(
        updater_module, "build_local_export_index", lambda *a: pytest.fail("static layout was rebuilt")
    )
    instance._ensure_export_index()
    assert record.param is restored
    assert record.gather_group is dist.group.WORLD
    assert instance._gather_workspaces == {}
    assert record.slots == [("weight", (2,))]
    assert instance._snapshots["weight"] is snapshot
    assert torch.equal(snapshot, torch.ones(2))
    assert instance._seeded


@pytest.mark.unit
@pytest.mark.parametrize(
    "scenario,expected",
    [
        ("same", True),
        ("replacement", False),
        ("version", False),
        ("query-failure", False),
        ("partial-failure", False),
        ("normal-disconnect", False),
    ],
)
def test_suspended_baseline_requires_same_receiver_version(monkeypatch, scenario, expected):
    instance = make_updater(updater_module)
    engine = SimpleNamespace(_actor_id="original", get_weight_version=SimpleNamespace(remote=lambda: "1"))
    instance._suspended_baseline = (("original",), 1)
    if scenario == "replacement":
        engine._actor_id = "replacement"
    elif scenario == "version":
        engine.get_weight_version.remote = lambda: "0"
    elif scenario == "partial-failure":
        instance._failed = True
    elif scenario == "normal-disconnect":
        instance._trainer = None
        instance.disconnect_rollout_engines()
    monkeypatch.setattr(updater_module.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(updater_module, "get_gloo_group", lambda: None)
    monkeypatch.setattr(updater_module.dist, "broadcast_object_list", lambda *a, **kw: None)

    def get(refs):
        if scenario == "query-failure":
            raise RuntimeError("receiver unavailable")
        return refs

    monkeypatch.setattr(updater_module.ray, "get", get)
    assert instance._can_resume_baseline([engine]) is expected


@pytest.mark.unit
@pytest.mark.parametrize("restored", [None, torch.ones(3), torch.ones(2, dtype=torch.float64)])
def test_offload_layout_changes_cannot_reuse_cached_slots(restored):
    instance = make_updater(updater_module, offload_train=True)
    instance._sync_update_state = lambda error: (error is not None, False)
    record = SimpleNamespace(megatron_name="weight", param=torch.ones(2), gather_group=dist.group.WORLD)
    instance._index = [record]
    instance._iterator = SimpleNamespace(local_weights=lambda: {} if restored is None else {"weight": restored})
    with pytest.raises(ValueError, match="layout changed"):
        instance._ensure_export_index()


@pytest.mark.unit
@pytest.mark.parametrize("receiver_version,expected_send", [("1", "delta"), ("0", "seed")])
def test_suspend_connect_update_preserves_only_verified_baseline(
    updater, monkeypatch, receiver_version, expected_send
):
    updater.args = SimpleNamespace(rollout_num_gpus_per_engine=1)
    engine = SimpleNamespace(
        _actor_id="same-actor", get_weight_version=SimpleNamespace(remote=lambda: receiver_version)
    )
    updater.rollout_engines = [engine]
    updater._trainer = SimpleNamespace(shutdown=lambda: None)
    updater._snapshots = {"weight": torch.ones(2)}
    snapshots = updater._snapshots
    snapshot = snapshots["weight"]
    index = updater._index
    monkeypatch.setattr(updater_module.ray, "get", lambda refs: refs)
    monkeypatch.setattr(updater_module.ray._private.services, "get_node_ip_address", lambda: "127.0.0.1")
    monkeypatch.setattr(updater_module.dist, "broadcast_object_list", lambda *a, **kw: None)
    monkeypatch.setattr(updater_module.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(updater_module.accelerator, "weight_transfer_init_info", lambda transport, **kwargs: kwargs)
    monkeypatch.setattr(
        updater_module.WeightTransferTrainerFactory,
        "trainer_init",
        lambda *a, **kw: SimpleNamespace(shutdown=lambda: None),
    )
    monkeypatch.setattr(updater_module, "prime_delta_snapshots", lambda *a, **kw: None)
    updater.suspend_rollout_engines()
    assert updater._client is None
    updater.connect_rollout_engines([engine], None)
    if expected_send == "delta":
        assert updater._index is index
        assert updater._snapshots is snapshots and snapshots["weight"] is snapshot
    else:
        assert updater._index is None and not updater._snapshots
    sent = []
    updater._send_sparse_delta = lambda: sent.append("delta")
    updater._send_seed = lambda: sent.append("seed")
    updater._finish_update = lambda resume_generation: None
    updater.update_weights()
    assert sent == [expected_send]


@pytest.mark.unit
@pytest.mark.parametrize("release", [None, "suspend", "disconnect"])
def test_actor_offload_sleep_wake_order(monkeypatch, release):
    module = importlib.import_module("vime.backends.megatron_utils.actor")
    events = []
    for name in ("clear_memory", "print_memory", "reset_cuda_stack_size"):
        monkeypatch.setattr(module, name, lambda *a, **kw: None)
    monkeypatch.setattr(module, "destroy_process_groups", lambda: events.append("destroy"))
    monkeypatch.setattr(module, "reload_process_groups", lambda: events.append("reload"))
    monkeypatch.setattr(
        module,
        "torch_memory_saver",
        SimpleNamespace(
            pause=lambda: events.append("pause"),
            resume=lambda: events.append("resume"),
        ),
    )
    monkeypatch.setattr(module.mpu, "get_pipeline_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(module.accelerator, "current_device", lambda: 0)
    monkeypatch.setattr(module.dist, "barrier", lambda **kw: events.append("barrier"))
    updater = SimpleNamespace(disconnect_rollout_engines=lambda: events.append("disconnect"))
    if release != "disconnect":
        updater.suspend_rollout_engines = lambda: events.append("suspend")
    actor = SimpleNamespace(
        args=SimpleNamespace(offload_train=True, use_critic=release is not None, colocate=False),
        role="actor",
        _switch_model=lambda name: events.append(name),
        weight_updater=updater,
    )
    module.MegatronTrainRayActor.sleep.__wrapped__(actor)
    module.MegatronTrainRayActor.wake_up.__wrapped__(actor)
    assert events == ([release] if release else []) + ["destroy", "pause", "resume", "reload", "barrier", "actor"]


def _run_gather_regression():
    """Check actual NCCL/HCCL length/split/reuse behavior on the existing process group."""
    rank = dist.get_rank()
    workspace = GatherWorkspace()
    preserved = []
    cases = [
        [[0, 0, 0], [0, 0, 0], [2, 1, 0], [0, 0, 0]],
        [[1, 0, 3], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
        [[1, 3, 0], [0, 2, 1], [2, 0, 4], [0, 0, 0]],
        [[0, 0, 0]] * 4,
        [[2, 1, 2], [1, 3, 1], [2, 0, 2], [1, 1, 0]],
        [[0], [17], [0], [3]],
        [[2, 0], [0, 0], [31, 1], [0, 0]],
    ]
    for dtype in (torch.float32, torch.bfloat16):
        for counts in cases:
            pieces = [
                [torch.arange(size, dtype=torch.int32) + r * 100 + slot * 10 for slot, size in enumerate(row)]
                for r, row in enumerate(counts)
            ]
            indices = torch.cat(pieces[rank]).to(accelerator.device())
            values = torch.cat([piece.float().to(dtype) for piece in pieces[rank]]).to(accelerator.device())
            # Cover noncontiguous caller buffers as well as empty participants.
            indices = torch.stack([indices, indices], dim=1)[:, 0]
            values = torch.stack([values, values], dim=1)[:, 0]
            for budget in (None, 12):

                class BoundedWorkspace(GatherWorkspace):
                    def tensor(self, key, size, reference, budget=budget, indices=indices, values=values):
                        if budget is not None and key in {"recv_indices", "recv_values"}:
                            assert size * (indices.element_size() + values.element_size()) <= budget
                        return super().tensor(key, size, reference)

                result = gather_slot_entries_to_rank0(
                    indices,
                    values,
                    torch.tensor(counts[rank]),
                    max_round_bytes=budget,
                    workspace=workspace if budget is None else BoundedWorkspace(),
                )
                if rank == 0:
                    for slot, (actual_indices, actual_values) in enumerate(result):
                        expected = torch.cat([pieces[r][slot] for r in range(4)])
                        assert torch.equal(actual_indices.cpu(), expected)
                        assert torch.equal(actual_values.cpu(), expected.float().to(dtype))
                        preserved.append((actual_indices, actual_values, expected, dtype))
                else:
                    assert result is None
        dist.barrier()
    # Compact host payloads (including empty peers) must use the selected
    # collective device on both CUDA and NPU, not an implicit torch device.
    host_indices = torch.tensor([rank], dtype=torch.int32) if rank == 2 else torch.empty(0, dtype=torch.int32)
    host_values = host_indices.float()
    normalized = gather_slot_entries_to_rank0(host_indices, host_values, torch.tensor([host_indices.numel()]))
    if rank == 0:
        assert normalized[0][0].device.type == accelerator.device_type()
        assert normalized[0][0].cpu().tolist() == [2]
        assert normalized[0][1].cpu().tolist() == [2.0]
    if rank == 0:
        for indices, values, expected, dtype in preserved:
            assert torch.equal(indices.cpu(), expected)
            assert torch.equal(values.cpu(), expected.float().to(dtype))
        print("SPARSE-GATHER PASS: 28 cases; bounded/oversized-slot/unequal/split/reused; FP32/BF16", flush=True)


def _run_publish_failure_regression():
    """All ranks must stop at the failed batch, using real trainer collectives."""
    rank = dist.get_rank()
    device = accelerator.device()
    for group in (dist.group.WORLD, None):
        for batch_size in (1, 4):
            for failure in (None, "validation", "send"):
                instance = make_updater(
                    updater_module,
                    update_weight_delta_batch_gather=batch_size,
                    update_weight_delta_batch_diff=1,
                    update_weight_buffer_size=8,
                )
                instance._begin_update = lambda resume_generation: None
                instance._ensure_export_index = lambda: None
                recovered, finished, visited, sent = [], [], [], []
                instance._recover_before_payload = lambda resume_generation, out=recovered: out.append(True)
                instance._finish_update = lambda resume_generation, out=finished: out.append(True)

                def send(patches, sent=sent, failure=failure):
                    sent.extend(patches)
                    if failure == "send":
                        raise RuntimeError("injected sender failure")

                instance._trainer = SimpleNamespace(
                    model_update_group=SimpleNamespace(device=device), send_weight_chunk=send
                )

                def entries(*args, visited=visited, group=group, failure=failure, **kwargs):
                    for row in range(2):
                        visited.append(row)
                        count = int(group is not None or rank == 0)
                        values = torch.ones(count, device=device)
                        if failure == "validation" and rank == 0:
                            values.fill_(float("nan"))
                        yield (
                            [(f"weight{row}", (dist.get_world_size(),))],
                            "float32",
                            torch.tensor([count]),
                            torch.full((count,), rank, dtype=torch.int32, device=device),
                            values,
                            group,
                        )

                with pytest.MonkeyPatch.context() as patcher:
                    patcher.setattr(updater_module, "iter_delta_entries", entries)
                    patcher.setattr(updater_module, "validate_export_weights", lambda index: None)
                    if failure:
                        message = (
                            ("Sparse payload" if failure == "validation" else "injected sender failure")
                            if rank == 0
                            else "gather/publish"
                        )
                        with pytest.raises((ValueError, RuntimeError), match=message):
                            instance.update_weights()
                    else:
                        instance.update_weights()
                assert visited == ([0] if failure and batch_size == 1 else [0, 1])
                assert recovered == ([True] if failure == "validation" else [])
                assert instance._failed == (failure == "send")
                assert finished == ([] if failure else [True])
                if rank == 0:
                    expected = 2 * dist.get_world_size() if group is not None else 2
                    assert len(sent) == (0 if failure == "validation" else 1 if failure == "send" else expected)
                dist.barrier()
    if rank == 0:
        print(
            "SPARSE-PUBLISH PASS: 12 cases; batched/residual/direct; validation/send failures and success",
            flush=True,
        )


def _run_offload_refresh_failure_regression():
    rank = dist.get_rank()
    instance = make_updater(updater_module, offload_train=True)
    param = torch.ones(2, device=accelerator.device())
    record = SimpleNamespace(megatron_name="weight", param=param, gather_group=dist.group.WORLD)
    instance._index = [record]
    instance._iterator = SimpleNamespace(local_weights=lambda: {} if rank == 1 else {"weight": param})
    with pytest.raises(ValueError if rank == 1 else RuntimeError):
        instance._ensure_export_index()
    assert record.param is param
    # All ranks must reach this collective after only one rank detects a change.
    dist.barrier()
    if rank == 0:
        print("SPARSE-OFFLOAD-REFRESH-FAILURE PASS: single-rank rejection synchronized", flush=True)


def _distributed_worker(rank, port, cfg_dir):
    """Initialize one rank and guarantee cleanup for success or failed assertions."""
    os.environ.update(
        RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(TP * PP), MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port)
    )
    _load_sparse_dependencies()
    accelerator.set_device(rank)
    store = dist.TCPStore("127.0.0.1", port, is_master=False, timeout=timedelta(seconds=120))
    dist.init_process_group(
        accelerator.process_group_backend(), store=store, rank=rank, world_size=TP * PP, timeout=timedelta(seconds=120)
    )
    from vime.utils.distributed_utils import init_gloo_group

    init_gloo_group()
    try:
        _run_publish_failure_regression()
        _run_gather_regression()
        _run_offload_refresh_failure_regression()
        _run_sparse_full_comparison(rank, cfg_dir)
    finally:
        dist.destroy_process_group()


@pytest.fixture
def distributed_rendezvous(tmp_path):
    """Reserve a unique store and checkpoint directory for the spawned ranks."""
    selected = accelerator.initialize_accelerator()
    if selected is None or selected.name not in {"cuda", "npu"} or selected.device_count() < TP * PP:
        if _require_accelerator():
            pytest.fail("Sparse integration requires four visible GPUs or NPUs")
        pytest.skip("Sparse integration requires four visible GPUs or NPUs")
    store = dist.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False, timeout=timedelta(seconds=120))
    yield store.port, str(tmp_path / "qwen3_moe")
    del store


@pytest.mark.parametrize("rank", [0, 1])
def test_loader_preserves_full_state_across_split_updates(rank):
    """Check repeated/split/empty patches and detect a missed update on each TP shard."""
    model = _TPShardModel(rank)
    expected = torch.arange(8, dtype=torch.bfloat16).reshape(4, 2)
    for round_id in range(3):
        indices = torch.tensor([round_id, 7 - round_id], dtype=torch.int32)
        values = torch.tensor([20 + round_id, 40 + round_id], dtype=torch.bfloat16)
        # Same HF name appears in two wire pieces. Both must be applied.
        patches = [
            CheckpointWeightPatch(
                name="weight",
                shape=(4, 2),
                dtype=values.dtype,
                indices=indices[i : i + 1],
                values=values[i : i + 1],
            )
            for i in range(2)
        ]
        load_checkpoint_weight_patches(model, patches)
        expected.view(-1).index_copy_(0, indices.long(), values)
        assert torch.equal(model.weight.view(torch.int16), expected[rank * 2 : rank * 2 + 2].view(torch.int16))
    load_checkpoint_weight_patches(model, [])


def test_bad_wire_bounds_fail_before_mutation():
    model = _TPShardModel(0)
    before = model.weight.detach().clone()
    patches = [
        CheckpointWeightPatch(
            name="weight",
            shape=(4, 2),
            dtype=torch.float32,
            indices=torch.tensor([8], dtype=torch.int32),
            values=torch.ones(1),
        )
    ]
    with pytest.raises((IndexError, ValueError)):
        load_checkpoint_weight_patches(model, patches)
    assert torch.equal(model.weight, before)


@pytest.mark.unit
def test_sparse_bucket_preserves_checkpoint_coordinates_when_split():
    sent = []
    bucket = updater_module._SparseFlushBucket(16, lambda patches: sent.append(list(patches)))
    bucket.add("weight", (2, 3), torch.tensor([0, 2, 3, 5], dtype=torch.int32), torch.tensor([1.0, 2.0, 3.0, 4.0]))
    bucket.flush()
    assert len(sent) > 1
    assert all(sum(p.indices.numel() * (4 + p.values.element_size()) for p in chunk) <= 16 for chunk in sent)
    patches = [patch for chunk in sent for patch in chunk]
    assert all(patch.full_shape == (2, 3) and patch.indices.dtype == torch.int32 for patch in patches)
    assert torch.equal(torch.cat([patch.indices for patch in patches]), torch.tensor([0, 2, 3, 5], dtype=torch.int32))
    assert torch.equal(torch.cat([patch.values for patch in patches]), torch.tensor([1.0, 2.0, 3.0, 4.0]))


@pytest.mark.unit
@pytest.mark.parametrize("rank,capacity", [(0, 16), (0, 64), (1, 16)], ids=["split", "whole", "non-sender"])
def test_sparse_seed_uses_public_sparse_chunks(monkeypatch, rank, capacity):
    instance = make_updater(updater_module, update_weight_buffer_size=capacity)
    expected = {"weight": torch.arange(6, dtype=torch.float32).reshape(2, 3), "bias": torch.tensor([3.0, 5.0])}
    exported = []

    def export():
        for name, tensor in expected.items():
            exported.append(name)
            yield [(name, tensor)]

    instance._iterator = SimpleNamespace(get_hf_weight_chunks=export)
    sent = []
    instance._trainer = SimpleNamespace(
        model_update_group=SimpleNamespace(device=torch.device("cpu")),
        send_weight_chunk=lambda patches: sent.append(list(patches)),
    )
    monkeypatch.setattr(updater_module.dist, "get_rank", lambda: rank)
    instance._sync_update_state = lambda error: (error is not None, False)
    assert instance._send_seed() is None
    assert exported == list(expected)
    assert instance._payload_started == (rank == 0)
    if rank != 0:
        assert not sent
        return
    assert sent
    actual = {name: torch.full_like(tensor, float("nan")).flatten() for name, tensor in expected.items()}
    for chunk in sent:
        assert sum(p.indices.numel() * (p.indices.element_size() + p.values.element_size()) for p in chunk) <= capacity
        for patch in chunk:
            assert patch.full_shape == tuple(expected[patch.name].shape)
            actual[patch.name].index_copy_(0, patch.indices.long(), patch.values)
    assert all(torch.equal(actual[name], tensor.flatten()) for name, tensor in expected.items())


@pytest.mark.unit
@pytest.mark.parametrize("indices,values", [([-1], [1.0]), ([4], [1.0]), ([1, 1], [1.0, 2.0]), ([0], [float("nan")])])
def test_sparse_payload_rejected_before_engine_send(monkeypatch, indices, values):
    instance = make_updater(updater_module)
    instance._trainer = SimpleNamespace(
        model_update_group=SimpleNamespace(device=torch.device("cpu")),
        send_weight_chunk=lambda patches: pytest.fail("invalid payload reached sender"),
    )
    monkeypatch.setattr(updater_module.dist, "get_rank", lambda: 0)
    patch = updater_module.SparseWeightPatch(
        "weight", torch.tensor(indices, dtype=torch.int32), torch.tensor(values), (4,)
    )
    with pytest.raises(ValueError, match="Sparse payload"):
        instance._publish_flush([patch])
    assert not instance._payload_started


@pytest.mark.unit
def test_sparse_payload_normalizes_noncontiguous_tensors():
    patches = [
        updater_module.SparseWeightPatch(
            name, torch.tensor([0, 99, 3, 99], dtype=torch.int32)[::2], torch.tensor([0.0, 99.0, 7.0, 99.0])[::2], (4,)
        )
        for name in ("first", "second")
    ]
    prepared = updater_module.prepare_sparse_patches(patches, torch.device("cpu"))
    assert all(p.indices.is_contiguous() and p.values.is_contiguous() for p in prepared)
    assert all(p.indices.tolist() == [0, 3] for p in prepared)
    assert all(p.values.tolist() == [0.0, 7.0] for p in prepared)


@pytest.mark.unit
def test_sparse_loader_large_shape_limit_is_explicit():
    patch = updater_module.SparseWeightPatch(
        "large", torch.tensor([0], dtype=torch.int32), torch.tensor([1.0]), (2**31,)
    )
    with pytest.raises(ValueError, match="smaller than 2\\*\\*31"):
        updater_module.prepare_sparse_patches([patch], torch.device("cpu"))


@pytest.mark.unit
@pytest.mark.parametrize(
    "config",
    [None, {"pp_size": 2}, {"pipeline_parallel_size": 2}, {"pcp_size": 2}, {"prefill_context_parallel_size": 2}],
    ids=["args-pp", "external-pp-short", "external-pp", "external-pcp-short", "external-pcp"],
)
def test_sparse_parallel_config_rejected_before_rendezvous(config):
    instance = make_updater(updater_module, vllm_pipeline_parallel_size=2 if config is None else 1)
    instance.disconnect_rollout_engines = lambda: pytest.fail("unsupported config reached connection setup")
    with pytest.raises(ValueError, match="requires inference"):
        instance.connect_rollout_engines([], None, engine_parallel_configs=None if config is None else [config])


@pytest.mark.unit
def test_sparse_updates_do_not_replay_seed(updater):
    finishes = []
    updater._send_sparse_delta = lambda: None
    updater._send_seed = lambda: pytest.fail("steady updates must not replay seed")
    updater._finish_update = lambda resume_generation: finishes.append(updater.weight_version)
    for _ in range(3):
        updater.update_weights()
    assert finishes == [2, 3, 4]


@pytest.mark.unit
def test_sparse_ci_rejects_stale_receiver_before_resume(updater, monkeypatch):
    updater.args.ci_test = True
    updater._client = SimpleNamespace(finish_weight_update=lambda version: None)
    updater.rollout_engines = [
        SimpleNamespace(get_weight_version=SimpleNamespace(remote=lambda: "0")),
    ]
    monkeypatch.setattr(updater_module.ray, "get", lambda refs: refs)
    with pytest.raises(RuntimeError, match="expected receiver version 1"):
        updater._finish_update(resume_generation=True)


@pytest.mark.unit
@pytest.mark.parametrize(
    "step, seed, payload, valid",
    [
        (0, True, False, False),  # missing initial payload
        (1, False, True, False),  # Critic-only step changed the Actor
        (2, True, True, False),  # unexpected reseed
        (2, False, False, True),  # joint step with unchanged exported weights
        (2, False, True, True),
    ],
)
def test_sparse_ppo_ci_payload(updater, monkeypatch, step, seed, payload, valid):
    updater.args = SimpleNamespace(
        ci_test=True, use_critic=True, num_critic_only_steps=1, start_rollout_id=0, use_fault_tolerance=False
    )
    updater.weight_version = step
    updater._seeded = not seed
    updater._finish_update = lambda resume_generation: None
    updater._send_seed = updater._send_sparse_delta = lambda: setattr(updater, "_payload_started", payload)
    monkeypatch.setattr(updater_module, "prime_delta_snapshots", lambda *args, **kwargs: None)
    monkeypatch.setattr(updater_module.accelerator, "synchronize", lambda: None)
    with nullcontext() if valid else pytest.raises(AssertionError, match=f"Sparse PPO step {step}"):
        updater.update_weights()


@pytest.mark.parametrize("seeded", [False, True])
def test_nan_guard_precedes_payload_and_snapshots(updater, monkeypatch, seeded):
    updater._seeded = seeded
    updater._index = [SimpleNamespace(param=torch.tensor([float("nan")]))]
    monkeypatch.setattr(updater_module, "validate_export_weights", megatron_delta_export.validate_export_weights)
    recovered = []
    updater._recover_before_payload = lambda resume_generation: recovered.append(resume_generation)
    updater._send_seed = lambda: pytest.fail("NaN seed must not be sent")
    updater._send_sparse_delta = lambda: pytest.fail("NaN delta must not be sent")
    monkeypatch.setattr(updater_module, "prime_delta_snapshots", lambda *a, **kw: pytest.fail("snapshot changed"))
    with pytest.raises(ValueError, match="NaN weights"):
        updater.update_weights()
    assert recovered == [True] and not updater._payload_started


@pytest.mark.unit
@pytest.mark.parametrize("phase", ["prepare", "payload", "finish"])
def test_update_failure_preserves_safe_state(updater, phase):
    """Recover before transmission; partial apply or failed finish must reject reuse."""
    recovered = []

    def fail():
        raise RuntimeError(f"{phase} failed")

    def send():
        if phase == "payload":
            updater._payload_started = True
            fail()
        return None

    updater._send_sparse_delta = send
    updater._ensure_export_index = fail if phase == "prepare" else lambda: None
    updater._recover_before_payload = lambda resume_generation: recovered.append(resume_generation)
    updater._finish_update = lambda resume_generation: (
        fail() if phase == "finish" else pytest.fail("failed update must not resume generation")
    )
    with pytest.raises(RuntimeError, match=f"{phase} failed"):
        updater.update_weights()
    assert recovered == ([True] if phase == "prepare" else [])
    assert updater._failed == (phase != "prepare")
    if phase != "prepare":
        with pytest.raises(RuntimeError, match="cannot be reused"):
            updater.update_weights()


def _run_sparse_workers(worker, args, nprocs, timeout):
    context = mp.spawn(worker, args=args, nprocs=nprocs, join=False)
    deadline = time.monotonic() + timeout
    try:
        while not context.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail(f"{worker.__name__} did not finish within {timeout} seconds")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=10)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)


@pytest.mark.integration
def test_distributed_sparse_matches_full(distributed_rendezvous):
    """Run real NCCL/HCCL boundaries and full-state equality; any rank failure fails pytest."""
    # NOTE: Spawn four ranks, check real NCCL/HCCL gather boundaries, then build a
    # TP2/PP2/EP2 Qwen3-MoE model. Save its full HF baseline, modify sparse
    # positions and apply the gathered delta to that baseline. Compare every
    # reconstructed tensor byte-for-byte with the independent native full export
    # of the updated model, including untouched positions and BF16/FP32 dtypes.
    # This checks trainer-side HF reconstruction, not the live vLLM receiver.
    _run_sparse_workers(_distributed_worker, distributed_rendezvous, nprocs=TP * PP, timeout=600)


@pytest.mark.unit
@pytest.mark.parametrize("indices", [[3, 0, 2], [2, 0, 2]])
def test_unordered_sparse_payload_keeps_value_pairing_and_rejects_duplicates(indices):
    patch = updater_module.SparseWeightPatch(
        "weight", torch.tensor(indices, dtype=torch.int32), torch.tensor([9.0, 0.0, 7.0]), (4,)
    )
    if len(set(indices)) != len(indices):
        with pytest.raises(ValueError, match="duplicate"):
            updater_module.prepare_sparse_patches([patch], torch.device("cpu"))
    else:
        prepared = updater_module.prepare_sparse_patches([patch], torch.device("cpu"))[0]
        assert torch.equal(prepared.indices, patch.indices)
        assert torch.equal(prepared.values, patch.values)


class _PipeEngine:
    """Stand in for a Ray actor with two real vLLM worker processes."""

    def __init__(self, connections):
        self.connections = connections
        self._actor_id = "receiver"
        self.version = "0"
        self.received_elements = 0
        self.get_weight_version = SimpleNamespace(remote=lambda: self.version)
        self.init_weight_transfer_engine = SimpleNamespace(remote=lambda data: self.call("init", data["init_info"]))
        self.start_weight_update = SimpleNamespace(remote=lambda: self.call("start"))
        self.update_weights = SimpleNamespace(remote=lambda data: self.call("update", data))
        self.finish_weight_update = SimpleNamespace(remote=lambda weight_version: self.call("finish", weight_version))
        self.pause_generation = SimpleNamespace(remote=lambda mode: None)
        self.flush_cache = self.continue_generation = SimpleNamespace(remote=lambda: None)

    def call(self, method, payload=None):
        for connection in self.connections:
            connection.send((method, payload))
        replies = []
        for connection in self.connections:
            assert connection.poll(90), f"Receiver timed out during {method}"
            replies.append(connection.recv())
        if method == "finish":
            # Both TP ranks receive the same payload and validate their own shard.
            assert replies[0] == replies[1]
            self.received_elements = replies[0]
            self.version = payload
        else:
            assert all(reply == "ok" for reply in replies)


def _nccl_transfer_worker(rank, connections, rendezvous, reconnect):
    os.environ["VIME_ACCELERATOR"] = "cuda"
    from vllm.config.weight_transfer import WeightTransferConfig
    from vllm.distributed.weight_transfer.factory import WeightTransferEngineFactory

    accelerator.set_device(rank)
    expected = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
    # The first round seeds the full tensor. Reconnect models PPO with one Critic-only step.
    delta = {1: 0.0, 10: -7.0}
    updates = ({}, {}, delta, {1: 5.0}) if reconnect else ({}, delta, {})
    if rank:
        connection = connections[rank - 1][1]
        shard = torch.zeros((2, 4), dtype=torch.bfloat16, device=accelerator.device())
        model = _TPShardModel(rank - 1, shard)
        config = SimpleNamespace(
            parallel_config=SimpleNamespace(data_parallel_index=0, world_size=2, rank=rank - 1),
            model_config=None,
        )
        engine = WeightTransferEngineFactory.create_engine(
            WeightTransferConfig(backend=accelerator.weight_transfer_backend("sparse")),
            config,
            accelerator.device(),
            model,
        )
        rounds = 0
        elements = 0
        try:
            while True:
                assert connection.poll(90), "Sender timed out"
                method, payload = connection.recv()
                if method == "init":
                    if rounds:
                        engine.shutdown()
                    engine.init_transfer_engine(engine.parse_init_info(payload))
                elif method == "start":
                    engine.start_weight_update()
                elif method == "update":
                    update = engine.parse_update_info(payload)
                    elements += sum(update.num_updates_list)
                    engine.receive_weights(update)
                elif method == "finish":
                    engine.finish_weight_update()
                    assert payload == str(rounds + 1)
                    edits = updates[rounds]
                    assert elements == (expected.numel() if rounds == 0 else len(edits))
                    for index, value in edits.items():
                        expected.view(-1)[index] = value
                    assert torch.equal(model.weight.cpu(), expected.chunk(2)[rank - 1])
                    rounds += 1
                    connection.send(elements)
                    elements = 0
                    continue
                elif method == "stop":
                    assert rounds == len(updates)
                    connection.send("ok")
                    break
                else:
                    raise AssertionError(method)
                connection.send("ok")
        finally:
            engine.shutdown()
        return

    from vime.backends.megatron_utils.delta_sync.megatron_delta_export import McoreParamExport
    from vime.backends.megatron_utils.update_weight import create_weight_updater
    from vime.backends.megatron_utils.update_weight import update_weight_from_sparse as sparse
    from vime.utils.distributed_utils import init_gloo_group

    dist.init_process_group("gloo", init_method=rendezvous, rank=0, world_size=1, timeout=timedelta(seconds=90))
    init_gloo_group()
    engine = _PipeEngine([pair[0] for pair in connections])
    args = SimpleNamespace(
        update_weight_mode="delta",
        update_weight_transport="sparse",
        update_weight_buffer_size=24,
        update_weight_delta_batch_diff=1,
        update_weight_delta_batch_gather=1,
        flush_cache_interval=1,
        colocate=False,
        offload_train=reconnect,
        use_critic=reconnect,
        ci_test=True,
        num_critic_only_steps=1,
        start_rollout_id=0,
        use_fault_tolerance=False,
    )
    # The trainer owns one unsharded tensor. The identity mapping isolates the
    # updater and native transport from Megatron's model layout conversion.
    weight = expected.cuda()
    exporter = SimpleNamespace(
        local_weights=lambda: {"weight": weight},
        get_hf_weight_chunks=lambda: iter([[("weight", weight)]]),
    )
    probe = SimpleNamespace(megatron_to_hf=lambda tensor: {"weight": tensor})
    index = [McoreParamExport("weight", weight, probe, slots=[("weight", (4, 4))])]
    try:
        with (
            mock_patch.object(sparse, "SparseHFExporter", return_value=exporter),
            mock_patch.object(sparse, "build_local_export_index", return_value=index),
            mock_patch.object(sparse.ray, "get", lambda refs: refs),
            mock_patch.object(sparse.ray._private.services, "get_node_ip_address", lambda: "127.0.0.1"),
        ):
            updater = create_weight_updater(args, [], lambda: {}, model_name="test", quantization_config=None)
            try:
                for version, edits in enumerate(updates, start=1):
                    if reconnect and version > 1:
                        updater.suspend_rollout_engines()
                        # Restoring the Actor can replace its live parameter storage.
                        weight = weight.clone()
                    for offset, value in edits.items():
                        weight.view(-1)[offset] = value
                    if version == 1 or reconnect:
                        updater.connect_rollout_engines([engine], None, engine_gpu_counts=[2])
                    updater.update_weights()
                    assert engine.version == str(version)
                    phase = "seed" if version == 1 else ("delta" if engine.received_elements else "empty")
                    print(
                        f"[Sparse NCCL] mode={'reconnect' if reconnect else 'resident'} "
                        f"version={engine.version} phase={phase} elements={engine.received_elements} "
                        "weights_equal=True",
                        flush=True,
                    )
                engine.call("stop")
            finally:
                updater.disconnect_rollout_engines()
    finally:
        dist.destroy_process_group()


@pytest.mark.integration
@pytest.mark.parametrize("reconnect", [False, True], ids=["resident", "reconnect"])
def test_sparse_nccl_seed_delta_and_empty_update(tmp_path, reconnect):
    """Check seed, delta and empty updates on both vLLM TP shards, including after reconnect."""
    selected = accelerator.initialize_accelerator()
    if selected is None or selected.name != "cuda" or selected.device_count() < 3:
        if os.getenv("VIME_ACCELERATOR", "").lower() == "cuda":
            pytest.fail("Requires three visible GPUs")
        pytest.skip("Requires three visible GPUs")
    if not _require_accelerator():
        pytest.importorskip("vllm.distributed.weight_transfer.sparse_nccl_engine")

    context = mp.get_context("spawn")
    connections = [context.Pipe() for _ in range(2)]
    try:
        _run_sparse_workers(
            _nccl_transfer_worker,
            (connections, f"file://{tmp_path / 'trainer'}", reconnect),
            nprocs=3,
            timeout=240,
        )
    finally:
        for pair in connections:
            for connection in pair:
                connection.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
