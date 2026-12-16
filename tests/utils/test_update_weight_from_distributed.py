"""CPU unit tests for the vLLM trainer-side weight-transfer adapter."""

from __future__ import annotations

import importlib
import inspect
import sys
import types
from dataclasses import dataclass, field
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


@dataclass
class RemoteCall:
    args: tuple
    kwargs: dict


class RecordingRemoteMethod:
    def __init__(self):
        self.calls: list[RemoteCall] = []

    def remote(self, *args, **kwargs):
        self.calls.append(RemoteCall(args, kwargs))
        return "ref"


@dataclass
class RecordingEngine:
    init_weight_transfer_engine: RecordingRemoteMethod = field(default_factory=RecordingRemoteMethod)
    destroy_weights_update_group: RecordingRemoteMethod = field(default_factory=RecordingRemoteMethod)
    start_weight_update: RecordingRemoteMethod = field(default_factory=RecordingRemoteMethod)
    start_draft_weight_update: RecordingRemoteMethod = field(default_factory=RecordingRemoteMethod)
    update_weights: RecordingRemoteMethod = field(default_factory=RecordingRemoteMethod)
    finish_weight_update: RecordingRemoteMethod = field(default_factory=RecordingRemoteMethod)
    pause_generation: RecordingRemoteMethod = field(default_factory=RecordingRemoteMethod)
    flush_cache: RecordingRemoteMethod = field(default_factory=RecordingRemoteMethod)
    continue_generation: RecordingRemoteMethod = field(default_factory=RecordingRemoteMethod)
    post_process_weights: RecordingRemoteMethod = field(default_factory=RecordingRemoteMethod)


class RecordingTrainer:
    def __init__(self, client, *, source=None, fail=False, is_sender=True):
        self.client = client
        self.is_sender = is_sender
        self.source = source
        self.fail = fail
        self.draft_states = []
        self.source_draft_states = []
        self.shutdown_calls = 0

    def send_weights(self):
        self.draft_states.append(self.client.draft)
        self.source_draft_states.append(getattr(self.source, "draft", False))
        self.client.start_weight_update()
        if self.fail:
            raise RuntimeError("transfer failed")
        self.client.update_weights({"names": []})
        self.client.finish_weight_update()

    def shutdown(self):
        self.shutdown_calls += 1


@pytest.mark.unit
def test_ray_client_fans_out_and_offsets_nccl_ranks(update_module):
    engines = [RecordingEngine(), RecordingEngine()]
    client = update_module.VimeRayWeightSyncClient(engines, lambda: 7, [2, 4])

    init_info = {
        "rank_offset": 1,
        "world_size": 7,
        "packed": True,
        "packed_buffer_size_bytes": 65536,
        "packed_num_buffers": 1,
    }
    client.init_weight_transfer_engine(init_info)
    client.start_weight_update()
    client.update_weights({"names": ["weight"]})
    client.finish_weight_update()

    for engine, rank_offset in zip(engines, [1, 3], strict=True):
        assert engine.init_weight_transfer_engine.calls[0].args[0]["init_info"] == {
            **init_info,
            "rank_offset": rank_offset,
        }
    assert init_info["rank_offset"] == 1
    assert len(engines[0].start_weight_update.calls) == 1
    assert len(engines[1].update_weights.calls) == 1
    assert engines[0].finish_weight_update.calls[0].kwargs == {"weight_version": "7"}


@pytest.mark.unit
def test_ray_client_selects_draft_lifecycle(update_module):
    engine = RecordingEngine()
    client = update_module.VimeRayWeightSyncClient([engine], lambda: 1)
    client.draft = True

    client.start_weight_update()

    assert engine.start_weight_update.calls == []
    assert len(engine.start_draft_weight_update.calls) == 1


@pytest.mark.unit
@pytest.mark.parametrize("draft", [False, True])
@pytest.mark.parametrize("payload", [{"names": ["weight"]}, [{"names": ["weight"]}, {"names": []}]])
def test_ray_client_preserves_bucket_session(update_module, draft, payload):
    engines = [RecordingEngine() for _ in range(3)]
    client = update_module.VimeRayWeightSyncClient(engines, lambda: 7)
    client.draft = draft

    client.start_weight_update()
    for _ in range(2):
        client.update_weights(payload)
    for engine in engines:
        assert engine.finish_weight_update.calls == []
    client.finish_weight_update()

    for engine in engines:
        selected = engine.start_draft_weight_update if draft else engine.start_weight_update
        unselected = engine.start_weight_update if draft else engine.start_draft_weight_update
        assert selected.calls == [RemoteCall((), {})]
        assert unselected.calls == []
        assert engine.update_weights.calls == [RemoteCall((payload,), {})] * 2
        assert engine.finish_weight_update.calls == [RemoteCall((), {"weight_version": "7"})]
        assert engine.post_process_weights.calls == []


@pytest.mark.unit
@pytest.mark.parametrize("empty", [False, True])
def test_weight_source_caches_metadata_and_reiterates(update_module, monkeypatch, empty):
    class ParamMeta:
        def __init__(self, name, dtype, shape):
            self.name = name
            self.dtype = dtype
            self.shape = shape

    base_module = types.ModuleType("vllm.distributed.weight_transfer.base")
    base_module.ParamMeta = ParamMeta
    monkeypatch.setitem(sys.modules, "vllm.distributed.weight_transfer.base", base_module)

    calls = []
    tensors = [] if empty else [("a", torch.zeros(2, dtype=torch.float16)), ("b", torch.ones(3, dtype=torch.float32))]

    class Iterator:
        def get_hf_weight_chunks(self, weights):
            calls.append(weights)
            yield tensors

    source = update_module.HfWeightSource(Iterator(), lambda: {"version": len(calls)})

    metadata = source.metadata()
    assert [(item.name, item.dtype, item.shape) for item in metadata] == [
        (name, tensor.dtype, tuple(tensor.shape)) for name, tensor in tensors
    ]
    assert source.metadata() is metadata
    replayed = list(source)
    assert [name for name, _ in replayed] == [name for name, _ in tensors]
    assert all(actual is expected for (_, actual), (_, expected) in zip(replayed, tensors, strict=True))
    assert len(calls) == 2


@pytest.mark.unit
def test_weight_source_switches_to_draft_weights(update_module, monkeypatch):
    class ParamMeta:
        def __init__(self, name, dtype, shape):
            self.name = name
            self.dtype = dtype
            self.shape = shape

    base_module = types.ModuleType("vllm.distributed.weight_transfer.base")
    base_module.ParamMeta = ParamMeta
    monkeypatch.setitem(sys.modules, "vllm.distributed.weight_transfer.base", base_module)

    class Iterator:
        def get_hf_weight_chunks(self, weights):
            yield [("policy", weights["policy"])]

    source = update_module.HfWeightSource(
        Iterator(),
        lambda: {"policy": torch.zeros(1)},
        lambda: [("draft", torch.ones(2))],
    )

    assert [name for name, _ in source] == ["policy"]
    source.draft = True
    assert [item.name for item in source.metadata()] == ["draft"]
    assert [name for name, _ in source] == ["draft"]


@pytest.mark.unit
def test_nccl_trainer_uses_single_packed_buffer(update_module, monkeypatch):
    adapter = sys.modules[update_module.connect_rollout_engines_from_distributed.__module__]
    created = []

    class NCCLTrainerInitInfo:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class Factory:
        @staticmethod
        def trainer_init(init_info, *, client, source):
            created.append((init_info, client, source))
            return "trainer"

    factory_module = types.ModuleType("vllm.distributed.weight_transfer.factory")
    factory_module.WeightTransferTrainerFactory = Factory
    nccl_module = types.ModuleType("vllm.distributed.weight_transfer.nccl_engine")
    nccl_module.NCCLTrainerInitInfo = NCCLTrainerInitInfo
    monkeypatch.setitem(sys.modules, factory_module.__name__, factory_module)
    monkeypatch.setitem(sys.modules, nccl_module.__name__, nccl_module)
    monkeypatch.setattr(adapter.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(adapter.dist, "broadcast_object_list", lambda *args, **kwargs: None)
    monkeypatch.setattr(adapter, "get_gloo_group", lambda: None)
    monkeypatch.setattr(
        sys.modules["ray"],
        "_private",
        types.SimpleNamespace(services=types.SimpleNamespace(get_node_ip_address=lambda: "127.0.0.1")),
        raising=False,
    )

    assert adapter.connect_rollout_engines_from_distributed("client", "source", [2, 2]) == "trainer"
    init_info, client, source = created[0]
    assert init_info.packed_num_buffers == 1
    assert init_info.world_size == 5
    assert client == "client"
    assert source == "source"


@pytest.mark.unit
def test_connect_replaces_existing_trainer(update_module, monkeypatch):
    updater = object.__new__(update_module.UpdateWeightFromDistributed)
    updater.args = types.SimpleNamespace(rollout_num_gpus_per_engine=2)
    updater.weight_version = 0
    updater._source = object()
    old_trainer = RecordingTrainer(object())
    updater._trainer = old_trainer
    engine = RecordingEngine()
    created = []

    def create_trainer(client, source, gpu_counts):
        created.append((client, source, gpu_counts))
        return RecordingTrainer(client)

    monkeypatch.setattr(update_module, "connect_rollout_engines_from_distributed", create_trainer)
    updater.connect_rollout_engines([engine], object(), engine_gpu_counts=[4])

    assert old_trainer.shutdown_calls == 1
    assert len(engine.destroy_weights_update_group.calls) == 1
    assert created[0][1:] == (updater._source, [4])
    assert updater._trainer is not old_trainer


@pytest.mark.unit
@pytest.mark.parametrize("is_sender", [True, False])
def test_disconnect_releases_both_ends_once(update_module, is_sender):
    updater = object.__new__(update_module.UpdateWeightFromDistributed)
    engine = RecordingEngine()
    trainer = RecordingTrainer(object(), is_sender=is_sender)
    updater.rollout_engines = [engine]
    updater._trainer = trainer

    updater.disconnect_rollout_engines()
    updater.disconnect_rollout_engines()

    assert trainer.shutdown_calls == 1
    assert len(engine.destroy_weights_update_group.calls) == int(is_sender)
    assert updater._trainer is None


def _updater_for_transfer(update_module, *, mtp=False, dspark=False, fail=False):
    updater = object.__new__(update_module.UpdateWeightFromDistributed)
    updater.args = types.SimpleNamespace(
        enable_mtp_training=mtp,
        dspark_enabled=dspark,
        flush_cache_interval=1,
        vllm_speculative_config={"method": "mtp"} if mtp else {"method": "dspark"} if dspark else None,
    )
    updater.quantization_config = None
    updater.weight_version = 0
    updater._publishing_version = None
    updater.update_weight_metrics = {}
    updater.rollout_engines = [RecordingEngine()]
    client = update_module.VimeRayWeightSyncClient(updater.rollout_engines, updater._weight_version_for_client)
    # State the real object always carries: nothing is staged for publication.
    updater._external_draft_named_tensors = None
    updater._external_draft_version = None
    updater._source = types.SimpleNamespace(draft=False)
    updater._trainer = RecordingTrainer(client, source=updater._source, fail=fail)
    return updater


@pytest.mark.unit
def test_update_uses_native_main_and_draft_lifecycles(update_module, monkeypatch):
    updater = _updater_for_transfer(update_module, mtp=True)
    monkeypatch.setattr(update_module.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(update_module.dist, "barrier", lambda *args, **kwargs: None)

    updater.update_weights()

    engine = updater.rollout_engines[0]
    assert updater._trainer.draft_states == [False, True]
    assert len(engine.pause_generation.calls) == 1
    assert len(engine.flush_cache.calls) == 1
    assert len(engine.start_weight_update.calls) == 1
    assert len(engine.start_draft_weight_update.calls) == 1
    assert len(engine.finish_weight_update.calls) == 2
    assert len(engine.continue_generation.calls) == 1


@pytest.mark.unit
def test_initial_weight_check_retains_pause_after_transfer(update_module, monkeypatch):
    updater = _updater_for_transfer(update_module, mtp=True)
    monkeypatch.setattr(update_module.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(update_module.dist, "barrier", lambda *args, **kwargs: None)
    updater.update_weights(resume_generation=False)
    engine = updater.rollout_engines[0]
    assert updater._trainer.draft_states == [False, True]
    assert len(engine.start_draft_weight_update.calls) == 1
    assert len(engine.finish_weight_update.calls) == 2
    assert engine.continue_generation.calls == []


@pytest.mark.unit
def test_dspark_update_uses_nccl_draft_lifecycle(update_module, monkeypatch):
    updater = _updater_for_transfer(update_module, dspark=True)
    monkeypatch.setattr(update_module.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(update_module.dist, "barrier", lambda *args, **kwargs: None)

    updater.update_weights()

    engine = updater.rollout_engines[0]
    assert updater._trainer.draft_states == [False, True]
    assert updater._trainer.source_draft_states == [False, True]
    assert updater._source.draft is False
    assert len(engine.start_draft_weight_update.calls) == 1


@pytest.mark.unit
def test_failed_transfer_does_not_resume_generation(update_module, monkeypatch):
    updater = _updater_for_transfer(update_module, fail=True)
    monkeypatch.setattr(update_module.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(update_module.dist, "barrier", lambda *args, **kwargs: None)

    with pytest.raises(RuntimeError, match="transfer failed"):
        updater.update_weights()

    assert updater.rollout_engines[0].continue_generation.calls == []


@pytest.mark.unit
def test_engines_record_the_version_being_published(update_module, monkeypatch):
    updater = _updater_for_transfer(update_module, mtp=True)
    monkeypatch.setattr(update_module.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(update_module.dist, "barrier", lambda *args, **kwargs: None)

    updater.update_weights()

    engine = updater.rollout_engines[0]
    versions = [call.kwargs["weight_version"] for call in engine.finish_weight_update.calls]
    assert versions == ["1", "1"]
    assert updater.weight_version == 1
    assert updater._publishing_version is None


@pytest.mark.unit
def test_failed_publication_keeps_the_committed_version(update_module, monkeypatch):
    updater = _updater_for_transfer(update_module, mtp=True, fail=True)
    monkeypatch.setattr(update_module.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(update_module.dist, "barrier", lambda *args, **kwargs: None)
    updater.weight_version = 4

    with pytest.raises(RuntimeError, match="transfer failed"):
        updater.update_weights()

    assert updater.weight_version == 4
    assert updater._publishing_version is None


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


class Handle:
    def wait(self):
        pass


@pytest.mark.unit
def test_vllm_weight_iterator_keeps_checkpoint_scale_layout(weight_modules):
    _, direct_module = weight_modules

    assert inspect.signature(direct_module.HfWeightIteratorDirect).parameters["transform_ue8m0"].default is False


def _param_info(name: str, param: torch.Tensor, src_rank: int = 0) -> ParamInfo:
    return ParamInfo(name, param.dtype, param.shape, {}, param.nbytes, src_rank)


def _tp_param(values, partition_dim: int) -> torch.nn.Parameter:
    parameter = torch.nn.Parameter(torch.tensor(values, dtype=torch.float32))
    parameter.tensor_model_parallel = True
    parameter.partition_dim = partition_dim
    parameter.partition_stride = 1
    return parameter


@pytest.mark.unit
def test_single_tp_returns_parameter_without_collective(monkeypatch, weight_modules):
    common, _ = weight_modules
    parameter = _tp_param([[1.0, 1.0]], partition_dim=0)
    calls = []
    monkeypatch.setattr(common.mpu, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(common.dist, "all_gather", lambda *args, **kwargs: calls.append(args))

    gathered = common.all_gather_param("decoder.weight", parameter)

    assert gathered.data_ptr() == parameter.data_ptr()
    assert calls == []


@pytest.mark.unit
def test_all_gather_params_async_restores_layouts(monkeypatch, weight_modules):
    common, _ = weight_modules
    direct = torch.nn.Parameter(torch.tensor([99.0]))
    direct.tensor_model_parallel = False
    column = _tp_param([[1.0, 2.0], [3.0, 4.0]], partition_dim=0)
    glu = _tp_param([[1.0], [2.0], [10.0], [20.0]], partition_dim=0)
    glu.partition_stride = 2
    row = _tp_param([[1.0, 2.0], [3.0, 4.0]], partition_dim=0)
    entries = [
        (_param_info("dense", direct), direct),
        (_param_info("linear.weight", column), column),
        (_param_info("linear_fc1.weight", glu), glu),
        (_param_info("linear_fc2.weight", row), row),
    ]
    remote_parts = iter(
        [
            torch.tensor([[5.0, 6.0], [7.0, 8.0]]),
            torch.tensor([[3.0], [4.0], [30.0], [40.0]]),
            torch.tensor([[5.0, 6.0], [7.0, 8.0]]),
        ]
    )
    calls = []

    def all_gather(partitions, local, group, async_op):
        calls.append((group, async_op))
        partitions[0].copy_(local)
        partitions[1].copy_(next(remote_parts))
        return Handle()

    monkeypatch.setattr(common.mpu, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(common.mpu, "get_tensor_model_parallel_group", lambda: "tp")
    monkeypatch.setattr(common.dist, "all_gather", all_gather)

    gathered = common.all_gather_params_async(entries)

    assert calls == [("tp", True)] * 3
    assert gathered[0].data_ptr() == direct.data_ptr()
    assert torch.equal(gathered[1], torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]))
    assert torch.equal(gathered[2], torch.tensor([[1.0], [2.0], [3.0], [4.0], [10.0], [20.0], [30.0], [40.0]]))
    assert torch.equal(gathered[3], torch.tensor([[1.0, 2.0, 5.0, 6.0], [3.0, 4.0, 7.0, 8.0]]))


@pytest.mark.unit
def test_broadcast_expert_params_coalesces_by_source(monkeypatch, weight_modules):
    _, direct = weight_modules
    params = [torch.tensor([float(index)]) for index in range(4)]
    infos = [
        _param_info("layers.0.experts.0.weight", params[0], src_rank=4),
        _param_info("layers.0.experts.1.weight", params[1], src_rank=5),
        _param_info("layers.0.dense.weight", params[2], src_rank=4),
        _param_info("layers.0.experts.2.weight", params[3], src_rank=9),
    ]
    calls = []
    monkeypatch.setattr(direct.mpu, "get_expert_model_parallel_group", lambda: "ep")
    monkeypatch.setattr(
        direct.dist,
        "_broadcast_coalesced",
        lambda group, tensors, buffer_size, src: calls.append((group, tensors, buffer_size, src)),
    )

    direct._broadcast_expert_params(infos, params, 1024, {4: 0, 5: 1, 9: 0})

    assert calls == [
        ("ep", [params[0], params[3]], 1024, 0),
        ("ep", [params[1]], 1024, 1),
    ]


@pytest.mark.unit
def test_ep_broadcast_source_map_tracks_pp_groups(monkeypatch, weight_modules):
    _, direct = weight_modules
    monkeypatch.setattr(direct.mpu, "get_expert_model_parallel_group", lambda: "ep")
    monkeypatch.setattr(direct.mpu, "get_expert_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(direct.mpu, "get_pipeline_model_parallel_group", lambda: "pp")
    monkeypatch.setattr(direct.dist, "get_process_group_ranks", lambda group: [0, 2] if group == "pp" else [0, 1])

    def all_gather_object(output, local_pp_group, group):
        assert local_pp_group == [0, 2]
        assert group == "ep"
        output[:] = [[0, 2], [1, 3]]

    monkeypatch.setattr(direct.dist, "all_gather_object", all_gather_object)

    assert direct._get_ep_broadcast_src_rank_map() == {0: 0, 2: 0, 1: 1, 3: 1}


@pytest.mark.unit
def test_meta_manifest_restores_tp_sharded_shape(monkeypatch, weight_modules):
    _, direct = weight_modules
    monkeypatch.setattr(direct.mpu, "get_tensor_model_parallel_world_size", lambda: 4)
    info = ParamInfo(
        "module.module.decoder.layers.0.self_attention.linear_qkv.weight",
        torch.float32,
        torch.Size([1536, 2560]),
        {"tensor_model_parallel": True, "partition_dim": 0, "parallel_mode": None},
        1536 * 2560 * 4,
        0,
    )

    assert direct._full_param_shape(info) == [6144, 2560]


@pytest.mark.unit
def test_meta_manifest_leaves_unsharded_params_alone(monkeypatch, weight_modules):
    _, direct = weight_modules
    monkeypatch.setattr(direct.mpu, "get_tensor_model_parallel_world_size", lambda: 4)
    shape = torch.Size([16, 32])
    plain = ParamInfo(
        "module.module.embedding.weight",
        torch.float32,
        shape,
        {"tensor_model_parallel": False, "partition_dim": -1, "parallel_mode": None},
        16 * 32 * 4,
        0,
    )
    duplicated = ParamInfo(
        "module.module.decoder.layers.0.linear.weight",
        torch.float32,
        shape,
        {"tensor_model_parallel": True, "partition_dim": 0, "parallel_mode": "duplicated"},
        16 * 32 * 4,
        0,
    )

    assert direct._full_param_shape(plain) == list(shape)
    assert direct._full_param_shape(duplicated) == list(shape)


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
