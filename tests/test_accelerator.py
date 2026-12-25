import sys
from importlib import import_module
from types import ModuleType, SimpleNamespace

import pytest

from vime.utils import accelerator
from vime.utils.accelerator import gcu as gcu_backend
from vime.utils.accelerator import npu as npu_backend

NUM_GPUS = 0


class FakeAccelerator(accelerator.Accelerator):
    name = "fake"
    device_type = "fake"
    communication_backend_name = "fake"

    def is_available(self):
        return True

    def device(self, index=None):
        return accelerator.torch.device("cpu")

    def device_name(self, index=None):
        return "cpu"

    def set_device(self, index):
        return None

    def current_device(self):
        return "cpu"

    def device_count(self):
        return 0

    def synchronize(self, device=None):
        return None

    def current_stream(self, device=None):
        return None

    def empty_cache(self):
        return None

    def mem_get_info(self, device=None):
        return 0, 0

    def memory_allocated(self, device=None):
        return 0

    def memory_reserved(self, device=None):
        return 0


@pytest.fixture(autouse=True)
def reset_accelerator_selection(monkeypatch):
    registry = accelerator._REGISTRY.copy()
    selected = accelerator._ACCELERATOR
    patch_imported = accelerator._MUSA_TITAN_IMPORTED
    bootstrap_checked = accelerator._MUSA_BOOTSTRAP_CHECKED
    supa_imported = accelerator._SUPA_RUNTIME_IMPORTED
    supa_bootstrap_checked = accelerator._SUPA_BOOTSTRAP_CHECKED
    for name in (
        "VIME_ACCELERATOR",
        "MUSA_VISIBLE_DEVICES",
        "MUSA_TITAN_PATH",
        "CUDA_VISIBLE_DEVICES",
        "ASCEND_RT_VISIBLE_DEVICES",
        "ASCEND_HOME_PATH",
        "SUPA_VISIBLE_DEVICES",
        "BIREN_HOME",
        "TOPS_VISIBLE_DEVICES",
    ):
        monkeypatch.delenv(name, raising=False)
    accelerator._REGISTRY.clear()
    accelerator.reset_accelerator()
    accelerator._MUSA_TITAN_IMPORTED = False
    accelerator._MUSA_BOOTSTRAP_CHECKED = False
    monkeypatch.setattr(accelerator, "_NPU_RUNTIME_IMPORTED", False)
    monkeypatch.setattr(accelerator, "_NPU_BOOTSTRAP_CHECKED", False)
    accelerator._SUPA_RUNTIME_IMPORTED = False
    accelerator._SUPA_BOOTSTRAP_CHECKED = False
    monkeypatch.setattr(gcu_backend, "_RUNTIME_IMPORTED", False)
    monkeypatch.setattr(gcu_backend, "_RUNTIME_CHECKED", False)
    yield
    accelerator._REGISTRY.clear()
    accelerator._REGISTRY.update(registry)
    accelerator._ACCELERATOR = selected
    accelerator._MUSA_TITAN_IMPORTED = patch_imported
    accelerator._MUSA_BOOTSTRAP_CHECKED = bootstrap_checked
    accelerator._SUPA_RUNTIME_IMPORTED = supa_imported
    accelerator._SUPA_BOOTSTRAP_CHECKED = supa_bootstrap_checked


@pytest.mark.unit
def test_cuda_selection_does_not_bootstrap_musa(monkeypatch):
    monkeypatch.setenv("VIME_ACCELERATOR", "cuda")
    monkeypatch.setenv("MUSA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(accelerator, "_cuda_available", lambda: True)
    monkeypatch.setattr(accelerator.CUDAAccelerator, "is_available", lambda self: True)
    monkeypatch.setattr(
        accelerator,
        "_import_musa_titan",
        lambda: pytest.fail("CUDA selection must not import musa_titan"),
    )

    assert accelerator.get_accelerator().name == "cuda"
    assert accelerator.process_group_backend() == "nccl"
    assert accelerator.visible_devices_env_key() == "CUDA_VISIBLE_DEVICES"


@pytest.mark.unit
def test_selected_musa_bootstraps_patch_once(monkeypatch):
    imports = []
    fake_musa = SimpleNamespace(is_available=lambda: True)

    def import_musa_titan():
        imports.append("musa_titan")
        monkeypatch.setattr(accelerator.torch, "musa", fake_musa, raising=False)
        return True

    monkeypatch.setenv("MUSA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(accelerator, "_import_musa_titan", import_musa_titan)

    assert imports == []
    assert accelerator.initialize_accelerator().name == "musa"
    assert accelerator.initialize_accelerator().name == "musa"
    assert imports == ["musa_titan"]


@pytest.mark.unit
def test_musa_titan_path_is_appended_once(monkeypatch, tmp_path):
    titan_path = str(tmp_path / "musa-titan")
    monkeypatch.setenv("MUSA_TITAN_PATH", titan_path)
    monkeypatch.setattr(accelerator.sys, "path", [])

    accelerator._append_musa_titan_path()
    accelerator._append_musa_titan_path()

    assert accelerator.sys.path == [titan_path]


@pytest.mark.unit
def test_import_musa_titan_prefers_apply_rl_patch(monkeypatch):
    imported = []
    callbacks = []
    module = SimpleNamespace(
        apply_rl_patch=lambda: callbacks.append("apply_rl_patch"),
        patch_after_import_torch=lambda: callbacks.append("patch_after_import_torch"),
    )

    def import_module(name):
        imported.append(name)
        return module

    monkeypatch.setattr(accelerator.importlib, "import_module", import_module)

    assert accelerator._import_musa_titan() is True
    assert imported == ["musa_titan"]
    assert callbacks == ["apply_rl_patch"]


@pytest.mark.unit
def test_import_musa_titan_falls_back_to_post_import_callback(monkeypatch):
    callbacks = []
    module = SimpleNamespace(patch_after_import_torch=lambda: callbacks.append("patch_after_import_torch"))
    monkeypatch.setattr(accelerator.importlib, "import_module", lambda name: module)

    assert accelerator._import_musa_titan() is True
    assert callbacks == ["patch_after_import_torch"]


@pytest.mark.unit
@pytest.mark.parametrize(("dependency", "expected"), [("musa_titan", False), ("torchada", True)])
def test_import_musa_titan_handles_missing_dependencies(monkeypatch, dependency, expected):
    def import_module(name):
        raise ModuleNotFoundError(f"No module named {dependency!r}", name=dependency)

    monkeypatch.setattr(accelerator.importlib, "import_module", import_module)

    if expected:
        with pytest.raises(RuntimeError, match="dependency 'torchada' is missing"):
            accelerator._import_musa_titan()
    else:
        assert accelerator._import_musa_titan() is False


@pytest.mark.unit
@pytest.mark.parametrize("has_apply_rl_patch", [True, False])
def test_musa_accelerator_post_import_torch_uses_compatible_callback(monkeypatch, has_apply_rl_patch):
    from vime.utils.accelerator import musa as musa_backend

    callbacks = []
    module = SimpleNamespace(
        apply_rl_patch=lambda: callbacks.append("apply_rl_patch"),
        patch_after_import_torch=lambda: callbacks.append("patch_after_import_torch"),
    )
    if not has_apply_rl_patch:
        del module.apply_rl_patch
    monkeypatch.setattr(musa_backend.importlib, "import_module", lambda name: module)

    accelerator.MUSAAccelerator().post_import_torch()

    assert callbacks == ["apply_rl_patch" if has_apply_rl_patch else "patch_after_import_torch"]


@pytest.mark.unit
def test_cpu_only_initialization_does_not_require_an_accelerator(monkeypatch):
    monkeypatch.setattr(accelerator, "is_musa_available", lambda: False)
    monkeypatch.setattr(accelerator, "is_npu_available", lambda: False)
    monkeypatch.setattr(accelerator, "is_supa_available", lambda: False)
    monkeypatch.setattr(accelerator, "is_gcu_available", lambda: False)
    monkeypatch.setattr(accelerator, "_cuda_available", lambda: False)

    assert accelerator.initialize_accelerator() is None


@pytest.mark.unit
def test_musa_backend_maps_devices_and_process_groups(monkeypatch):
    monkeypatch.setattr(accelerator.MUSAAccelerator, "is_available", lambda self: True)
    monkeypatch.setenv("MUSA_VISIBLE_DEVICES", "2,5")
    accelerator.set_accelerator(accelerator.MUSAAccelerator())

    assert accelerator.visible_devices_env_key() == "MUSA_VISIBLE_DEVICES"
    assert accelerator.resolve_visible_device_id("5") == 1
    assert accelerator.process_group_backend() == "mccl"
    assert accelerator.weight_update_backend() == "cpu:gloo,musa:mccl"
    assert accelerator.process_group_backend("gloo") == "gloo"


@pytest.mark.unit
def test_cuda_visible_device_mapping(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,6")
    accelerator.set_accelerator(FakeAccelerator())

    assert accelerator.resolve_visible_device_id(4) == 0
    assert accelerator.resolve_visible_device_id(1) == 1
    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES=4,6"):
        accelerator.resolve_visible_device_id(7)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaaa,GPU-bbbb")
    assert accelerator.resolve_visible_device_id("GPU-bbbb") == 1


@pytest.mark.unit
def test_registered_backend_can_be_selected(monkeypatch):
    class RegisteredAccelerator(FakeAccelerator):
        name = "registered"

    monkeypatch.setattr(accelerator, "is_musa_available", lambda: False)
    monkeypatch.setattr(accelerator, "is_supa_available", lambda: False)
    monkeypatch.setattr(accelerator, "_cuda_available", lambda: False)
    accelerator.register_accelerator("registered", RegisteredAccelerator, lambda: True, priority=300)

    assert accelerator.get_accelerator().name == "registered"


@pytest.mark.unit
def test_cuda_backend_uses_torch_cuda_namespace(monkeypatch):
    monkeypatch.setattr(accelerator.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(accelerator.torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(accelerator.torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(accelerator.torch.cuda, "memory_allocated", lambda device=None: 123)
    backend = accelerator.CUDAAccelerator()

    assert backend.is_available()
    assert backend.device_name() == "cuda:1"
    assert backend.memory_allocated() == 123


@pytest.mark.unit
def test_routing_replay_uses_selected_backend_current_device(monkeypatch):
    from vime.utils import routing_replay

    transfers = []

    class FakeTopIndices:
        def is_pinned(self):
            return False

        def to(self, device, *, dtype, non_blocking):
            transfers.append((device, dtype, non_blocking))
            return self

    accelerator.set_accelerator(FakeAccelerator())
    monkeypatch.setattr(routing_replay.RoutingReplay, "all_routing_replays", [])
    replay = routing_replay.RoutingReplay()
    replay.top_indices_list.append(FakeTopIndices())

    replay.pop_forward()
    replay.pop_backward()
    assert transfers == [
        ("cpu", accelerator.torch.int32, False),
        ("cpu", accelerator.torch.int32, False),
    ]


@pytest.mark.unit
def test_musa_availability_handles_missing_torch_namespace(monkeypatch):
    monkeypatch.delattr(accelerator.torch, "musa", raising=False)

    assert accelerator.is_musa_available() is False


@pytest.mark.unit
def test_selected_npu_bootstraps_runtime_once(monkeypatch):
    imports = []
    fake_npu = SimpleNamespace(is_available=lambda: True)

    def import_torch_npu():
        imports.append("torch_npu")
        monkeypatch.setattr(accelerator.torch, "npu", fake_npu, raising=False)
        return True

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0")
    # Both auto-selection and runtime availability inspect device nodes.
    # Mock the hardware boundary so both checks see the same fake device.
    monkeypatch.setattr(npu_backend, "glob", lambda pattern: ["/dev/davinci0"])
    monkeypatch.setattr(accelerator, "_import_torch_npu", import_torch_npu)

    assert imports == []
    assert accelerator.initialize_accelerator().name == "npu"
    assert accelerator.initialize_accelerator().name == "npu"
    assert imports == ["torch_npu"]


@pytest.mark.unit
def test_an_ascend_toolkit_without_devices_does_not_select_npu(monkeypatch):
    """CANN exports ASCEND_HOME_PATH on hosts that have no cards at all."""
    monkeypatch.setenv("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")
    monkeypatch.setattr(accelerator, "_has_npu_device", lambda: False)
    monkeypatch.setattr(accelerator, "is_musa_available", lambda: False)
    monkeypatch.setattr(accelerator, "is_supa_available", lambda: False)
    monkeypatch.setattr(accelerator, "is_gcu_available", lambda: False)
    monkeypatch.setattr(accelerator, "_cuda_available", lambda: False)
    monkeypatch.setattr(accelerator, "_import_torch_npu", lambda: pytest.fail("the runtime must not be imported"))

    assert accelerator.initialize_accelerator() is None


@pytest.mark.unit
def test_an_explicit_request_selects_npu_without_a_device_probe(monkeypatch):
    """Explicit selection skips the auto-selection gate, then validates runtime."""
    fake_npu = SimpleNamespace(is_available=lambda: True)
    monkeypatch.setenv("VIME_ACCELERATOR", "npu")
    monkeypatch.setattr(npu_backend, "glob", lambda pattern: ["/dev/davinci0"])
    monkeypatch.setattr(
        accelerator,
        "_has_npu_device",
        lambda: pytest.fail("explicit selection must skip the auto-selection probe"),
    )
    monkeypatch.setattr(
        accelerator,
        "_import_torch_npu",
        lambda: monkeypatch.setattr(accelerator.torch, "npu", fake_npu, raising=False) or True,
    )

    assert accelerator.initialize_accelerator().name == "npu"


@pytest.mark.unit
def test_npu_backend_maps_devices_and_process_groups(monkeypatch):
    monkeypatch.setattr(accelerator.NPUAccelerator, "is_available", lambda self: True)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "2,5")
    accelerator.set_accelerator(accelerator.NPUAccelerator())

    assert accelerator.device_type() == "npu"
    assert accelerator.visible_devices_env_key() == "ASCEND_RT_VISIBLE_DEVICES"
    assert accelerator.resolve_visible_device_id("5") == 1
    assert accelerator.process_group_backend() == "hccl"
    assert accelerator.weight_update_backend() == "cpu:gloo,npu:hccl"
    assert accelerator.process_group_backend("gloo") == "gloo"
    assert accelerator.distributed_device_id() is None


@pytest.mark.unit
def test_npu_backend_is_recognized_as_accelerator_backend():
    assert accelerator.is_accelerator_backend("hccl") is True
    assert accelerator.is_accelerator_backend("cpu:gloo,npu:hccl") is True
    assert accelerator.is_accelerator_backend("gloo") is False


@pytest.mark.unit
def test_cuda_selection_does_not_bootstrap_supa(monkeypatch):
    monkeypatch.setenv("VIME_ACCELERATOR", "cuda")
    monkeypatch.setenv("SUPA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(accelerator, "_cuda_available", lambda: True)
    monkeypatch.setattr(accelerator.CUDAAccelerator, "is_available", lambda self: True)
    monkeypatch.setattr(
        accelerator,
        "_import_torch_supa",
        lambda: pytest.fail("CUDA selection must not import torch_supa"),
    )

    assert accelerator.get_accelerator().name == "cuda"
    assert accelerator.process_group_backend() == "nccl"
    assert accelerator.visible_devices_env_key() == "CUDA_VISIBLE_DEVICES"


@pytest.mark.unit
def test_selected_supa_bootstraps_runtime_once(monkeypatch):
    imports = []
    fake_supa = SimpleNamespace(is_available=lambda: True)

    def import_torch_supa():
        imports.append("torch_supa")
        monkeypatch.setattr(accelerator.torch, "supa", fake_supa, raising=False)
        return True

    monkeypatch.setenv("SUPA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(accelerator, "_import_torch_supa", import_torch_supa)

    assert imports == []
    assert accelerator.initialize_accelerator().name == "supa"
    assert accelerator.initialize_accelerator().name == "supa"
    assert imports == ["torch_supa"]


@pytest.mark.unit
def test_supa_backend_maps_devices_and_process_groups(monkeypatch):
    monkeypatch.setattr(accelerator.SUPAAccelerator, "is_available", lambda self: True)
    monkeypatch.setenv("SUPA_VISIBLE_DEVICES", "2,5")
    accelerator.set_accelerator(accelerator.SUPAAccelerator())

    assert accelerator.device_type() == "supa"
    assert accelerator.visible_devices_env_key() == "SUPA_VISIBLE_DEVICES"
    assert accelerator.resolve_visible_device_id("5") == 1
    assert accelerator.process_group_backend() == "bccl"
    assert accelerator.weight_update_backend() == "cpu:gloo,supa:bccl"
    assert accelerator.process_group_backend("gloo") == "gloo"
    assert accelerator.distributed_device_id() is None


@pytest.mark.unit
def test_supa_backend_is_recognized_as_accelerator_backend():
    assert accelerator.is_accelerator_backend("bccl") is True
    assert accelerator.is_accelerator_backend("cpu:gloo,supa:bccl") is True
    assert accelerator.is_accelerator_backend("gloo") is False


@pytest.mark.unit
def test_supa_availability_handles_missing_torch_namespace(monkeypatch):
    monkeypatch.delattr(accelerator.torch, "supa", raising=False)

    assert accelerator.is_supa_available() is False


@pytest.mark.unit
def test_gcu_backend_maps_devices_and_process_groups(monkeypatch):
    monkeypatch.setattr(accelerator.GCUAccelerator, "is_available", lambda self: True)
    monkeypatch.setenv("TOPS_VISIBLE_DEVICES", "2,5")
    accelerator.set_accelerator(accelerator.GCUAccelerator())

    assert accelerator.device_type() == "cuda"
    assert accelerator.visible_devices_env_key() == "TOPS_VISIBLE_DEVICES"
    assert accelerator.resolve_visible_device_id("5") == 1
    assert accelerator.process_group_backend() == "eccl"
    assert accelerator.weight_update_backend() == "eccl"
    assert accelerator.process_group_backend("gloo") == "gloo"
    assert accelerator.is_accelerator_backend("eccl") is True
    assert accelerator.is_accelerator_backend("gloo") is False


@pytest.mark.unit
def test_gcu_backend_skips_cuda_only_capabilities():
    backend = accelerator.GCUAccelerator()

    assert backend.supports("nvml_affinity") is False
    assert backend.supports("requires_cpu_initialization") is False
    for capability in ("triton_kernels", "vllm_fp8_utils", "cuda_int4_extension", "strict_fp32_logits"):
        assert backend.supports(capability) is False


@pytest.mark.unit
def test_gcu_backend_is_selected_when_a_device_is_visible(monkeypatch):
    monkeypatch.setattr(gcu_backend, "glob", lambda pattern: ["/dev/gcu0"])
    monkeypatch.setattr(gcu_backend, "_import_torch_gcu", lambda: True)
    monkeypatch.setattr(gcu_backend, "_is_gcu_device", lambda index=0: True)
    monkeypatch.setattr(gcu_backend.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(gcu_backend.torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(accelerator, "is_musa_available", lambda: False)
    monkeypatch.setattr(accelerator, "is_npu_available", lambda: False)
    monkeypatch.setattr(accelerator, "is_supa_available", lambda: False)
    monkeypatch.setattr(accelerator, "_cuda_available", lambda: True)

    assert accelerator.initialize_accelerator().name == "gcu"
    assert accelerator.process_group_backend() == "eccl"


@pytest.mark.unit
def test_gcu_runtime_is_not_imported_without_a_visible_device(monkeypatch):
    monkeypatch.setattr(gcu_backend, "glob", lambda pattern: [])
    monkeypatch.setattr(gcu_backend, "_import_torch_gcu", lambda: pytest.fail("the runtime must not be imported"))
    monkeypatch.setattr(accelerator, "_cuda_available", lambda: False)

    assert gcu_backend.is_gcu_available() is False
    assert accelerator.initialize_accelerator() is None


@pytest.mark.unit
def test_gcu_bootstrap_imports_runtime_once(monkeypatch):
    imports = []
    monkeypatch.setattr(gcu_backend, "_import_torch_gcu", lambda: imports.append("torch_gcu") or True)

    assert gcu_backend.bootstrap_torch_gcu() is True
    assert gcu_backend.bootstrap_torch_gcu() is True
    assert imports == ["torch_gcu"]


@pytest.mark.unit
def test_explicit_gcu_request_reports_missing_runtime(monkeypatch):
    monkeypatch.setenv("VIME_ACCELERATOR", "gcu")
    monkeypatch.setattr(gcu_backend, "glob", lambda pattern: [])
    monkeypatch.setattr(gcu_backend, "_import_torch_gcu", lambda: False)

    with pytest.raises(RuntimeError, match="torch_gcu is unavailable"):
        accelerator.get_accelerator()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))


@pytest.fixture
def no_local_backend(monkeypatch):
    monkeypatch.setattr(accelerator, "_register_builtin_backends", lambda: None)


class HookAccelerator(FakeAccelerator):
    ray_device_key = "CUSTOM"

    def __init__(self):
        raise AssertionError("Backend descriptions must not construct a device runtime")

    @classmethod
    def device_env_qualname(cls):
        return "test_accelerator_hooks"

    @classmethod
    def megatron_lifecycle_qualname(cls):
        return "test_accelerator_hooks"

    @classmethod
    def weight_transfer_backend(cls, transport):
        return f"custom_{transport}"

    @classmethod
    def weight_transfer_init_info_qualname(cls, transport):
        return "types.SimpleNamespace"


@pytest.mark.unit
@pytest.mark.parametrize("custom", [False, True])
def test_ray_resources_follow_backend_without_a_local_device(monkeypatch, no_local_backend, custom):
    import ray

    from vime.ray import resources

    if custom:
        accelerator.register_accelerator("custom", HookAccelerator, lambda: False)
        monkeypatch.setenv("VIME_ACCELERATOR", "custom")
    monkeypatch.setattr(ray, "get_gpu_ids", lambda: [3], raising=False)
    context = SimpleNamespace(get_accelerator_ids=lambda: {"CUSTOM": ["5"]})
    monkeypatch.setattr(ray, "get_runtime_context", lambda: context, raising=False)

    assert resources.bundle(cpu_count=2) == {"CUSTOM" if custom else "GPU": 1, "CPU": 2}
    assert resources.actor_options(0.5) == (
        {"num_gpus": 0, "resources": {"CUSTOM": 0.5}} if custom else {"num_gpus": 0.5}
    )
    assert resources.accelerator_ids() == (["5"] if custom else ["3"])
    assert accelerator._ACCELERATOR is None


@pytest.mark.unit
def test_default_backend_hooks_preserve_the_callers_environment(no_local_backend):
    from vime.backends import megatron_lifecycle
    from vime.utils import device_env

    args = SimpleNamespace(offload_train=True)
    inherited = {"LD_PRELOAD": "caller.so", "TMS_INIT_ENABLE": "1", "CUDA_VISIBLE_DEVICES": "0,1"}
    expected = dict(inherited)
    for hook in (device_env.current().train_actor_env, device_env.current().engine_actor_env):
        assert hook(args, inherited) == expected
    assert device_env.current().serving_subprocess_env(inherited, visible_devices="2", colocate=True) == expected
    assert inherited == expected
    assert megatron_lifecycle.current() is megatron_lifecycle
    megatron_lifecycle.current().before_import()
    megatron_lifecycle.current().after_args(args)


@pytest.mark.unit
def test_backend_overrides_resolve_without_a_local_device(monkeypatch, no_local_backend):
    from vime.backends import megatron_lifecycle
    from vime.utils import device_env

    module = ModuleType("test_accelerator_hooks")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    accelerator.register_accelerator("custom", HookAccelerator, lambda: False)
    monkeypatch.setenv("VIME_ACCELERATOR", "custom")

    assert device_env.current() is module
    assert megatron_lifecycle.current() is module
    assert accelerator.weight_transfer_backend("distributed") == "custom_distributed"
    assert accelerator.weight_transfer_init_info("distributed", rank=3).rank == 3


@pytest.mark.unit
@pytest.mark.parametrize(
    "device,native_module_name,native_class_name",
    [
        ("cuda", "vllm.v1.worker.gpu_worker", "Worker"),
        ("npu", "vllm_ascend.worker.worker", "NPUWorker"),
    ],
)
def test_weight_checker_loads_native_worker_on_class_lookup(
    monkeypatch, device, native_module_name, native_class_name
):
    if device == "cuda" and accelerator.torch.version.hip is not None:
        pytest.skip("CUDA weight checker is unavailable on ROCm")

    monkeypatch.setenv("VIME_ACCELERATOR", device)
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu_worker", None)
    monkeypatch.setitem(sys.modules, "vllm_ascend.worker.worker", None)

    qualname = accelerator.weight_checker_worker_qualname()
    assert qualname is not None
    module_name, class_name = qualname.rsplit(".", 1)
    module = import_module(module_name)
    monkeypatch.delitem(vars(module), class_name, raising=False)
    with pytest.raises(ModuleNotFoundError, match=native_module_name):
        getattr(module, class_name)

    native_worker = type(native_class_name, (), {})
    native_module = ModuleType(native_module_name)
    setattr(native_module, native_class_name, native_worker)
    monkeypatch.setitem(sys.modules, native_module_name, native_module)

    try:
        worker = getattr(module, class_name)
        assert issubclass(worker, native_worker)
        assert f"{worker.__module__}.{worker.__qualname__}" == qualname
        assert getattr(module, class_name) is worker
    finally:
        vars(module).pop(class_name, None)


@pytest.mark.unit
def test_npu_hooks_resolve_through_shared_interfaces(monkeypatch, no_local_backend):
    from vime.backends import megatron_lifecycle
    from vime.ray import resources
    from vime.utils import device_env
    from vime_plugins.ascend import device_env as npu_env
    from vime_plugins.ascend import megatron_lifecycle as npu_lifecycle

    accelerator.register_accelerator("npu", accelerator.NPUAccelerator, lambda: False)
    monkeypatch.setenv("VIME_ACCELERATOR", "npu")

    assert resources.bundle() == {"NPU": 1, "CPU": 1}
    assert resources.actor_options(1) == {"num_gpus": 0, "resources": {"NPU": 1}}
    assert accelerator.weight_transfer_backend("ipc") == "npu_ipc"
    assert accelerator.weight_transfer_backend("distributed") == "hccl"
    assert device_env.current() is npu_env
    assert megatron_lifecycle.current() is npu_lifecycle
    assert callable(npu_lifecycle.before_import)
    assert callable(npu_lifecycle.after_args)


@pytest.mark.unit
def test_function_factory_requires_runtime_selection_before_describing_backend(monkeypatch, no_local_backend):
    from vime.ray import resources

    calls = []

    def factory():
        calls.append("create")
        return FakeAccelerator()

    accelerator.register_accelerator("custom", factory, lambda: True)
    monkeypatch.setenv("VIME_ACCELERATOR", "custom")

    with pytest.raises(TypeError, match="custom.*requires class registration"):
        resources.actor_options(1)
    assert calls == []

    selected = accelerator.get_accelerator()
    assert accelerator.get_accelerator() is selected
    assert resources.actor_options(1) == {"num_gpus": 1}
    assert calls == ["create"]


@pytest.mark.unit
@pytest.mark.parametrize("platform,backend", [("cuda", "sparse_nccl"), ("npu", "sparse_hccl")])
def test_sparse_transport_description_is_lazy(monkeypatch, no_local_backend, platform, backend):
    cls = accelerator.CUDAAccelerator if platform == "cuda" else accelerator.NPUAccelerator
    accelerator.register_accelerator(platform, cls, lambda: False)
    monkeypatch.setenv("VIME_ACCELERATOR", platform)
    assert accelerator.weight_transfer_backend("sparse") == backend
    assert backend in cls.weight_transfer_init_info_qualname("sparse")
    assert accelerator._ACCELERATOR is None


@pytest.mark.unit
@pytest.mark.parametrize(
    "cls,transport",
    [
        (accelerator.CUDAAccelerator, "sparse_hccl"),
        (accelerator.NPUAccelerator, "sparse_nccl"),
        (accelerator.MUSAAccelerator, "sparse"),
        (accelerator.SUPAAccelerator, "sparse"),
    ],
)
def test_sparse_unsupported_transports_fail_before_import(cls, transport):
    for lookup in (cls.weight_transfer_backend, cls.weight_transfer_init_info_qualname):
        with pytest.raises(ValueError, match="Unknown weight transport"):
            lookup(transport)


@pytest.mark.unit
def test_sparse_npu_init_registers_vendor_engines_before_construction(monkeypatch):
    from vime_plugins.ascend import weight_transfer

    events = []
    monkeypatch.setattr(weight_transfer, "_load_vllm_ascend", lambda: events.append("plugins"))
    module = ModuleType("vllm_ascend.distributed.weight_transfer.sparse_hccl_engine")

    def init_info(**kwargs):
        assert events == ["plugins"]
        events.append("init")
        return SimpleNamespace(backend="sparse_hccl", **kwargs)

    module.SparseHCCLTrainerInitInfo = init_info
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv("VIME_ACCELERATOR", "npu")
    result = accelerator.weight_transfer_init_info(
        "sparse", master_address="localhost", master_port=1234, world_size=3, rank=0
    )
    assert result.backend == "sparse_hccl" and result.world_size == 3
    assert events == ["plugins", "init"]
