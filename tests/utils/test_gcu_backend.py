"""CPU regressions for the standalone Enflame GCU device and plugin implementation."""

import importlib
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from vime.utils.accelerator.gcu import GCUAccelerator
from vime_plugins.gcu import device_env

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("visible_devices", "device_nodes", "expected"),
    [
        ("0", ["/dev/gcu0"], True),
        ("0", [], False),
        ("-1", ["/dev/gcu0"], False),
        ("", ["/dev/gcu0"], False),
    ],
)
def test_gcu_availability_checks_devices_before_runtime(monkeypatch, visible_devices, device_nodes, expected):
    from vime.utils.accelerator import gcu as gcu_backend

    monkeypatch.setenv("TOPS_VISIBLE_DEVICES", visible_devices)
    monkeypatch.setattr(gcu_backend, "glob", lambda pattern: device_nodes)
    monkeypatch.setattr(
        gcu_backend, "_import_torch_gcu", lambda: pytest.fail("availability must not import the runtime")
    )
    monkeypatch.setattr(gcu_backend.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(gcu_backend.torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(gcu_backend, "_is_gcu_device", lambda index=0: True)

    assert GCUAccelerator().is_available() is expected


def test_gcu_device_detection_uses_device_properties(monkeypatch):
    from vime.utils.accelerator import gcu as gcu_backend

    monkeypatch.setattr(gcu_backend.torch.cuda, "get_device_properties", lambda index: SimpleNamespace(sip_count=24))
    assert gcu_backend._is_gcu_device(0) is True

    monkeypatch.setattr(
        gcu_backend.torch.cuda, "get_device_properties", lambda index: SimpleNamespace(name="GCU L600")
    )
    assert gcu_backend._is_gcu_device(0) is True

    monkeypatch.setattr(
        gcu_backend.torch.cuda, "get_device_properties", lambda index: SimpleNamespace(name="NVIDIA H20")
    )
    assert gcu_backend._is_gcu_device(0) is False


def test_gcu_serving_subprocess_env_replaces_device_visibility():
    inherited = {
        "KEEP": "1",
        "CUDA_VISIBLE_DEVICES": "0,1",
        "HIP_VISIBLE_DEVICES": "0,1",
    }
    original = dict(inherited)

    env = device_env.serving_subprocess_env(inherited, visible_devices="4,5", colocate=True)

    assert env["TOPS_VISIBLE_DEVICES"] == "4,5"
    assert "CUDA_VISIBLE_DEVICES" not in env
    assert "HIP_VISIBLE_DEVICES" not in env
    assert env["KEEP"] == "1"
    assert inherited == original


def test_gcu_child_environment_hooks_keep_the_caller_environment():
    inherited = {"KEEP": "1"}
    args = SimpleNamespace(offload_train=True)

    assert device_env.train_actor_env(args, inherited) == inherited
    assert device_env.engine_actor_env(args, inherited) == inherited
    assert inherited == {"KEEP": "1"}


def test_gcu_hooks_resolve_through_shared_interfaces(monkeypatch):
    from vime.backends import megatron_lifecycle
    from vime.utils import accelerator
    from vime.utils import device_env as shared_device_env

    monkeypatch.setattr(accelerator, "_register_builtin_backends", lambda: None)
    accelerator.register_accelerator("gcu", accelerator.GCUAccelerator, lambda: False)
    monkeypatch.setenv("VIME_ACCELERATOR", "gcu")

    assert shared_device_env.current() is device_env
    assert megatron_lifecycle.current() is megatron_lifecycle
    assert accelerator.weight_transfer_backend("ipc") == "ipc"
    assert accelerator.weight_transfer_backend("distributed") == "eccl"
    assert accelerator.GCUAccelerator().visible_devices_env == "TOPS_VISIBLE_DEVICES"


def test_importing_the_gcu_package_loads_no_vendor_runtime():
    """Importing the implementation must neither select nor register a backend."""
    program = r"""
import importlib
import importlib.abc
import sys

class RejectVendorImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"torch_gcu", "vllm_gcu"}:
            raise AssertionError(f"Unexpected vendor import: {fullname}")
        return None

sys.meta_path.insert(0, RejectVendorImports())
from vime.utils import accelerator
registry = dict(accelerator._REGISTRY)
selected = accelerator._ACCELERATOR
for name in (
    "vime.utils.accelerator.gcu",
    "vime_plugins.gcu",
    "vime_plugins.gcu.device_env",
):
    importlib.import_module(name)
assert accelerator._REGISTRY == registry
assert accelerator._ACCELERATOR is selected
"""
    env = {**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"}
    result = subprocess.run([sys.executable, "-c", program], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_gcu_weight_transfer_uses_eccl_for_the_distributed_transport():
    """The distributed transfer is a collective, so it follows ECCL like NCCL does on a GPU host."""
    assert GCUAccelerator.weight_transfer_backend("ipc") == "ipc"
    assert GCUAccelerator.weight_transfer_backend("distributed") == "eccl"
    with pytest.raises(ValueError, match="Unknown weight transport"):
        GCUAccelerator.weight_transfer_backend("nope")


def test_gcu_weight_transfer_init_info_names_are_resolvable():
    """The GCU side of the distributed transfer must resolve without a vendor runtime."""
    from vime.utils.accelerator.base import Accelerator

    distributed = GCUAccelerator.weight_transfer_init_info_qualname("distributed")
    module_name, _, attr = distributed.rpartition(".")
    assert callable(getattr(importlib.import_module(module_name), attr))
    # The ipc handoff is the colocated path shared with the CUDA backend.
    assert GCUAccelerator.weight_transfer_init_info_qualname("ipc") == Accelerator.weight_transfer_init_info_qualname(
        "ipc"
    )
    with pytest.raises(ValueError, match="Unknown weight transport"):
        GCUAccelerator.weight_transfer_init_info_qualname("nope")


def test_gcu_runtime_attaches_devices_when_import_leaves_them_hidden(monkeypatch):
    """Releases that do not patch torch.cuda on import need transfer_to_gcu.init()."""
    from vime.utils.accelerator import gcu as gcu_backend

    calls = []
    transfer = SimpleNamespace(init=lambda: calls.append("init"))
    monkeypatch.setattr(gcu_backend.torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(
        gcu_backend.importlib, "import_module", lambda name: transfer if name.endswith("transfer_to_gcu") else None
    )

    gcu_backend._attach_gcu_devices()

    assert calls == ["init"]


def test_gcu_runtime_skips_attach_when_import_exposed_devices(monkeypatch):
    from vime.utils.accelerator import gcu as gcu_backend

    monkeypatch.setattr(gcu_backend.torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(
        gcu_backend.importlib,
        "import_module",
        lambda name: pytest.fail("must not call init when devices are already visible"),
    )

    gcu_backend._attach_gcu_devices()
