from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vime.backends.megatron_utils.server import megatron_server
from vime.ray import actor_group

NUM_GPUS = 0


def _sample_manager(args):
    return megatron_server.SampleManager.__ray_metadata__.modified_class(args, None)


class _ActorHandleShim:
    """Expose SampleManager methods through `.remote(...)` like a Ray ActorHandle."""

    def __init__(self, target):
        self._target = target

    def __getattr__(self, name):
        return SimpleNamespace(remote=getattr(self._target, name))


def test_register_training_actors_defaults_start_version_to_zero():
    manager = _sample_manager(Namespace())

    configuration = manager.register_training_actors("actor", [], Namespace())

    assert configuration == {"update_weight_start_version": 0}


def test_register_training_actors_uses_configured_start_version():
    manager = _sample_manager(Namespace(update_weight_start_version=7))

    configuration = manager.register_training_actors("actor", [], Namespace())

    assert configuration == {"update_weight_start_version": 7}


@pytest.mark.parametrize(
    ("manager_start_version", "group_start_version", "expected_version"),
    [
        (None, None, 0),
        (5, 5, 5),
        (9, 2, 9),
    ],
)
def test_ray_train_group_create_registers_with_sample_manager(
    monkeypatch, manager_start_version, group_start_version, expected_version
):
    """Verify RayTrainGroup.create registers actors against SampleManager and propagates start version."""
    manager_args = Namespace()
    if manager_start_version is not None:
        manager_args.update_weight_start_version = manager_start_version
    manager_handle = _ActorHandleShim(_sample_manager(manager_args))

    group_args = Namespace(train_env_vars={}, offload_train=False, use_routing_replay=False)
    if group_start_version is not None:
        group_args.update_weight_start_version = group_start_version

    worker = Mock()
    worker.get_master_addr_and_port.remote.return_value = ("127.0.0.1", 12345)
    worker.init.remote.return_value = 0
    remote_class = Mock()
    remote_class.options.return_value = remote_class
    remote_class.remote.return_value = worker

    monkeypatch.setattr(actor_group.ray, "remote", lambda **kw: lambda cls: remote_class)
    monkeypatch.setattr(actor_group.ray, "get", lambda value: value)

    group = actor_group.RayTrainGroup(
        group_args,
        num_nodes=1,
        num_gpus_per_node=1,
        pg=(object(), [0], [0]),
        role="actor",
        actor_cls=object,
    )

    assert group.create(rollout_manager=manager_handle) == [0]
    init_args = worker.init.remote.call_args.args[0]
    assert init_args.update_weight_start_version == expected_version
    assert group._disk_weight_version == expected_version
    worker.set_rollout_manager.remote.assert_called_once_with(manager_handle)


class _UpdateHandle:
    def __init__(self, result):
        self._result = result

    @property
    def update_weights(self):
        return SimpleNamespace(remote=lambda **kwargs: self._result)


def _group_returning(result, **overrides):
    group = object.__new__(actor_group.RayTrainGroup)
    group.role = "actor"
    group.args = Namespace(update_weight_mode="distributed", update_weight_transport="nccl")
    group._actor_handlers = [_UpdateHandle(result)]
    return group


@pytest.mark.unit
def test_update_weights_reports_whether_engines_received_weights(monkeypatch):
    monkeypatch.setattr(actor_group.ray, "get", lambda value: value)

    assert _group_returning(True).update_weights() is True
    assert _group_returning(None).update_weights() is False


@pytest.mark.unit
def test_disk_update_keeps_version_when_no_engine_updated(monkeypatch):
    monkeypatch.setattr(actor_group.ray, "get", lambda value: value)
    group = object.__new__(actor_group.RayTrainGroup)
    group.role = "actor"
    group.args = Namespace(
        update_weight_mode="full",
        update_weight_transport="disk",
        update_weight_disk_dir="/nonexistent",
        release_train=False,
        update_weight_disk_keep_files=True,
    )
    group._disk_weight_version = 3
    group._actor_handlers = [_UpdateHandle(None)]

    assert group.update_weights() is False
    assert group._disk_weight_version == 3


@pytest.mark.unit
@pytest.mark.parametrize("result", [False, None])
def test_incomplete_disk_publication_keeps_version_and_skips_reload(monkeypatch, result):
    monkeypatch.setattr(actor_group.ray, "get", lambda value: value)
    group = object.__new__(actor_group.RayTrainGroup)
    group.role = "actor"
    group.args = Namespace(
        update_weight_mode="full",
        update_weight_transport="disk",
        update_weight_disk_dir="/nonexistent",
        release_train=False,
        update_weight_disk_keep_files=True,
    )
    group._disk_weight_version = 3
    group._actor_handlers = [_UpdateHandle(True), _UpdateHandle(result)]
    group._reload_rollout_weights_from_disk = Mock()

    assert group.update_weights() is False
    assert group._disk_weight_version == 3
    group._reload_rollout_weights_from_disk.assert_not_called()


@pytest.mark.unit
@pytest.mark.parametrize("result", [False, None])
def test_incomplete_distributed_publication_reports_failure(monkeypatch, result):
    monkeypatch.setattr(actor_group.ray, "get", lambda value: value)
    group = _group_returning(result)

    assert group.update_weights() is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
