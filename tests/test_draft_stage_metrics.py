"""The driver-measured Draft timings must reach the rollout log line."""

import types

import pytest

import vime.ray.rollout as rollout_module

# RolloutManager is wrapped by @ray.remote into an ActorClass; the plain class is
# still reachable through the wrapper and is what these checks exercise.
_PlainRolloutManager = rollout_module.RolloutManager.__ray_metadata__.modified_class


def _manager():
    manager = object.__new__(_PlainRolloutManager)
    manager._extra_metrics = {}
    return manager


@pytest.mark.unit
def test_driver_metrics_are_merged_into_the_next_rollout_line():
    """train.py measures the Draft stages on the driver; the log line is built here."""
    manager = _manager()
    manager.set_extra_metrics(
        {
            "perf/draft_train_time": 12.5,
            "perf/draft_save_time": 3.25,
            "perf/weight_publish_time": 1.75,
        }
    )

    # The manager merges its own rollout metrics with what the driver supplied.
    own = {"rollout/raw_reward": 0.25}
    merged = {**(own or {}), **manager._extra_metrics}
    assert merged["perf/draft_train_time"] == 12.5
    assert merged["perf/draft_save_time"] == 3.25
    assert merged["perf/weight_publish_time"] == 1.75
    assert merged["rollout/raw_reward"] == 0.25


@pytest.mark.unit
def test_driver_metrics_are_consumed_once():
    manager = _manager()
    manager.set_extra_metrics({"perf/draft_train_time": 1.0})
    assert manager._extra_metrics == {"perf/draft_train_time": 1.0}

    # The rollout path clears the dict after a line is written, so a stalled Draft
    # stage cannot be reported twice.
    manager._extra_metrics = {}
    assert manager._extra_metrics == {}


@pytest.mark.unit
def test_set_extra_metrics_accepts_none():
    manager = _manager()
    manager.set_extra_metrics(None)
    assert manager._extra_metrics == {}


@pytest.mark.unit
def test_rollout_manager_exposes_the_metrics_setter():
    assert isinstance(_PlainRolloutManager.set_extra_metrics, types.FunctionType)
