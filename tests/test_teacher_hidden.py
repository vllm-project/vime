import threading

import pytest
import torch

from vime.backends.megatron_utils.teacher_hidden import HiddenStateRequest, TeacherHiddenPrefetch

NUM_GPUS = 0


def test_excluded_response_has_no_remote_fetch_or_h2d():
    def resolver(payload):
        raise AssertionError("Excluded response must not fetch teacher states")

    with TeacherHiddenPrefetch(
        [[HiddenStateRequest(None, 10, ((0, 10),))]], "cpu", resolver=resolver
    ) as step:
        assert step.begin(0) == [None]
        assert step.stats["fetched_bytes"] == step.stats["max_host_batch_bytes"] == 0


def _request(i, ranges=((0, 2), (4, 6))):
    return HiddenStateRequest(dict(id=i, shape=(6, 3), dtype="float32"), 6, ranges)


def test_prefetch_reads_only_one_batch_ahead_and_preserves_cp_row_order():
    loaded, second = [], threading.Event()
    source = torch.arange(18, dtype=torch.float32).reshape(6, 3)

    def resolver(payload):
        loaded.append(payload["id"])
        if payload["id"] == 1:
            second.set()
        return source + payload["id"]

    with TeacherHiddenPrefetch(
        [[_request(i)] for i in range(3)], "cpu", resolver=resolver
    ) as step:
        first = step.begin(0)[0]
        assert second.wait(2)
        assert loaded == [0, 1]
        torch.testing.assert_close(first, source[[0, 1, 4, 5]])
        for i in (1, 2):
            torch.testing.assert_close(step.begin(i)[0], (source + i)[[0, 1, 4, 5]])
        torch.testing.assert_close(first, source[[0, 1, 4, 5]])
    assert step.closed and step.stats["batches"] == 3
    assert step.stats["max_host_batch_bytes"] == 48


def test_empty_cp_partition_never_fetches_remote_object():
    def resolver(payload):
        raise AssertionError("Unneeded Mooncake fetch")

    with TeacherHiddenPrefetch(
        [[_request(0, ((0, 0), (0, 0)))]], "cpu", resolver=resolver
    ) as step:
        tensor = step.begin(0)[0]
        assert tensor.shape == (0, 3)
        assert step.stats["fetched_bytes"] == 0


def test_order_and_worker_errors_drain_on_exit():
    def resolver(payload):
        raise ValueError("missing object")

    with pytest.raises(ValueError, match="missing object"):
        with TeacherHiddenPrefetch([[_request(0)]], "cpu", resolver=resolver) as step:
            step.begin(0)
    assert step.closed
    assert not any(t.is_alive() for t in step.executor._threads)
    with pytest.raises(RuntimeError, match="plan order"):
        with TeacherHiddenPrefetch([[_request(0)]], "cpu", resolver=resolver) as step:
            step.begin(1)
    assert step.closed


def test_cleanup_waits_for_background_read_before_reference_release():
    entered, release = threading.Event(), threading.Event()

    def resolver(payload):
        entered.set()
        assert release.wait(2)
        return torch.zeros(6, 3)

    step = TeacherHiddenPrefetch([[_request(0)]], "cpu", resolver=resolver)
    assert entered.wait(2)
    closer = threading.Thread(target=step.close)
    closer.start()
    assert not step.closed
    release.set()
    closer.join(2)
    assert step.closed and not closer.is_alive()
