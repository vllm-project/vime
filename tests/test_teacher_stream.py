import asyncio
import threading
from types import SimpleNamespace

import pytest

from vime.rollout.teacher_pipeline import TeacherPipeline


@pytest.mark.parametrize("streaming", [False, True])
def test_imbalanced_accepted_stream_and_empty_teacher_keep_identity_and_masks(streaming):
    samples = [
        SimpleNamespace(
            index=i,
            tokens=list(range(5 + i)),
            teacher="a" if i < 5 else "b",
            loss_mask=[0, 1],
        )
        for i in range(7)
    ]
    seen = []

    async def score(group):
        for sample in group:
            seen.append(sample)
            sample.scored = True

    pipeline = TeacherPipeline(score, concurrency=2, max_context=12, streaming=streaming)

    async def produce():
        for sample in samples:
            await pipeline.submit([sample])

    asyncio.run(produce())
    pipeline.finish(samples)
    assert {id(s) for s in seen} == {id(s) for s in samples}
    assert len(seen) == len(samples)
    assert all(s.scored and s.loss_mask == [0, 1] for s in samples)
    assert not pipeline.thread.is_alive()


@pytest.mark.parametrize("streaming", [False, True])
def test_abort_drains_active_producer_before_return(streaming):
    started, release, finished = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )

    async def score(group):
        started.set()
        await asyncio.to_thread(release.wait)
        finished.set()

    pipeline = TeacherPipeline(score, concurrency=1, max_context=10, streaming=streaming)
    asyncio.run(pipeline.submit([SimpleNamespace(tokens=[1])]))
    assert started.wait(2)
    abort = threading.Thread(target=pipeline.abort)
    abort.start()
    assert not finished.is_set()
    release.set()
    abort.join(2)
    assert finished.is_set() and not abort.is_alive() and not pipeline.thread.is_alive()


@pytest.mark.parametrize("streaming", [False, True])
def test_stream_failure_wakes_backpressured_producer(streaming):
    started, release = threading.Event(), threading.Event()

    async def score(group):
        started.set()
        await asyncio.to_thread(release.wait)
        raise ValueError("teacher failed")

    pipeline = TeacherPipeline(score, concurrency=1, max_context=1, streaming=streaming)
    asyncio.run(pipeline.submit([SimpleNamespace(tokens=[1])]))
    assert started.wait(2)
    release.set()
    with pytest.raises(ValueError, match="teacher failed"):
        asyncio.run(pipeline.submit([SimpleNamespace(tokens=[2])]))
    pipeline.abort()


def test_resident_teacher_receives_next_sample_before_previous_request_finishes():
    first, second, release = threading.Event(), threading.Event(), threading.Event()

    async def score(group):
        if group[0].index == 0:
            first.set()
            assert await asyncio.to_thread(release.wait, 5)
        else:
            second.set()

    samples = [SimpleNamespace(index=i, tokens=[1]) for i in range(2)]
    pipeline = TeacherPipeline(score, concurrency=2, max_context=4, streaming=True)
    try:
        asyncio.run(pipeline.submit([samples[0]]))
        assert first.wait(2)
        asyncio.run(pipeline.submit([samples[1]]))
        assert second.wait(2), "Second scoring request waited for the first to finish"
    finally:
        release.set()
        pipeline.finish(samples)


def test_eof_rejects_post_acceptance_batch_change():
    async def score(group):
        pass

    pipeline = TeacherPipeline(score, concurrency=1, max_context=10)
    asyncio.run(pipeline.submit([SimpleNamespace(tokens=[1])]))
    with pytest.raises(ValueError, match="differs"):
        pipeline.finish([])
