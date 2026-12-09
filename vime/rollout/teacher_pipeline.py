"""Bounded accepted-sample stream with explicit completion and cancellation."""

import asyncio
import threading
from collections import deque


class TeacherPipeline:
    def __init__(self, score, *, concurrency, max_context, streaming=False):
        self.score = score
        self.concurrency = concurrency
        self.streaming = streaming
        self.max_samples = concurrency * 2
        self.max_tokens = concurrency * max_context
        self.queue = deque()
        self.condition = threading.Condition()
        self.samples = self.tokens = 0
        self.submitted = set()
        self.closed = self.aborted = False
        self.failure = None
        self.thread = threading.Thread(target=self._run, name="teacher-pipeline", daemon=False)
        self.thread.start()

    async def submit(self, samples):
        while samples and isinstance(samples[0], list):
            samples = [sample for group in samples for sample in group]
        await asyncio.to_thread(self._submit, samples)

    def _submit(self, samples):
        tokens = sum(len(sample.tokens) for sample in samples)
        with self.condition:
            # A single long accepted group may exceed the budget; admit it only
            # into an empty stream, so neither teacher ordering nor quotas block EOF.
            while self.samples and (
                self.samples + len(samples) > self.max_samples or self.tokens + tokens > self.max_tokens
            ):
                self._check()
                self.condition.wait()
            self._check()
            ids = {id(sample) for sample in samples}
            if len(ids) != len(samples) or self.submitted & ids:
                raise ValueError("Accepted sample submitted twice to teacher pipeline")
            self.submitted.update(ids)
            self.queue.append((samples, tokens))
            self.samples += len(samples)
            self.tokens += tokens
            self.condition.notify_all()

    def _check(self):
        if self.failure is not None:
            raise self.failure
        if self.closed or self.aborted:
            raise RuntimeError("Teacher pipeline no longer accepts samples")

    def _run(self):
        try:
            if self.streaming:
                asyncio.run(self._stream())
                return
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.queue or self.closed or self.aborted)
                    if self.aborted or (self.closed and not self.queue):
                        return
                    batch, tokens = [], 0
                    while self.queue and len(batch) < self.max_samples // 2:
                        group, count = self.queue.popleft()
                        batch.extend(group)
                        tokens += count
                asyncio.run(self.score(batch))
                with self.condition:
                    self.samples -= len(batch)
                    self.tokens -= tokens
                    self.condition.notify_all()
        except BaseException as exc:
            with self.condition:
                self.failure = exc
                self.condition.notify_all()

    def _take(self):
        with self.condition:
            self.condition.wait_for(lambda: self.queue or self.closed or self.aborted)
            if self.aborted or not self.queue:
                return None
            return self.queue.popleft()

    async def _stream(self):
        async def worker():
            while (item := await asyncio.to_thread(self._take)) is not None:
                samples, tokens = item
                try:
                    await self.score(samples)
                except BaseException as exc:
                    with self.condition:
                        if self.failure is None:
                            self.failure = exc
                        self.aborted = True
                        self.queue.clear()
                        self.condition.notify_all()
                    return
                finally:
                    with self.condition:
                        self.samples -= len(samples)
                        self.tokens -= tokens
                        self.condition.notify_all()

        await asyncio.gather(*(worker() for _ in range(self.concurrency)))

    def finish(self, samples):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        self.thread.join()
        if self.failure is not None:
            raise self.failure
        if self.submitted != {id(sample) for sample in samples} or len(samples) != len(self.submitted):
            raise ValueError("Final training batch differs from accepted teacher samples")

    def abort(self):
        with self.condition:
            self.aborted = True
            self.queue.clear()
            self.condition.notify_all()
        self.thread.join()
