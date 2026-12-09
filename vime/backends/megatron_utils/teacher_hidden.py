"""One-microbatch lookahead for response-aligned, CP-local teacher states."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass

import torch

from vime.utils.hidden_states import resolve_hidden_states_batch, resolve_hidden_states_tensor

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HiddenStateRequest:
    payload: dict | None
    response_length: int
    row_ranges: tuple[tuple[int, int], ...]


class TeacherHiddenPrefetch:
    """Read/transfer microbatch i+1 while the loss stage computes i via vectorized RDMA MR batch reads."""

    def __init__(self, plans, device, *, resolver=None):
        if not plans:
            raise ValueError("Hidden-state prefetch requires a nonempty microbatch plan")
        self.plans, self.device, self.resolver = plans, torch.device(device), resolver
        self.cuda = self.device.type == "cuda"
        self.stream = torch.cuda.Stream(device=self.device) if self.cuda else None
        if self.cuda:
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="teacher-hidden")
        self.next_index = 0
        self.closed = False
        self.stats = dict(
            batches=0,
            prefetched_batches=0,
            fetched_bytes=0,
            h2d_bytes=0,
            wait_seconds=0.0,
            max_host_batch_bytes=0,
        )
        self.future = self.executor.submit(self._load, 0)

    def _load(self, index: int):
        with torch.cuda.device(self.device) if self.cuda else nullcontext():
            return self._load_on_device(index)

    def _load_on_device(self, index: int):
        plan = self.plans[index]
        cpu: list[torch.Tensor | None] = [None] * len(plan)
        batch_indices: list[int] = []
        batch_reqs: list[tuple[dict, tuple[tuple[int, int], ...]]] = []
        batch_expected_rows: list[int] = []
        use_batch_resolver = self.resolver is None or self.resolver is resolve_hidden_states_tensor
        fetched_bytes = 0

        for idx, request in enumerate(plan):
            if request.payload is None:
                continue
            ranges = request.row_ranges
            if any(not 0 <= start <= end <= request.response_length for start, end in ranges):
                raise ValueError("Invalid CP-local teacher hidden-state range")
            rows = sum(end - start for start, end in ranges)
            payload = request.payload
            if not rows:
                shape = payload.get("shape")
                if shape is None:
                    shape = payload["array"].shape
                cpu[idx] = torch.empty((0, *shape[1:]), dtype=getattr(torch, payload["dtype"]))
                continue
            if use_batch_resolver:
                batch_indices.append(idx)
                batch_reqs.append((payload, ranges))
                batch_expected_rows.append(rows)
            else:
                tensor = self.resolver(payload)
                fetched_bytes += tensor.numel() * tensor.element_size()
                if tensor.device.type != "cpu" or len(tensor) != request.response_length:
                    raise ValueError("Teacher prefetch resolver must return response-aligned CPU states")
                output = torch.empty((rows, *tensor.shape[1:]), dtype=tensor.dtype, pin_memory=self.cuda)
                offset = 0
                for start, end in ranges:
                    output[offset : offset + end - start].copy_(tensor[start:end])
                    offset += end - start
                del tensor
                cpu[idx] = output

        if batch_reqs:
            resolved_list, batch_fetched = resolve_hidden_states_batch(batch_reqs)
            fetched_bytes += batch_fetched
            for idx, sliced, expected_rows in zip(batch_indices, resolved_list, batch_expected_rows, strict=True):
                if sliced.device.type != "cpu" or len(sliced) != expected_rows:
                    raise ValueError("Teacher prefetch resolver must return CP-sliced CPU states")
                if self.cuda:
                    output = torch.empty(sliced.shape, dtype=sliced.dtype, pin_memory=True)
                    output.copy_(sliced)
                    cpu[idx] = output
                else:
                    cpu[idx] = sliced

        nbytes = sum(t.numel() * t.element_size() for t in cpu if t is not None)
        with torch.cuda.stream(self.stream) if self.cuda else nullcontext():
            tensors = [t.to(device=self.device, non_blocking=self.cuda) if t is not None else None for t in cpu]
            if self.cuda:
                ready = torch.cuda.Event()
                ready.record(self.stream)
        if self.cuda:
            ready.synchronize()
        return tensors, fetched_bytes, nbytes

    def begin(self, index: int):
        if self.closed or index != self.next_index or index >= len(self.plans):
            raise RuntimeError("Hidden-state microbatches must execute once in plan order")
        started = time.perf_counter()
        tensors, fetched, nbytes = self.future.result()
        self.future = None
        self.stats["wait_seconds"] += time.perf_counter() - started
        self.stats["batches"] += 1
        self.stats["prefetched_batches"] += int(index > 0)
        self.stats["fetched_bytes"] += fetched
        self.stats["h2d_bytes"] += nbytes if self.cuda else 0
        self.stats["max_host_batch_bytes"] = max(self.stats["max_host_batch_bytes"], nbytes)
        if self.cuda:
            for tensor in tensors:
                if tensor is not None:
                    tensor.record_stream(torch.cuda.current_stream(self.device))
        self.next_index += 1
        if self.next_index < len(self.plans):
            self.future = self.executor.submit(self._load, self.next_index)
        return tensors

    def close(self) -> None:
        if self.closed:
            return
        try:
            self.executor.shutdown(wait=True, cancel_futures=True)
            if self.cuda:
                self.stream.synchronize()
                torch.cuda.current_stream(self.device).synchronize()
        finally:
            self.future = None
            self.closed = True
            logger.info("TEACHER_HIDDEN_PREFETCH %s", self.stats)

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        try:
            if kind is None and self.next_index != len(self.plans):
                raise RuntimeError("Hidden-state prefetch ended before every microbatch was consumed")
        finally:
            self.close()
