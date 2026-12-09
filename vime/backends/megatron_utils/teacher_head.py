"""Bounded host storage for frozen, TP-sharded teacher output projections."""

import json
import logging
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

logger = logging.getLogger(__name__)


def find_lm_head(checkpoint, output_weight_name=None):
    root = Path(checkpoint)
    config = json.loads((root / "config.json").read_text())
    text_config = config.get("text_config") or config
    tied = bool(
        text_config.get("tie_word_embeddings", config.get("tie_word_embeddings", False))
    )
    candidates = (
        (output_weight_name,)
        if output_weight_name
        else (
            (
                "lm_head.weight",
                "language_model.lm_head.weight",
                "model.embed_tokens.weight",
                "language_model.model.embed_tokens.weight",
            )
            if tied
            else ("lm_head.weight", "language_model.lm_head.weight")
        )
    )
    index = root / "model.safetensors.index.json"
    if index.is_file():
        weights = json.loads(index.read_text())["weight_map"]
        for name in candidates:
            if name in weights:
                return root / weights[name], name
    single = root / "model.safetensors"
    if single.is_file():
        with safe_open(single, framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
        for name in candidates:
            if name in keys:
                return single, name
    raise FileNotFoundError(
        f"Could not find teacher output weight {candidates!r} in checkpoint {checkpoint}"
    )


@dataclass(frozen=True)
class HeadSpec:
    path: Path
    tensor_name: str
    vocab_size: int
    hidden_size: int
    dtype: torch.dtype
    local_vocab_size: int
    vocab_start: int

    @property
    def valid_rows(self):
        return max(0, min(self.local_vocab_size, self.vocab_size - self.vocab_start))

    @property
    def shape(self):
        return (self.local_vocab_size, self.hidden_size)

    @property
    def nbytes(self):
        return self.local_vocab_size * self.hidden_size * self.dtype.itemsize


class TeacherHeadStore:
    """LRU of local vocabulary shards, with a strict pinned-memory byte budget."""

    def __init__(
        self,
        checkpoints,
        *,
        tp_rank,
        tp_size,
        local_vocab_size,
        vocab_size,
        output_weight_name=None,
        host_cache_bytes=0,
        minimum_slots=1,
        pin_memory=False,
    ):
        if tp_size < 1 or not 0 <= tp_rank < tp_size or local_vocab_size < 1:
            raise ValueError("Invalid teacher head vocabulary partition")
        if host_cache_bytes < 0 or minimum_slots < 1 or not checkpoints:
            raise ValueError("Teacher heads require checkpoints and a nonnegative host budget")
        self.specs = {}
        dtypes = {
            "BF16": torch.bfloat16,
            "F16": torch.float16,
            "F32": torch.float32,
            "F64": torch.float64,
        }
        for teacher, checkpoint in checkpoints.items():
            path, name = find_lm_head(checkpoint, output_weight_name)
            with safe_open(path, framework="pt", device="cpu") as handle:
                source = handle.get_slice(name)
                shape, dtype = source.get_shape(), source.get_dtype()
            if len(shape) != 2 or shape[0] != vocab_size or dtype not in dtypes:
                raise ValueError(
                    f"Invalid teacher head shape/dtype/vocabulary for {teacher!r}: {shape}, {dtype}"
                )
            if vocab_size > local_vocab_size * tp_size:
                raise ValueError("Teacher vocabulary exceeds the padded TP vocabulary")
            self.specs[teacher] = HeadSpec(
                path,
                name,
                shape[0],
                shape[1],
                dtypes[dtype],
                local_vocab_size,
                tp_rank * local_vocab_size,
            )
        largest = max(spec.nbytes for spec in self.specs.values())
        self.budget = host_cache_bytes or minimum_slots * largest
        if self.budget < largest:
            raise ValueError(
                f"Teacher head host cache needs at least {largest} bytes for one local shard"
            )
        self.pin_memory = pin_memory
        self.entries = OrderedDict()
        self.bytes = 0
        self.loads = 0

    def get(self, teacher):
        if teacher not in self.specs:
            raise ValueError(f"No frozen output head is configured for teacher {teacher!r}")
        if teacher in self.entries:
            self.entries.move_to_end(teacher)
            return self.entries[teacher][0]
        spec = self.specs[teacher]
        while self.bytes + spec.nbytes > self.budget:
            _, (tensor, event) = self.entries.popitem(last=False)
            if event is not None:
                event.synchronize()
            self.bytes -= tensor.numel() * tensor.element_size()
            del tensor
        tensor = torch.zeros(spec.shape, dtype=spec.dtype, pin_memory=self.pin_memory)
        if spec.valid_rows:
            with safe_open(spec.path, framework="pt", device="cpu") as handle:
                tensor[: spec.valid_rows].copy_(
                    handle.get_slice(spec.tensor_name)[
                        spec.vocab_start : spec.vocab_start + spec.valid_rows
                    ]
                )
        self.entries[teacher] = (tensor, None)
        self.bytes += spec.nbytes
        self.loads += 1
        return tensor

    def mark_transfer(self, teacher, event):
        tensor, _ = self.entries[teacher]
        self.entries[teacher] = (tensor, event)

    def clear(self):
        for _, event in self.entries.values():
            if event is not None:
                event.synchronize()
        self.entries.clear()
        self.bytes = 0


class TeacherHeadManager:
    """Local-shard cache and optional step-scoped, backward-safe prefetch."""

    def __init__(self, store, device):
        self.store = store
        self.device = torch.device(device)
        self.current = None
        self.tensor = None
        self.head_copies = 0
        self.step = None
        self.last_step_stats = None

    def get(self, teacher):
        if teacher != self.current or self.tensor is None:
            self.tensor = self.store.get(teacher).to(device=self.device, copy=True)
            self.current = teacher
            self.head_copies += 1
        return self.tensor, self.store.specs[teacher].valid_rows

    def release_gpu(self):
        if self.step is not None:
            self.step.close()
        self.tensor = None
        self.current = None

    def start_step(self, plans, slots):
        if self.step is not None:
            raise RuntimeError("A teacher head step is already active")
        self.release_gpu()
        self.step = TeacherHeadStep(self, plans, slots)
        return self.step


class _HeadLease:
    def __init__(self, batch):
        self.batch = batch
        self.completed = False

    def complete(self):
        if self.completed:
            raise RuntimeError(
                "Teacher head lease was reused; retained-graph backward is unsupported"
            )
        self.completed = True
        self.batch.pending -= 1
        if self.batch.step.cuda:
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(self.batch.step.device))
            self.batch.events.append(event)
        self.batch._release_if_finished()


class TeacherHeadBatch:
    """Own one bank until every loss invocation has finished reading it."""

    def __init__(self, step, index):
        self.step, self.index = step, index
        self.pending = 0
        self.sealed = False
        self.events = []

    def get(self, teacher):
        if self.sealed or self.step.closed:
            raise RuntimeError("Teacher head microbatch is no longer accepting loss calls")
        bank = self.step.banks[self.index % 2]
        if teacher not in self.step.plans[self.index]:
            raise ValueError(f"Teacher {teacher!r} is missing from the microbatch head plan")
        slot = bank["labels"].index(teacher)
        return bank["tensors"][slot], self.step.manager.store.specs[teacher].valid_rows

    def lease(self):
        if self.sealed or self.step.closed:
            raise RuntimeError("Cannot acquire a completed teacher head microbatch")
        self.pending += 1
        return _HeadLease(self)

    def seal(self):
        if self.sealed:
            raise RuntimeError(
                "Teacher head loss was evaluated twice; loss recomputation is unsupported"
            )
        self.sealed = True
        self._release_if_finished()

    def _release_if_finished(self):
        if not self.sealed or self.pending:
            return
        bank = self.step.banks[self.index % 2]
        if self.step.cuda:
            stream = torch.cuda.current_stream(self.step.device)
            for event in self.events:
                stream.wait_event(event)
            bank["free"] = torch.cuda.Event()
            bank["free"].record(stream)
        bank["owner"] = None


class TeacherHeadStep:
    """Loss-stage double buffering for non-interleaved training, one-step scope."""

    def __init__(self, manager, plans, slots):
        self.manager, self.device = manager, manager.device
        self.cuda = self.device.type == "cuda"
        self.plans = [list(dict.fromkeys(names)) for names in plans]
        if (
            slots not in (1, 2)
            or not self.plans
            or any(not names or len(names) > slots for names in self.plans)
        ):
            raise ValueError(
                "Head prefetch requires nonempty microbatches with at most 1 or 2 teachers"
            )
        if any(name not in manager.store.specs for names in self.plans for name in names):
            raise ValueError("Head plan contains an unknown teacher")
        self.slots = slots
        self.banks = [
            dict(
                labels=[object() for _ in range(slots)],
                tensors=[None] * slots,
                owner=None,
                free=None,
                ready=None,
                index=None,
            )
            for _ in range(2)
        ]
        self.transfer = torch.cuda.Stream(device=self.device) if self.cuda else None
        if self.cuda:
            self.transfer.wait_stream(torch.cuda.current_stream(self.device))
        self.closed = False
        self.next_index = 0
        self.head_copies = 0
        self.peak_buffer_bytes = 0
        self.initial_host_loads = manager.store.loads
        try:
            self._load(0)
        except BaseException:
            self.close()
            raise

    def _load(self, index):
        from contextlib import nullcontext

        bank = self.banks[index % 2]
        if bank["owner"] is not None:
            raise RuntimeError("Teacher head bank is still needed by backward")
        scope = torch.cuda.stream(self.transfer) if self.cuda else nullcontext()
        with scope:
            if self.cuda and bank["free"] is not None:
                self.transfer.wait_event(bank["free"])
            names = self.plans[index]
            protected = {bank["labels"].index(n) for n in names if n in bank["labels"]}
            for name in names:
                if name in bank["labels"]:
                    continue
                slot = next(i for i in range(self.slots) if i not in protected)
                protected.add(slot)
                spec = self.manager.store.specs[name]
                tensor = bank["tensors"][slot]
                if (
                    tensor is None
                    or tuple(tensor.shape) != spec.shape
                    or tensor.dtype != spec.dtype
                ):
                    if tensor is not None and self.cuda:
                        tensor.record_stream(self.transfer)
                    tensor = torch.empty(spec.shape, dtype=spec.dtype, device=self.device)
                    bank["tensors"][slot] = tensor
                tensor.copy_(self.manager.store.get(name), non_blocking=self.cuda)
                if self.cuda:
                    done = torch.cuda.Event()
                    done.record(self.transfer)
                    self.manager.store.mark_transfer(name, done)
                bank["labels"][slot] = name
                self.head_copies += 1
            self.peak_buffer_bytes = max(
                self.peak_buffer_bytes,
                sum(
                    tensor.numel() * tensor.element_size()
                    for b in self.banks
                    for tensor in b["tensors"]
                    if tensor is not None
                ),
            )
            if self.cuda:
                bank["ready"] = torch.cuda.Event()
                bank["ready"].record(self.transfer)
            bank["index"] = index

    def begin(self, index):
        if self.closed or index != self.next_index:
            raise RuntimeError("Teacher head microbatches must execute once in plan order")
        bank = self.banks[index % 2]
        if bank["index"] != index or bank["owner"] is not None:
            raise RuntimeError("Teacher head bank was not prepared")
        if self.cuda:
            stream = torch.cuda.current_stream(self.device)
            stream.wait_event(bank["ready"])
            for tensor in bank["tensors"]:
                if tensor is not None:
                    tensor.record_stream(stream)
        batch = TeacherHeadBatch(self, index)
        bank["owner"] = batch
        self.next_index += 1
        if index + 1 < len(self.plans):
            self._load(index + 1)
        return batch

    def finish(self):
        if self.next_index != len(self.plans) or any(
            b["owner"] is not None for b in self.banks
        ):
            raise RuntimeError("Teacher head step ended before every backward completed")

    def close(self):
        if self.closed:
            return
        if self.cuda:
            self.transfer.synchronize()
            torch.cuda.current_stream(self.device).synchronize()
        self.manager.last_step_stats = dict(
            head_copies=self.head_copies,
            peak_buffer_bytes=self.peak_buffer_bytes,
            host_loads=self.manager.store.loads - self.initial_host_loads,
            host_cache_bytes=self.manager.store.bytes,
            host_cache_budget=self.manager.store.budget,
        )
        logger.info("TEACHER_HEAD_PREFETCH %s", self.manager.last_step_stats)
        for bank in self.banks:
            bank["tensors"].clear()
            bank["owner"] = None
        self.closed = True
        self.manager.step = None

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        try:
            if kind is None:
                self.finish()
        finally:
            self.close()
