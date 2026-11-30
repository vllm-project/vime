"""Opt-in phase records and worker tracebacks for the A5 CI investigation."""

import atexit
import faulthandler
import json
import os
import signal
import time
from contextlib import contextmanager
from pathlib import Path

_trace_file = None
_trace_pid = None


def setup_worker():
    """Run as a Ray worker setup hook, before importing its actor implementation."""
    global _trace_file, _trace_pid
    directory = os.environ.get("VIME_CI_DIAGNOSTICS_DIR")
    if not directory or _trace_pid == os.getpid():
        return
    _trace_pid = os.getpid()
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    _trace_file = (root / f"traceback-{_trace_pid}.log").open("a", buffering=1)
    selected = {
        key: os.environ.get(key)
        for key in ("ASCEND_RT_VISIBLE_DEVICES", "LD_PRELOAD", "PYTHONPATH", "HCCL_CONNECT_TIMEOUT")
    }
    _trace_file.write(f"pid={_trace_pid} environment={json.dumps(selected)}\n")
    faulthandler.enable(file=_trace_file)
    faulthandler.register(signal.SIGUSR2, file=_trace_file, all_threads=True)
    faulthandler.dump_traceback_later(120, repeat=True, file=_trace_file)
    atexit.register(faulthandler.cancel_dump_traceback_later)
    record_phase("Python worker setup", "ready")


def record_phase(name, state):
    directory = os.environ.get("VIME_CI_DIAGNOSTICS_DIR")
    if not directory:
        return
    pid = os.getpid()
    record = {"pid": pid, "phase": name, "state": state, "time": time.time()}
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    # Each process owns its file. Atomic replacement keeps the watchdog's reads complete.
    temporary = root / f"phase-{pid}.tmp"
    temporary.write_text(json.dumps(record))
    temporary.replace(root / f"phase-{pid}.json")
    print(f"[A5 phase pid={pid}] {state}: {name}", flush=True)


@contextmanager
def phase(name):
    if not os.environ.get("VIME_CI_DIAGNOSTICS_DIR"):
        yield
        return
    setup_worker()
    started = time.monotonic()
    record_phase(name, "begin")
    try:
        yield
    except BaseException:
        record_phase(name, "failed")
        raise
    else:
        record_phase(name, f"complete ({time.monotonic() - started:.1f}s)")


def check_collectives(device, label):
    """Check real process-group operations on both training and rollout devices."""
    import torch
    import torch.distributed as dist

    rank, size = dist.get_rank(), dist.get_world_size()
    for dtype, count in ((torch.float32, 1), (torch.float32, 262144), (torch.bfloat16, 1), (torch.bfloat16, 524288)):
        value = torch.full((count,), rank + 1, dtype=dtype, device=device)
        with phase(f"{label} rank={rank} all_reduce dtype={dtype} elements={count}"):
            dist.all_reduce(value)
            expected = size * (size + 1) / 2
            if not torch.all(value == expected).item():
                raise RuntimeError(f"{label} rank={rank}: all_reduce expected {expected}")
        with phase(f"{label} rank={rank} broadcast dtype={dtype} elements={count}"):
            value.fill_(rank + 1)
            dist.broadcast(value, src=0)
            if not torch.all(value == 1).item():
                raise RuntimeError(f"{label} rank={rank}: broadcast expected 1")
        with phase(f"{label} rank={rank} all_gather dtype={dtype} elements={count}"):
            value.fill_(rank + 1)
            gathered = [torch.empty_like(value) for _ in range(size)]
            dist.all_gather(gathered, value)
            if not all(torch.all(part == index + 1).item() for index, part in enumerate(gathered)):
                raise RuntimeError(f"{label} rank={rank}: all_gather rank order or values differ")
    print(f"[A5 collectives] {label} rank={rank} passed FP32/BF16 scalar and 1 MiB checks", flush=True)
