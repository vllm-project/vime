"""Exercise CI timeout handling without NPU hardware or stopping a real Ray head."""

import json
import runpy
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

from vime.utils.ci_diagnostics import check_collectives, phase
from vime.utils.external_utils.launch import PLATFORMS, launch_commands

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def watchdog(tmp_path, monkeypatch):
    import types

    module = types.ModuleType("a5_watchdog_test")
    exec(
        compile((REPO_ROOT / ".buildkite/scripts/a5_diagnostics.py").read_text(), "a5_diagnostics.py", "exec"),
        module.__dict__,
    )
    monkeypatch.setenv("VIME_CI_DIAGNOSTICS_DIR", str(tmp_path))
    monkeypatch.setattr(module, "collect_diagnostics", Mock())
    monkeypatch.setattr(module, "run_command", Mock())
    return module


def test_idle_output_does_not_hide_a_stalled_actor(watchdog, tmp_path):
    command = [
        sys.executable,
        "-u",
        "-c",
        "import time\nwhile True:\n print('Engine idle', flush=True)\n time.sleep(.05)",
    ]
    started = time.monotonic()
    assert watchdog.watch(command, tmp_path, stall_timeout=0.3, total_timeout=5) == 124
    assert time.monotonic() - started < 4
    watchdog.collect_diagnostics.assert_called_once()
    assert watchdog.run_command.call_args.args[0] == ["ray", "stop", "--force"]
    assert "Engine idle" in (tmp_path / "test.log").read_text()


def test_phase_progress_extends_the_wait(watchdog, tmp_path):
    code = """
import time
from vime.utils.ci_diagnostics import phase
for index in range(6):
    with phase(f'step {index}'):
        time.sleep(.15)
"""
    assert watchdog.watch([sys.executable, "-u", "-c", code], tmp_path, stall_timeout=0.5, total_timeout=5) == 0
    watchdog.collect_diagnostics.assert_not_called()


@pytest.mark.parametrize(
    ("code", "result", "raw_status"),
    [("raise SystemExit(7)", 7, 7), ("import os, signal; os.kill(os.getpid(), signal.SIGTERM)", 143, -15)],
)
def test_test_failure_keeps_its_exit_status(watchdog, tmp_path, code, result, raw_status):
    assert watchdog.watch([sys.executable, "-c", code], tmp_path, 5, 10) == result
    watchdog.collect_diagnostics.assert_called_once_with(tmp_path, f"test exited with status {raw_status}")


def test_total_timeout_bounds_continuous_progress(watchdog, tmp_path):
    code = """
import time
from vime.utils.ci_diagnostics import phase
while True:
    with phase('progress'):
        time.sleep(.05)
"""
    assert watchdog.watch([sys.executable, "-u", "-c", code], tmp_path, 5, 0.5) == 124
    watchdog.collect_diagnostics.assert_called_once()


def test_diagnostic_subprocess_timeout_kills_its_process_group(tmp_path):
    functions = runpy.run_path(str(REPO_ROOT / ".buildkite/scripts/a5_diagnostics.py"))
    output = tmp_path / "command.log"
    started = time.monotonic()
    functions["run_command"]([sys.executable, "-c", "import time; time.sleep(30)"], output, timeout=0.1)
    assert time.monotonic() - started < 3
    assert "timed out" in output.read_text()


def test_hooked_worker_can_dump_its_stack_without_ptrace(monkeypatch, tmp_path):
    monkeypatch.setenv("VIME_CI_DIAGNOSTICS_DIR", str(tmp_path))
    command = [
        sys.executable,
        "-u",
        "-c",
        "from vime.utils.ci_diagnostics import phase\nimport time\nwith phase('waiting'):\n time.sleep(30)",
    ]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        state = tmp_path / f"phase-{process.pid}.json"
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if state.exists() and json.loads(state.read_text())["phase"] == "waiting":
                break
            time.sleep(0.01)
        assert state.exists() and json.loads(state.read_text())["phase"] == "waiting"
        process.send_signal(signal.SIGUSR2)
        trace = tmp_path / f"traceback-{process.pid}.log"
        deadline = time.monotonic() + 3
        while "<string>" not in trace.read_text() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert "<string>" in trace.read_text()
        assert process.poll() is None
    finally:
        process.kill()
        process.communicate(timeout=3)


def test_disabled_diagnostics_do_not_record_or_change_launch(monkeypatch, tmp_path):
    monkeypatch.delenv("VIME_CI_DIAGNOSTICS_DIR", raising=False)
    with phase("disabled"):
        pass
    command = launch_commands(PLATFORMS["npu"], "", 8, None, str(REPO_ROOT))[-1]
    runtime = json.loads(
        next(arg.split("=", 1)[1] for arg in shlex.split(command) if arg.startswith("--runtime-env-json="))
    )
    assert "worker_process_setup_hook" not in runtime
    assert not list(tmp_path.iterdir())


def test_ray_workers_receive_the_diagnostic_hook(monkeypatch, tmp_path):
    monkeypatch.setenv("VIME_CI_DIAGNOSTICS_DIR", str(tmp_path))
    commands = launch_commands(PLATFORMS["npu"], "", 8, None, str(REPO_ROOT))
    runtime = json.loads(
        next(arg.split("=", 1)[1] for arg in shlex.split(commands[-1]) if arg.startswith("--runtime-env-json="))
    )
    assert runtime["worker_process_setup_hook"] == "vime.utils.ci_diagnostics.setup_worker"
    assert runtime["env_vars"]["VIME_CI_DIAGNOSTICS_DIR"] == str(tmp_path)
    assert "VIME_CI_DIAGNOSTICS_DIR" in commands[0]


def _run_collective_rank(rank, rendezvous):
    from datetime import timedelta

    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=20))
    try:
        check_collectives("cpu", "CPU regression")
    finally:
        dist.destroy_process_group()


def test_collective_value_checks_on_two_cpu_ranks(monkeypatch, tmp_path):
    import torch.multiprocessing as mp

    monkeypatch.delenv("VIME_CI_DIAGNOSTICS_DIR", raising=False)
    mp.spawn(_run_collective_rank, args=((tmp_path / "store").as_uri(),), nprocs=2)
