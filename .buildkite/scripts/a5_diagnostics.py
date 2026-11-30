"""Run an A5 smoke test with bounded waits and diagnostics from its own CI Pod."""

import argparse
import hashlib
import json
import os
import resource
import selectors
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def run_command(command, path, timeout=20):
    """Bound the diagnostic command and any subprocesses it starts."""
    with path.open("wb") as output:
        try:
            child = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as exc:
            output.write(f"{command[0]} unavailable: {exc}\n".encode())
            return
        try:
            child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            signal_group(child, signal.SIGKILL)
            child.wait()
            output.write(f"Diagnostic timed out after {timeout}s\n".encode())


def signal_group(process, sig):
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        pass


def snapshot_resources(root):
    paths = (
        "/proc/meminfo",
        "/proc/loadavg",
        "/proc/pressure/cpu",
        "/proc/pressure/memory",
        "/proc/pressure/io",
        "/sys/fs/cgroup/memory.current",
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory.events",
        "/sys/fs/cgroup/pids.current",
        "/sys/fs/cgroup/pids.max",
        "/sys/fs/cgroup/memory/memory.usage_in_bytes",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
        "/sys/fs/cgroup/memory/memory.failcnt",
    )
    with (root / "resources.log").open("a") as output:
        output.write(f"\ntime={time.time()}\n")
        for limit in ("RLIMIT_MEMLOCK", "RLIMIT_NOFILE", "RLIMIT_NPROC"):
            output.write(f"{limit}={resource.getrlimit(getattr(resource, limit))}\n")
        for path in paths:
            try:
                output.write(f"{path}\n{Path(path).read_text()[:16384]}\n")
            except OSError as exc:
                output.write(f"{path}: {exc}\n")


def python_processes(root):
    processes = []
    with (root / "processes.log").open("w") as output:
        for proc in sorted(Path("/proc").glob("[0-9]*")):
            try:
                command = (proc / "cmdline").read_bytes()
                name = (proc / "comm").read_text().strip()
                if b"python" not in command and not name.startswith("ray"):
                    continue
                pid = int(proc.name)
                if pid == os.getpid():
                    continue
                processes.append(pid)
                output.write(f"\nPID {pid}, comm={name}, wchan={(proc / 'wchan').read_text()}\n")
                for line in (proc / "status").read_text().splitlines():
                    if line.startswith(("State:", "PPid:", "Threads:", "VmRSS:", "VmLck:", "Cpus_allowed_list:")):
                        output.write(line + "\n")
            except OSError:
                continue
    return processes


def collect_diagnostics(root, reason):
    print(f"[A5 diagnostics] Collecting evidence: {reason}", flush=True)
    snapshot_resources(root)
    pids = python_processes(root)
    for path in root.glob("phase-*.json"):
        try:
            pid = json.loads(path.read_text())["pid"]
            if pid in pids:
                # Only hooked processes register this signal with faulthandler.
                os.kill(pid, signal.SIGUSR2)
        except (OSError, ValueError, KeyError):
            continue
    commands = {
        "ray-status": ["ray", "status"],
        "ray-actors": [
            "ray",
            "list",
            "actors",
            "--address=http://127.0.0.1:8265",
            "--format=json",
            "--timeout=10",
            "--limit=100",
        ],
        "ray-tasks": [
            "ray",
            "list",
            "tasks",
            "--address=http://127.0.0.1:8265",
            "--format=json",
            "--timeout=10",
            "--limit=100",
        ],
        "ray-placements": [
            "ray",
            "list",
            "placement-groups",
            "--address=http://127.0.0.1:8265",
            "--format=json",
            "--timeout=10",
        ],
        "npu-smi": ["npu-smi", "info"],
        "shared-memory": ["df", "-h", "/dev/shm"],
        "cache-filesystem": ["df", "-h", "/tmp", "/root/.cache/huggingface"],
        "cache-inodes": ["df", "-i", "/tmp", "/root/.cache/huggingface"],
    }
    if shutil.which("py-spy"):
        # Hooked workers already have Python traces. Attach to the newest workers,
        # including processes which have not reached the Ray setup hook yet.
        for pid in sorted(pids, reverse=True)[:12]:
            commands[f"native-stack-{pid}"] = ["py-spy", "dump", "--pid", str(pid), "--native"]
    else:
        (root / "native-stacks.log").write_text("py-spy is unavailable; see the worker faulthandler traces.\n")
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(run_command, command, root / f"{name}.log") for name, command in commands.items()]
        for future in futures:
            future.result()
    logs = Path("/tmp/ray/session_latest/logs")
    patterns = ("raylet.*", "gcs_server.out", "runtime_env_agent.*", "worker-*.err", "worker-*.out")
    for pattern in patterns:
        try:
            files = sorted(logs.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)[:12]
        except OSError:
            continue
        for path in files:
            try:
                with path.open("rb") as source:
                    source.seek(max(0, path.stat().st_size - 65536))
                    (root / f"ray-{path.name}").write_bytes(source.read(65536))
            except OSError:
                continue
    for pattern in ("phase-*.json", "traceback-*.log", "ray-status.log", "native-stack-*.log"):
        for path in sorted(root.glob(pattern)):
            print(f"[A5 diagnostics] {path.name}\n{path.read_text(errors='replace')[-12000:]}", flush=True)


def check_topology(root):
    path = Path("/etc/hccl_rootinfo.json")
    data = path.read_bytes()
    topology = Path(json.loads(data)["topo_file_path"])
    topo_data = topology.read_bytes()
    layers = sorted({edge["net_layer"] for edge in json.loads(topo_data)["edge_list"]})
    summary = {
        "rootinfo_sha256": hashlib.sha256(data).hexdigest(),
        "topology": str(topology),
        "topology_sha256": hashlib.sha256(topo_data).hexdigest(),
        "net_layers": layers,
    }
    (root / "topology.json").write_text(json.dumps(summary, indent=2))
    print(f"[A5 diagnostics] Node topology: {summary}", flush=True)


def watch(command, root, stall_timeout, total_timeout):
    started = last_progress = time.monotonic()
    last_report = started
    records = {}
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    reason = None
    exited_at = None
    try:
        with selectors.DefaultSelector() as selector, (root / "test.log").open("wb") as output:
            selector.register(process.stdout, selectors.EVENT_READ)
            while process.poll() is None or selector.get_map():
                for key, _ in selector.select(timeout=1):
                    chunk = os.read(key.fd, 65536)
                    if chunk:
                        output.write(chunk)
                        output.flush()
                        sys.stdout.buffer.write(chunk)
                        sys.stdout.buffer.flush()
                    else:
                        selector.unregister(key.fileobj)
                now = time.monotonic()
                for path in root.glob("phase-*.json"):
                    data = path.read_bytes()
                    if records.get(path.name) != data:
                        records[path.name] = data
                        last_progress = now
                if now - last_report >= 60:
                    print(
                        f"[A5 watchdog] elapsed={now - started:.0f}s, no phase progress={now - last_progress:.0f}s",
                        flush=True,
                    )
                    snapshot_resources(root)
                    last_report = now
                if process.poll() is None and (now - last_progress >= stall_timeout or now - started >= total_timeout):
                    reason = f"no phase progress for {now - last_progress:.0f}s; elapsed={now - started:.0f}s"
                    break
                if process.poll() is not None:
                    # Detached Ray processes may retain the pipe after the test exits.
                    exited_at = exited_at or now
                    if not selector.select(timeout=0) or now - exited_at >= 2:
                        break
        result = process.poll()
        snapshot_resources(root)
        if reason or result:
            collect_diagnostics(root, reason or f"test exited with status {result}")
        if reason:
            run_command(["ray", "stop", "--force"], root / "ray-stop.log", timeout=30)
            signal_group(process, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                signal_group(process, signal.SIGKILL)
                process.wait()
            return 124
        return 128 - result if result < 0 else result
    finally:
        signal_group(process, signal.SIGKILL)
        if process.poll() is None:
            process.wait()
        process.stdout.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="a5-diagnostics")
    parser.add_argument("--stall-timeout", type=float, default=600)
    parser.add_argument("--total-timeout", type=float, default=2700)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or min(args.stall_timeout, args.total_timeout) <= 0:
        parser.error("Provide a command and positive timeouts")
    root = Path(args.output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    os.environ.update(VIME_CI_DIAGNOSTICS_DIR=str(root), RAY_DEDUP_LOGS="0", PYTHONFAULTHANDLER="1")
    for key in ("no_proxy", "NO_PROXY"):
        os.environ[key] = os.environ.get(key, "") + ",127.0.0.1,localhost"
    environment = {
        key: os.environ.get(key)
        for key in ("ASCEND_RT_VISIBLE_DEVICES", "LD_PRELOAD", "LD_LIBRARY_PATH", "PYTHONPATH", "HCCL_CONNECT_TIMEOUT")
    }
    (root / "environment.json").write_text(json.dumps(environment, indent=2))
    snapshot_resources(root)
    check_topology(root)
    raise SystemExit(watch(command, root, args.stall_timeout, args.total_timeout))


if __name__ == "__main__":
    main()
