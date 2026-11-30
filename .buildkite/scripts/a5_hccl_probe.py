"""Temporary CI probe for Buildkite #752. Remove together with its launcher hook and A5 case flag."""

import ctypes
import hashlib
import json
import os
import re
import socket
import subprocess
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

WORLD_SIZE = 4


def read_card_ids() -> dict[int, str]:
    """Map CANN physical chip IDs to the NPU card IDs reported by npu-smi."""
    try:
        output = subprocess.check_output(["npu-smi", "info", "-m"], text=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"[A5 HCCL] npu-smi mapping unavailable: {exc}", flush=True)
        return {}

    print(f"[A5 HCCL] npu-smi info -m\n{output}", flush=True)
    cards = {}
    columns = []
    for line in output.splitlines():
        if "Chip Phy-ID" in line and "NPU ID" in line:
            columns = re.split(r"\s{2,}|\t", line.strip())
        elif columns:
            row = dict(zip(columns, line.split(), strict=False))
            if row.get("Chip Phy-ID", "").isdigit() and row.get("NPU ID", "").isdigit():
                cards[int(row["Chip Phy-ID"])] = row["NPU ID"]
    return cards


def physical_chip_id(device: int) -> int:
    # The runtime applies both ASCEND_RT_VISIBLE_DEVICES and container device remapping.
    lookup = ctypes.CDLL("libascendcl.so").aclrtGetPhyDevIdByUserDevId
    lookup.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_int32)]
    lookup.restype = ctypes.c_int
    physical = ctypes.c_int32()
    status = lookup(device, ctypes.byref(physical))
    if status:
        raise RuntimeError(f"aclrtGetPhyDevIdByUserDevId({device}) returned {status}")
    return physical.value


def topology_summary(chip: int) -> str:
    # Follow HCOMM 9.2.1 GetTopoFilePath: rootinfo if readable, otherwise the driver lookup.
    rootinfo = Path("/etc/hccl_rootinfo.json")
    try:
        root_data = rootinfo.read_bytes()
    except (FileNotFoundError, PermissionError):
        lookup = ctypes.CDLL("libtopoaddrinfo.so").TopoAddrInfoGetTopoFilePath
        lookup.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char), ctypes.c_size_t]
        lookup.restype = ctypes.c_int
        buf = ctypes.create_string_buffer(1024)
        status = lookup(chip, buf, len(buf))
        if status:
            raise RuntimeError(f"TopoAddrInfoGetTopoFilePath({chip}) returned {status}") from None
        path = Path(os.fsdecode(buf.value))
        source = "driver lookup"
    else:
        path = Path(json.loads(root_data)["topo_file_path"])
        source = f"{rootinfo} sha256={hashlib.sha256(root_data).hexdigest()}"
    data = path.read_bytes()
    layers = sorted({edge["net_layer"] for edge in json.loads(data)["edge_list"]})
    return f"source={source} topology={path} sha256={hashlib.sha256(data).hexdigest()} net_layers={layers}"


def probe_rank(rank: int, rendezvous: str, cards: dict[int, str]) -> None:
    import torch
    import torch.distributed as dist
    import torch_npu

    prefix = f"[A5 HCCL rank={rank} pid={os.getpid()}]"
    torch_npu.npu.set_device(rank)
    device = torch_npu.npu.current_device()
    expected_chips = os.environ.get("VIME_CI_A5_EXPECTED_CHIPS")
    try:
        chip = physical_chip_id(device)
    except (AttributeError, OSError, RuntimeError) as exc:
        if expected_chips:
            raise
        print(f"{prefix} physical mapping unavailable: {exc}", flush=True)
    else:
        print(f"{prefix} local_device={device} physical_chip={chip} npu_card={cards.get(chip, 'unknown')}", flush=True)
        if expected_chips and str(chip) != expected_chips.split(",")[rank]:
            raise RuntimeError(f"{prefix} physical chip {chip} differs from the #754 assignment {expected_chips}")
        try:
            print(f"{prefix} {topology_summary(chip)}", flush=True)
        except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
            print(f"{prefix} topology lookup unavailable: {exc}", flush=True)
    dist.init_process_group(
        "hccl", init_method=rendezvous, world_size=WORLD_SIZE, rank=rank, timeout=timedelta(seconds=90)
    )
    value = torch.tensor([rank + 1], dtype=torch.float32, device=f"npu:{device}")
    print(f"{prefix} entering all_reduce", flush=True)
    dist.all_reduce(value)
    result = value.item()
    print(f"{prefix} all_reduce sum={result} expected=10", flush=True)
    if result != 10:
        raise RuntimeError(f"{prefix} incorrect all_reduce result: {result}")
    if os.environ.get("VIME_CI_DIAGNOSTICS_DIR"):
        from vime.utils.ci_diagnostics import check_collectives

        check_collectives(f"npu:{device}", "rollout")
    dist.destroy_process_group()


if __name__ == "__main__":
    mask = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    devices = mask.split(",")
    print(f"[A5 HCCL] host={socket.gethostname()} rollout ASCEND_RT_VISIBLE_DEVICES={mask}", flush=True)
    if len(devices) != WORLD_SIZE or len(set(devices)) != WORLD_SIZE or not all(d.isdigit() for d in devices):
        raise ValueError(f"Expected four distinct rollout device IDs, got {mask!r}")
    os.environ.update(
        ASCEND_SLOG_PRINT_TO_STDOUT="1", ASCEND_MODULE_LOG_LEVEL="HCCL=1:HCCP=1", HCCL_ENTRY_LOG_ENABLE="1"
    )

    import torch.multiprocessing as mp

    with TemporaryDirectory(prefix="vime-a5-hccl-") as tmp:
        mp.spawn(probe_rank, args=((Path(tmp) / "store").as_uri(), read_card_ids()), nprocs=WORLD_SIZE)
    print("[A5 HCCL] All four ranks passed and exited. Starting vLLM.", flush=True)
