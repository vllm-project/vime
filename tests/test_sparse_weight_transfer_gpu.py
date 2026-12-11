"""Real sparse NCCL transfer: one sender and two TP-sharded receivers.

Run with three visible GPUs:
    python -m pytest tests/test_sparse_weight_transfer_gpu.py -s
"""

import os
import socket
import sys
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

# Spawned workers must import this checkout, even with another editable install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class _Shard(torch.nn.Module):
    def __init__(self, rank, device):
        super().__init__()
        self.rank = rank
        self.weight = torch.nn.Parameter(torch.zeros((2, 4), dtype=torch.bfloat16, device=device))

    def load_weights(self, weights):
        for name, tensor in weights:
            assert name == "weight"
            self.weight.data.copy_(tensor.chunk(2)[self.rank])
        return {"weight"}


class _PipeClient:
    """Only RPC control is replaced; engines and NCCL data transfer are real."""

    def __init__(self, connections):
        self.connections = connections

    def call(self, method, payload=None):
        for connection in self.connections:
            connection.send((method, payload))
        for connection in self.connections:
            assert connection.poll(90), f"Receiver timed out during {method}"
            assert connection.recv() == "ok"

    def init_weight_transfer_engine(self, payload):
        self.call("init", payload)

    def start_weight_update(self):
        self.call("start")

    def update_weights(self, payload):
        self.call("update", payload)

    def finish_weight_update(self):
        self.call("finish")


def _worker(rank, connections, port, rendezvous):
    os.environ["VIME_ACCELERATOR"] = "cuda"
    from vllm.config.weight_transfer import WeightTransferConfig
    from vllm.distributed.weight_transfer.factory import WeightTransferEngineFactory, WeightTransferTrainerFactory

    from vime.utils import accelerator

    accelerator.set_device(rank)
    expected = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
    if rank:
        connection = connections[rank - 1][1]
        model = _Shard(rank - 1, accelerator.device())
        config = SimpleNamespace(
            parallel_config=SimpleNamespace(data_parallel_index=0, world_size=2, rank=rank - 1),
            model_config=None,
        )
        engine = WeightTransferEngineFactory.create_engine(
            WeightTransferConfig(backend=accelerator.weight_transfer_backend("sparse")),
            config,
            accelerator.device(),
            model,
        )
        rounds = 0
        try:
            while True:
                assert connection.poll(90), "Sender timed out"
                method, payload = connection.recv()
                if method == "init":
                    engine.init_transfer_engine(engine.parse_init_info(payload))
                elif method == "start":
                    engine.start_weight_update()
                elif method == "update":
                    engine.receive_weights(engine.parse_update_info(payload))
                elif method == "finish":
                    engine.finish_weight_update()
                    if rounds:
                        expected.view(-1)[[1, 10]] = torch.tensor([0.0, -7.0], dtype=torch.bfloat16)
                    assert torch.equal(model.weight.cpu(), expected.chunk(2)[rank - 1])
                    rounds += 1
                elif method == "stop":
                    assert rounds == 3  # seed, delta, empty update
                    connection.send("ok")
                    break
                else:
                    raise AssertionError(method)
                connection.send("ok")
        finally:
            engine.shutdown()
        return

    from vime.backends.megatron_utils.update_weight.update_weight_from_sparse import (
        SparseWeightPatch,
        UpdateWeightFromSparse,
    )
    from vime.utils.distributed_utils import init_gloo_group

    dist.init_process_group("gloo", init_method=rendezvous, rank=0, world_size=1, timeout=timedelta(seconds=90))
    init_gloo_group()
    client = _PipeClient([pair[0] for pair in connections])
    trainer = None
    try:
        trainer = WeightTransferTrainerFactory.trainer_init(
            accelerator.weight_transfer_init_info(
                "sparse",
                master_address="127.0.0.1",
                master_port=port,
                world_size=3,
                rank=0,
            ),
            client=client,
        )
        updater = UpdateWeightFromSparse.__new__(UpdateWeightFromSparse)
        updater.args = SimpleNamespace(update_weight_buffer_size=24)
        updater._trainer = trainer
        updater._payload_started = False
        updater._iterator = SimpleNamespace(get_hf_weight_chunks=lambda: iter([[("weight", expected.cuda())]]))
        client.start_weight_update()
        updater._send_seed()  # bounded production seed + validation + native broadcast
        client.finish_weight_update()
        client.start_weight_update()
        updater._publish_flush(
            [
                SparseWeightPatch(
                    "weight",
                    torch.tensor([1, 10], dtype=torch.int32),
                    torch.tensor([0.0, -7.0], dtype=torch.bfloat16),
                    (4, 4),
                )
            ]
        )
        client.finish_weight_update()
        client.start_weight_update()
        updater._publish_flush([])
        client.finish_weight_update()
        client.call("stop")
    finally:
        if trainer is not None:
            trainer.shutdown()
        dist.destroy_process_group()


@pytest.mark.integration
def test_sparse_nccl_seed_delta_and_empty_update(tmp_path):
    if not torch.cuda.is_available() or torch.cuda.device_count() < 3:
        pytest.skip("Requires three visible GPUs")
    pytest.importorskip("vllm.distributed.weight_transfer.sparse_nccl_engine")
    context = mp.get_context("spawn")
    connections = [context.Pipe() for _ in range(2)]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    processes = mp.spawn(
        _worker,
        args=(connections, port, f"file://{tmp_path / 'trainer'}"),
        nprocs=3,
        join=False,
    )
    deadline = time.monotonic() + 240
    try:
        while not processes.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail("Sparse NCCL transfer timed out")
    finally:
        for process in processes.processes:
            if process.is_alive():
                process.terminate()
        for process in processes.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
        for pair in connections:
            for connection in pair:
                connection.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
