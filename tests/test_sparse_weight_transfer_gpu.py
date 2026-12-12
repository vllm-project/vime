"""Real sparse NCCL transfer: one sender and two TP-sharded receivers.

Run with three visible GPUs:
    python -m pytest tests/test_sparse_weight_transfer_gpu.py -s
"""

import os
import sys
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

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


class _PipeEngine:
    """Stand in for a Ray actor with two real vLLM worker processes."""

    def __init__(self, connections):
        self.connections = connections
        self.init_weight_transfer_engine = SimpleNamespace(remote=lambda data: self.call("init", data["init_info"]))
        self.start_weight_update = SimpleNamespace(remote=lambda: self.call("start"))
        self.update_weights = SimpleNamespace(remote=lambda data: self.call("update", data))
        self.finish_weight_update = SimpleNamespace(remote=lambda weight_version: self.call("finish", weight_version))
        self.pause_generation = self.flush_cache = self.continue_generation = SimpleNamespace(remote=lambda: None)

    def call(self, method, payload=None):
        for connection in self.connections:
            connection.send((method, payload))
        for connection in self.connections:
            assert connection.poll(90), f"Receiver timed out during {method}"
            assert connection.recv() == "ok"


def _worker(rank, connections, rendezvous):
    os.environ["VIME_ACCELERATOR"] = "cuda"
    from vllm.config.weight_transfer import WeightTransferConfig
    from vllm.distributed.weight_transfer.factory import WeightTransferEngineFactory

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
        elements = 0
        try:
            while True:
                assert connection.poll(90), "Sender timed out"
                method, payload = connection.recv()
                if method == "init":
                    engine.init_transfer_engine(engine.parse_init_info(payload))
                elif method == "start":
                    engine.start_weight_update()
                elif method == "update":
                    update = engine.parse_update_info(payload)
                    elements += sum(update.num_updates_list)
                    engine.receive_weights(update)
                elif method == "finish":
                    engine.finish_weight_update()
                    assert payload == str(rounds + 1)
                    assert elements == [16, 2, 0][rounds]
                    elements = 0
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

    from vime.backends.megatron_utils.delta_sync.megatron_delta_export import McoreParamExport
    from vime.backends.megatron_utils.update_weight import create_weight_updater
    from vime.backends.megatron_utils.update_weight import update_weight_from_sparse as sparse
    from vime.utils.distributed_utils import init_gloo_group

    dist.init_process_group("gloo", init_method=rendezvous, rank=0, world_size=1, timeout=timedelta(seconds=90))
    init_gloo_group()
    engine = _PipeEngine([pair[0] for pair in connections])
    args = SimpleNamespace(
        update_weight_mode="delta",
        update_weight_transport="sparse",
        update_weight_buffer_size=24,
        update_weight_delta_batch_diff=1,
        update_weight_delta_batch_gather=1,
        colocate=False,
        offload_train=False,
    )
    # The trainer owns one unsharded tensor. The identity mapping isolates the
    # updater and native transport from Megatron's model layout conversion.
    weight = expected.cuda()
    exporter = SimpleNamespace(get_hf_weight_chunks=lambda: iter([[("weight", weight)]]))
    probe = SimpleNamespace(megatron_to_hf=lambda tensor: {"weight": tensor})
    index = [McoreParamExport("weight", weight, probe, slots=[("weight", (4, 4))])]
    try:
        with (
            patch.object(sparse, "SparseHFExporter", return_value=exporter),
            patch.object(sparse, "build_export_index", return_value=index),
            patch.object(sparse.ray, "get", lambda refs: refs),
            patch.object(sparse.ray._private.services, "get_node_ip_address", lambda: "127.0.0.1"),
        ):
            updater = create_weight_updater(args, [], lambda: {}, model_name="test", quantization_config=None)
            try:
                updater.connect_rollout_engines([engine], None, engine_gpu_counts=[2])
                updater.update_weights()
                weight.view(-1)[1] = 0
                weight.view(-1)[10] = -7
                updater.update_weights()
                updater.update_weights()
                engine.call("stop")
            finally:
                updater.disconnect_rollout_engines()
    finally:
        dist.destroy_process_group()


@pytest.mark.integration
def test_sparse_nccl_seed_delta_and_empty_update(tmp_path):
    if not torch.cuda.is_available() or torch.cuda.device_count() < 3:
        pytest.skip("Requires three visible GPUs")
    pytest.importorskip("vllm.distributed.weight_transfer.sparse_nccl_engine")
    context = mp.get_context("spawn")
    connections = [context.Pipe() for _ in range(2)]
    processes = mp.spawn(
        _worker,
        args=(connections, f"file://{tmp_path / 'trainer'}"),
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
