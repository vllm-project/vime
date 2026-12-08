# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the stock checksum route and VIME worker with CPU tensors."""

import asyncio
import json
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch
from vllm.entrypoints.rl.online import api_router

from vime.backends.vllm_utils.weight_checker import unpack_native_checksums, validate_checksums, validate_worker_ids


def test_native_route_reset_restore_and_replacement(monkeypatch):
    if os.environ["VIME_ACCELERATOR"] == "npu":
        from vime.backends.vllm_utils import ascend_weight_checker_worker as rank_module
        from vime.backends.vllm_utils.ascend_weight_checker_worker import AscendWeightCheckerWorker as Worker
    else:
        from vllm.v1.worker import gpu_worker as rank_module

        from vime.backends.vllm_utils.cuda_weight_checker_worker import CudaWeightCheckerWorker as Worker

    for name, rank in (("get_pp_group", 1), ("get_pcp_group", 2), ("get_tp_group", 3)):
        monkeypatch.setattr(rank_module, name, lambda rank=rank: SimpleNamespace(rank_in_group=rank))

    def worker(dp, model):
        instance = object.__new__(Worker)
        instance.parallel_config = SimpleNamespace(data_parallel_index=dp, data_parallel_rank=0)
        instance.model_runner = SimpleNamespace(get_model=lambda: model)
        return instance

    models = [torch.nn.Linear(2, 2, bias=False) for _ in range(2)]
    originals = [model.weight.detach().clone() for model in models]
    workers = [worker(dp, model) for dp, model in enumerate(models)]
    client = SimpleNamespace(
        compute_weight_checksums=AsyncMock(side_effect=lambda: [w.compute_weight_checksums() for w in workers]),
        collective_rpc=AsyncMock(side_effect=lambda method: [getattr(w, method)() for w in workers]),
    )
    monkeypatch.setattr(api_router, "engine_client", lambda request: client)

    def request(action):
        return json.loads(asyncio.run(api_router.weight_checker(None, action, None)).body)

    ranks = ["dp0:pp1:pcp2:tp3", "dp1:pp1:pcp2:tp3"]
    snapshot = unpack_native_checksums(request("checksum"))
    digests = validate_checksums(snapshot, ranks)
    ids = validate_worker_ids(snapshot, ranks)
    assert request("reset") == {"status": "reset"}
    assert all(not model.weight.count_nonzero() for model in models)
    cleared = unpack_native_checksums(request("checksum"))
    assert validate_worker_ids(cleared, ranks) == ids
    assert all(value != digests[name] for name, value in validate_checksums(cleared, ranks).items())
    with torch.no_grad():
        for model, saved in zip(models, originals, strict=True):
            model.weight.copy_(saved)
    assert unpack_native_checksums(request("checksum")) == snapshot
    workers[1] = worker(1, models[1])
    replaced = unpack_native_checksums(request("checksum"))
    assert validate_checksums(replaced, ranks) == digests
    new_ids = validate_worker_ids(replaced, ranks)
    assert new_ids[ranks[0]] == ids[ranks[0]]
    assert new_ids[ranks[1]] != ids[ranks[1]]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
