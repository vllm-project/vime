"""End-to-end tests for AuxOutput-backed teacher hidden states, CRC32/alignment, and dedup."""

from __future__ import annotations

import threading
from collections.abc import Sequence

import numpy as np
import pytest
import torch

from vime.backends.megatron_utils.teacher_hidden import (
    HiddenStateRequest,
    TeacherHiddenPrefetch,
)
from vime.utils import hidden_states as hs_mod
from vime.utils.hidden_states import (
    decode_aux_hidden_states,
    resolve_hidden_states_tensor,
    resolve_hidden_states_with_stats,
)


class InMemoryAuxStore:
    """Thread-safe in-memory `AuxObjectStore` counting reads for deduplication assertions."""

    _instances: dict[str, InMemoryAuxStore] = {}
    _lock = threading.Lock()

    def __init__(self) -> None:
        self.data: dict[str, bytes] = {}
        self.get_counts: dict[str, int] = {}

    @classmethod
    def create(cls, bucket: str = "default") -> InMemoryAuxStore:
        with cls._lock:
            store = cls._instances.get(bucket)
            if store is None:
                store = cls()
                cls._instances[bucket] = store
            return store

    def put_batch(self, keys: Sequence[str], values: Sequence[bytes]) -> None:
        for key, val in zip(keys, values, strict=True):
            self.data.setdefault(key, val)

    def get(self, key: str) -> bytes | None:
        self.get_counts[key] = self.get_counts.get(key, 0) + 1
        return self.data.get(key)

    def remove_prefix(self, prefix: str) -> None:
        for key in [k for k in self.data if k.startswith(prefix)]:
            del self.data[key]

    def remove(self, keys: Sequence[str]) -> None:
        for key in keys:
            self.data.pop(key, None)

    def close(self) -> None:
        pass


STORE_QUALNAME = f"{__name__}.InMemoryAuxStore"


def _write_bf16_span(
    writer, key: str, start: int, hidden_bf16: torch.Tensor, tokens: list[int]
) -> None:
    writer.put(
        [
            (
                key,
                {
                    "hidden_states": hidden_bf16.view(torch.int16).numpy(),
                    "token_ids": np.asarray(tokens, dtype=np.int32),
                },
                {"start": str(start), "hidden_states_dtype": "bfloat16"},
            )
        ]
    )


def test_aux_hidden_states_bf16_roundtrip_splice_and_microbatch_dedup():
    from vllm.distributed.aux_output_connector.object_store import AuxObjectWriter

    hs_mod._PROCESS_STORES.clear()
    InMemoryAuxStore._instances.clear()
    store = InMemoryAuxStore.create(bucket="dedup")
    writer = AuxObjectWriter(store, timeout_s=10.0)
    try:
        # Two sibling samples share a 20-token prompt (block 0: [0,16), block 1: [16,32) partially shared?
        # Even simpler: prompt_len = 20 -> S = 19, block 1 [16, 32) is shared when first 32 tokens match,
        # or prompt_len = 16 -> S = 15 so block 0 [0, 16) holds S = 15 for BOTH siblings!)
        prompt_tokens = list(range(100, 116))  # length 16 -> start_pos = 15 inside block 0!
        resp_a = [201, 202, 203, 204, 999]  # response_length = 5, request_tokens len = 20 -> [0, 20)
        resp_b = [301, 302, 303, 304, 888]  # response_length = 5, request_tokens len = 20 -> [0, 20)
        tokens_a = prompt_tokens + resp_a
        tokens_b = prompt_tokens + resp_b

        block0_h = torch.randn(16, 8, dtype=torch.bfloat16)
        tail_a_h = torch.randn(4, 8, dtype=torch.bfloat16)
        tail_b_h = torch.randn(4, 8, dtype=torch.bfloat16)

        _write_bf16_span(writer, "opd-t1/r0-g0/blk0", 0, block0_h, prompt_tokens)
        _write_bf16_span(writer, "opd-t1/r0-g0/tail-a", 16, tail_a_h, resp_a[:-1])
        _write_bf16_span(writer, "opd-t1/r0-g0/tail-b", 16, tail_b_h, resp_b[:-1])
    finally:
        writer.close()

    # Raw aux_objects starts at 0 even though start_pos = 15 (prompt_len - 1)
    payload_a = decode_aux_hidden_states(
        [["opd-t1/r0-g0/blk0", 0, 16], ["opd-t1/r0-g0/tail-a", 16, 20]],
        tokens=tokens_a,
        prompt_len=16,
        response_length=5,
        hidden_size=8,
        dtype="bfloat16",
        object_store=STORE_QUALNAME,
        object_store_extra_config={"bucket": "dedup"},
    )
    payload_b = decode_aux_hidden_states(
        [["opd-t1/r0-g0/blk0", 0, 16], ["opd-t1/r0-g0/tail-b", 16, 20]],
        tokens=tokens_b,
        prompt_len=16,
        response_length=5,
        hidden_size=8,
        dtype="bfloat16",
        object_store=STORE_QUALNAME,
        object_store_extra_config={"bucket": "dedup"},
    )
    assert payload_a["aux_objects"] == [
        ("opd-t1/r0-g0/blk0", 15, 16),
        ("opd-t1/r0-g0/tail-a", 16, 20),
    ]

    store.get_counts.clear()
    with TeacherHiddenPrefetch(
        [
            [
                HiddenStateRequest(payload_a, 5, ((0, 5),)),
                HiddenStateRequest(payload_b, 5, ((0, 5),)),
            ]
        ],
        "cpu",
    ) as step:
        out_a, out_b = step.begin(0)
        assert out_a.dtype == torch.bfloat16
        torch.testing.assert_close(out_a, torch.cat([block0_h[15:16], tail_a_h], dim=0))
        torch.testing.assert_close(out_b, torch.cat([block0_h[15:16], tail_b_h], dim=0))

    # Shared prompt block blk0 must be fetched ONCE across both sibling samples in the microbatch!
    assert store.get_counts["opd-t1/r0-g0/blk0"] == 1
    assert store.get_counts["opd-t1/r0-g0/tail-a"] == 1
    assert store.get_counts["opd-t1/r0-g0/tail-b"] == 1


def test_aux_hidden_states_detects_token_misalignment_and_crc_corruption():
    from vllm.distributed.aux_output_connector.object_store import (
        AuxObjectCorrupted,
        AuxObjectWriter,
        AuxRowsMisaligned,
    )

    hs_mod._PROCESS_STORES.clear()
    InMemoryAuxStore._instances.clear()
    store = InMemoryAuxStore.create(bucket="corrupt")
    writer = AuxObjectWriter(store, timeout_s=10.0)
    try:
        h = torch.randn(4, 4, dtype=torch.bfloat16)
        _write_bf16_span(writer, "opd-t1/r0-g1/tail", 2, h, [11, 12, 13, 14])
    finally:
        writer.close()

    # Wrong expected token ID triggers AuxRowsMisaligned
    bad_tokens_payload = decode_aux_hidden_states(
        [["opd-t1/r0-g1/tail", 2, 6]],
        tokens=[1, 2, 11, 999, 13, 14, 15],
        prompt_len=3,
        response_length=4,
        hidden_size=4,
        dtype="bfloat16",
        object_store=STORE_QUALNAME,
        object_store_extra_config={"bucket": "corrupt"},
    )
    with pytest.raises(AuxRowsMisaligned):
        resolve_hidden_states_tensor(bad_tokens_payload)

    # Flipping a byte in the stored safetensors payload triggers AuxObjectCorrupted (CRC32)
    valid_payload = decode_aux_hidden_states(
        [["opd-t1/r0-g1/tail", 2, 6]],
        tokens=[1, 2, 11, 12, 13, 14, 15],
        prompt_len=3,
        response_length=4,
        hidden_size=4,
        dtype="bfloat16",
        object_store=STORE_QUALNAME,
        object_store_extra_config={"bucket": "corrupt"},
    )
    raw = bytearray(store.data["opd-t1/r0-g1/tail"])
    raw[-1] ^= 0xFF
    store.data["opd-t1/r0-g1/tail"] = bytes(raw)
    with pytest.raises(AuxObjectCorrupted):
        resolve_hidden_states_with_stats(valid_payload)


def test_aux_hidden_states_cp_selective_block_fetch():
    from vllm.distributed.aux_output_connector.object_store import AuxObjectWriter

    hs_mod._PROCESS_STORES.clear()
    InMemoryAuxStore._instances.clear()
    store = InMemoryAuxStore.create(bucket="cp_select")
    writer = AuxObjectWriter(store, timeout_s=10.0)
    try:
        # 8 blocks of 4 tokens each = 32 tokens (prompt_len=1 -> response_length=32 across [0, 32))
        blocks = [torch.randn(4, 6, dtype=torch.bfloat16) for _ in range(8)]
        all_tokens = list(range(500, 533))
        for idx, blk in enumerate(blocks):
            _write_bf16_span(
                writer,
                f"opd-t1/r0-g2/b{idx}",
                idx * 4,
                blk,
                all_tokens[idx * 4 : (idx + 1) * 4],
            )
    finally:
        writer.close()

    raw_spans = [[f"opd-t1/r0-g2/b{idx}", idx * 4, (idx + 1) * 4] for idx in range(8)]
    payload = decode_aux_hidden_states(
        raw_spans,
        tokens=all_tokens,
        prompt_len=1,
        response_length=32,
        hidden_size=6,
        dtype="bfloat16",
        object_store=STORE_QUALNAME,
        object_store_extra_config={"bucket": "cp_select"},
    )

    store.get_counts.clear()
    # Simulate CP=4 rank 0 ring-attention stripes: [0, 4) and [28, 32) -> ONLY b0 and b7 should be fetched!
    with TeacherHiddenPrefetch(
        [[HiddenStateRequest(payload, 32, ((0, 4), (28, 32)))]],
        "cpu",
    ) as step:
        out = step.begin(0)[0]
        torch.testing.assert_close(out, torch.cat([blocks[0], blocks[7]], dim=0))

    assert set(store.get_counts.keys()) == {"opd-t1/r0-g2/b0", "opd-t1/r0-g2/b7"}
    assert store.get_counts["opd-t1/r0-g2/b0"] == 1
    assert store.get_counts["opd-t1/r0-g2/b7"] == 1


def test_teacher_prefetch_step_pp_last_stage_gating(monkeypatch):
    """Non-last PP stages must skip both TeacherHeadManager and TeacherHiddenPrefetch."""
    import sys
    import types

    from vime.backends.megatron_utils.teacher_head_step import teacher_prefetch_step

    fake_mpu = types.SimpleNamespace(is_pipeline_last_stage=lambda ignore_virtual=True: False)
    fake_megatron_core = types.ModuleType("megatron.core")
    fake_megatron_core.mpu = fake_mpu  # type: ignore[attr-defined]
    fake_megatron = types.ModuleType("megatron")
    fake_megatron.core = fake_megatron_core  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "megatron", fake_megatron)
    monkeypatch.setitem(sys.modules, "megatron.core", fake_megatron_core)

    args = types.SimpleNamespace(
        distillation=types.SimpleNamespace(
            head={"prefetch": True, "max_teachers_per_microbatch": 1},
            hidden_prefetch=True,
        )
    )
    # Passing None for model & data_iterator proves neither is touched on non-last PP stages.
    with teacher_prefetch_step(args, None, None, num_microbatches=2) as (head_step, hidden_step):
        assert head_step is None
        assert hidden_step is None


def test_allgather_cp_response_ranges_cover_every_response_token_disjointly(monkeypatch):
    """DSA --allgather-cp response ranges must partition every sample's response across CP ranks."""
    import sys
    import types

    cp_size = 4
    tp_size = 1
    state = {"cp_rank": 0}
    fake_mpu = types.SimpleNamespace(
        get_context_parallel_world_size=lambda: cp_size,
        get_context_parallel_rank=lambda: state["cp_rank"],
        get_tensor_model_parallel_world_size=lambda: tp_size,
    )
    fake_megatron_core = types.ModuleType("megatron.core")
    fake_megatron_core.mpu = fake_mpu  # type: ignore[attr-defined]
    fake_megatron = types.ModuleType("megatron")
    fake_megatron.core = fake_megatron_core  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "megatron", fake_megatron)
    monkeypatch.setitem(sys.modules, "megatron.core", fake_megatron_core)

    import importlib

    import vime.backends.megatron_utils.cp_utils as cp_utils

    importlib.reload(cp_utils)

    totals = [64, 96, 48]
    resps = [32, 40, 20]
    covered: list[list[int]] = [[] for _ in resps]
    for rank in range(cp_size):
        state["cp_rank"] = rank
        ranges = cp_utils.response_ranges_for_microbatch_with_cp(
            totals, resps, allgather_cp=True, data_pad_size_multiplier=16
        )
        assert len(ranges) == len(resps)
        for idx, ((s, e),) in enumerate(ranges):
            assert 0 <= s <= e <= resps[idx]
            covered[idx].extend(range(s, e))

    for idx, rlen in enumerate(resps):
        assert sorted(covered[idx]) == list(range(rlen))


def test_collect_aux_output_metrics_reports_active_counters_only():
    from vllm.distributed.aux_output_connector.object_store import (
        _AUX_METRICS,
        reset_aux_output_metrics,
    )

    from vime.utils.hidden_states import collect_aux_output_metrics

    reset_aux_output_metrics()
    assert collect_aux_output_metrics() == {}

    _AUX_METRICS.record_write(4096)
    _AUX_METRICS.record_dedup(4, 3)
    _AUX_METRICS.record_cp_read(16, 16)
    snap = collect_aux_output_metrics()
    assert snap["aux/write_bytes"] == 4096.0
    assert snap["aux/dedup_hit_ratio"] == pytest.approx(0.75)
    assert snap["aux/cp_read_amp"] == pytest.approx(1.0)
    assert snap["aux/dropped_count"] == 0.0
    reset_aux_output_metrics()
