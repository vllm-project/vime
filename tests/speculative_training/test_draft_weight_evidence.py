from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import draft_update_checks

from vime.backends.speculative_training.publish_fingerprint import (
    derived_buffer_state,
    engine_fingerprint,
    snapshot_fingerprint,
)


class _FakeEngine(torch.nn.Module):
    def __init__(self, tensors):
        super().__init__()
        self._named = [
            (name, torch.nn.Parameter(tensor.detach().clone(), requires_grad=False)) for name, tensor in tensors
        ]

    def named_parameters(self, *args, **kwargs):
        return iter(self._named)


def _bf16(values):
    return torch.tensor(values, dtype=torch.bfloat16)


def _tp_engine_params(rank: int, tp_size: int = 2):
    hidden = 4
    q = _bf16([[row * hidden + col for col in range(hidden)] for row in range(8)])
    k = _bf16([[100 + row * hidden + col for col in range(hidden)] for row in range(2)])
    v = _bf16([[200 + row * hidden + col for col in range(hidden)] for row in range(2)])
    o = _bf16([[300 + row * 8 + col for col in range(8)] for row in range(4)])
    gate = _bf16([[400 + row * hidden + col for col in range(hidden)] for row in range(6)])
    up = _bf16([[500 + row * hidden + col for col in range(hidden)] for row in range(6)])
    down = _bf16([[600 + row * 6 + col for col in range(6)] for row in range(4)])

    def split_rows(tensor):
        rows, cols = tensor.shape
        return tensor.reshape(tp_size, rows // tp_size, cols)[rank].contiguous()

    def split_cols(tensor):
        rows, cols = tensor.shape
        return tensor.reshape(rows, tp_size, cols // tp_size)[:, rank, :].contiguous()

    snapshot = [
        ("layers.0.self_attn.q_proj.weight", q),
        ("layers.0.self_attn.k_proj.weight", k),
        ("layers.0.self_attn.v_proj.weight", v),
        ("layers.0.self_attn.o_proj.weight", o),
        ("layers.0.mlp.gate_proj.weight", gate),
        ("layers.0.mlp.up_proj.weight", up),
        ("layers.0.mlp.down_proj.weight", down),
        ("layers.0.input_layernorm.weight", _bf16([1.0, 1.5, 2.0, 2.5])),
        ("layers.0.attention_conv.base_kernel", _bf16([[[0.5, 0.25, 0.75, 1.0]] * 2] * 2)),
        ("candidate_selector.hidden_projection.weight", _bf16([[0.1, 0.2, 0.3, 0.4]])),
    ]
    engine = [
        ("model.layers.0.self_attn.qkv_proj.weight", torch.cat([split_rows(q), split_rows(k), split_rows(v)])),
        ("model.layers.0.self_attn.o_proj.weight", split_cols(o)),
        ("model.layers.0.mlp.gate_up_proj.weight", torch.cat([split_rows(gate), split_rows(up)])),
        ("model.layers.0.mlp.down_proj.weight", split_cols(down)),
        ("model.layers.0.input_layernorm.weight", snapshot[-3][1]),
        ("model.layers.0.attention_conv.base_kernel", snapshot[-2][1]),
        ("model.candidate_selector.hidden_projection.weight", snapshot[-1][1]),
        ("model.embed_tokens.weight", _bf16([[9.0, 9.0, 9.0, 9.0]])),
        ("lm_head.weight", _bf16([[8.0, 8.0, 8.0, 8.0]])),
        ("model.mask_embedding", _bf16([7.0, 7.0, 7.0, 7.0])),
    ]
    return snapshot, engine


@pytest.mark.unit
def test_snapshot_and_tp_engine_fingerprints_match():
    snapshots = []
    engine_sharded_total = None
    replicated = []
    for rank in range(2):
        snapshot, engine = _tp_engine_params(rank)
        snapshots.append(snapshot_fingerprint(snapshot))
        fingerprint = engine_fingerprint(_FakeEngine(engine))
        if engine_sharded_total is None:
            engine_sharded_total = fingerprint["sharded"]
        else:
            engine_sharded_total = {
                key: engine_sharded_total[key] + fingerprint["sharded"][key] for key in engine_sharded_total
            }
        replicated.append(fingerprint["replicated"])

    assert snapshots[0] == snapshots[1]
    assert engine_sharded_total == snapshots[0]["sharded"]
    assert replicated == [snapshots[0]["replicated"], snapshots[0]["replicated"]]
    assert snapshots[0]["sharded"]["count"] > 0
    assert snapshots[0]["replicated"]["count"] == 4 + 16 + 4


@pytest.mark.unit
def test_engine_fingerprint_rejects_meta_parameters():
    model = _FakeEngine(
        [("model.layers.0.mlp.down_proj.weight", torch.empty(2, 2, dtype=torch.bfloat16, device="meta"))]
    )
    with pytest.raises(ValueError, match="meta device"):
        engine_fingerprint(model)


@pytest.mark.unit
def test_worker_captures_start_fingerprint_before_layerwise_meta_reload(monkeypatch):
    import importlib
    import importlib.util

    if importlib.util.find_spec("vllm_ascend") is None:
        pytest.skip("vllm_ascend is not installed")
    worker_module = importlib.import_module("vime.backends.vllm_utils.ascend_weight_checker_worker")
    from vllm_ascend.worker.worker import NPUWorker

    model = _FakeEngine([("model.layers.0.self_attn.qkv_proj.weight", _bf16([[1.0, 2.0], [3.0, 4.0]]))])
    worker = object.__new__(worker_module.AscendWeightCheckerWorker)
    worker.get_draft_model = lambda: model

    class _TpGroup:
        rank_in_group = 0
        world_size = 1

    monkeypatch.setattr(worker_module, "get_tp_group", lambda: _TpGroup())
    seen = {}

    def fake_base_start(self, is_draft=False):
        parameter = model._named[0][1]
        seen["is_draft"] = is_draft
        seen["model_was_materialized"] = not parameter.is_meta
        # initialize_layerwise_reload() moves every Draft parameter to meta.
        name, parameter = model._named[0]
        model._named[0] = (name, torch.nn.Parameter(torch.empty_like(parameter, device="meta"), requires_grad=False))

    monkeypatch.setattr(NPUWorker, "_start_weight_update", fake_base_start)
    logged = []
    monkeypatch.setattr(
        worker_module.logger,
        "info",
        lambda _fmt, payload: logged.append(payload),
    )

    worker._start_weight_update(is_draft=True)

    assert seen == {"is_draft": True, "model_was_materialized": True}
    assert worker._vime_draft_update_seq == 1
    assert len(logged) == 1
    assert logged[0]["seq"] == 1
    assert logged[0]["phase"] == "start"
    assert logged[0]["sharded"]["count"] == 4


@pytest.mark.unit
def test_derived_buffer_state_detects_stale_fused_buffers():
    hidden = 4
    q_size = 4
    attn = torch.nn.Module()
    attn.q_size = q_size
    attn.qkv_proj = torch.nn.Module()
    attn.qkv_proj.weight = torch.nn.Parameter(
        _bf16([[float(i + j) for j in range(hidden)] for i in range(q_size + 4)]),
        requires_grad=False,
    )
    attn.k_norm = torch.nn.Module()
    attn.k_norm.weight = torch.nn.Parameter(_bf16([1.0, 2.0]), requires_grad=False)
    layer = torch.nn.Module()
    layer.self_attn = attn
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([layer])
    model.hidden_norm = torch.nn.Module()
    model.hidden_norm.weight = torch.nn.Parameter(_bf16([0.5, 0.5, 0.5, 0.5]), requires_grad=False)
    model._fused_kv_weight = torch.cat([attn.qkv_proj.weight[q_size:]])
    model._k_norm_weights = torch.stack([attn.k_norm.weight]).contiguous()
    model._hidden_norm_weight = model.hidden_norm.weight.data
    draft_model = torch.nn.Module()
    draft_model.model = model

    state = derived_buffer_state(draft_model)
    assert state is not None
    assert state["consistent"] is True
    assert set(state["pointers"]) == {"_fused_kv_weight", "_k_norm_weights", "_hidden_norm_weight"}

    model._k_norm_weights[0, 0] += 1.0
    assert derived_buffer_state(draft_model)["consistent"] is False


def _add(left, right):
    return {key: left[key] + right[key] for key in ("count", "bit_sum", "bit_sq_sum")}


def _rank_sharded(seq, rank):
    return {"count": 5, "bit_sum": 10 * seq + rank, "bit_sq_sum": 20 * seq + rank * rank + 1}


def _replicated(seq):
    return {"count": 7, "bit_sum": 30 * seq + 2, "bit_sq_sum": 40 * seq + 3}


def _snapshot_state(seq):
    return {"sharded": _add(_rank_sharded(seq, 0), _rank_sharded(seq, 1)), "replicated": _replicated(seq)}


def _rank_state(seq):
    return {
        "sharded": [_rank_sharded(seq, 0), _rank_sharded(seq, 1)],
        "replicated": _replicated(seq),
    }


def _engine_payload(seq, rank, phase, state, *, derived=True, stable=True):
    return {
        "seq": seq,
        "tp_rank": rank,
        "tp_size": 2,
        "phase": phase,
        "sharded": state["sharded"][rank],
        "replicated": state["replicated"],
        "derived_consistent": derived,
        "derived_storage_stable": stable if phase == "finish" else None,
    }


def _synthetic_log(rounds=3, *, finish_states=None, start_states=None, derived=True):
    lines = ["perf 0: {'rollout/spec_accept_length': 4.0}"]
    previous_engine_state = _rank_state(0)
    for seq in range(1, rounds + 1):
        snapshot = _snapshot_state(seq)
        engine_start = start_states(seq) if start_states else previous_engine_state
        engine_finish = finish_states(seq) if finish_states else _rank_state(seq)
        lines.append(f"External Draft training: {({'draft_version': seq, 'trained': 1})!r}")
        lines.append(
            "External Draft publish fingerprint: "
            + repr({"draft_version": str(seq), "algorithm": "dflash2", **snapshot})
        )
        lines.append('"POST /start_draft_weight_update HTTP/1.1" 200 OK')
        for rank in range(2):
            payload = _engine_payload(seq, rank, "start", engine_start, derived=derived)
            lines.append(f"(Worker_TP{rank}) External Draft engine fingerprint: {payload!r}")
        lines.append('"POST /update_weights HTTP/1.1" 200 OK')
        lines.append('"POST /finish_weight_update HTTP/1.1" 200 OK')
        for rank in range(2):
            payload = _engine_payload(seq, rank, "finish", engine_finish, derived=derived)
            lines.append(f"(Worker_TP{rank}) External Draft engine fingerprint: {payload!r}")
        if seq < rounds:
            lines.append(f"perf {seq}: {{'rollout/spec_accept_length': {4.0 + seq * 0.1}}}")
        previous_engine_state = engine_finish
    return lines


def _write_log(tmp_path, lines):
    log_path = tmp_path / "job.log"
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return log_path


@pytest.mark.unit
def test_checker_accepts_matching_engine_fingerprints(tmp_path):
    log_path = _write_log(tmp_path, _synthetic_log())
    draft_update_checks.check_draft_update_evidence(
        log_path,
        num_rollouts=3,
        min_accept_length=2.0,
        require_draft_weight_fingerprint=True,
    )


@pytest.mark.unit
def test_checker_rejects_engine_that_keeps_original_weights(tmp_path):
    def stale_finish(seq):
        del seq
        return _rank_state(0)

    log_path = _write_log(tmp_path, _synthetic_log(finish_states=stale_finish))
    with pytest.raises(AssertionError, match="condition 5"):
        draft_update_checks.check_draft_update_evidence(
            log_path,
            num_rollouts=3,
            min_accept_length=2.0,
            require_draft_weight_fingerprint=True,
        )


@pytest.mark.unit
def test_checker_rejects_stale_weights_before_next_rollout(tmp_path):
    def stale_start(seq):
        if seq == 2:
            return _rank_state(0)
        return _rank_state(seq - 1)

    log_path = _write_log(tmp_path, _synthetic_log(start_states=stale_start))
    with pytest.raises(AssertionError, match="condition 6"):
        draft_update_checks.check_draft_update_evidence(
            log_path,
            num_rollouts=3,
            min_accept_length=2.0,
            require_draft_weight_fingerprint=True,
        )


@pytest.mark.unit
def test_checker_rejects_rollout_logged_before_publish_finished(tmp_path):
    lines = _synthetic_log()
    perf_one = next(line for line in lines if line.startswith("perf 1:"))
    lines.remove(perf_one)
    finish_marker = "'seq': 1, 'tp_rank': 0, 'tp_size': 2, 'phase': 'finish'"
    finish_one = next(
        index for index, line in enumerate(lines) if "engine fingerprint" in line and finish_marker in line
    )
    lines.insert(finish_one, perf_one)
    log_path = _write_log(tmp_path, lines)
    with pytest.raises(AssertionError, match="condition 6"):
        draft_update_checks.check_draft_update_evidence(
            log_path,
            num_rollouts=3,
            min_accept_length=2.0,
            require_draft_weight_fingerprint=True,
        )


@pytest.mark.unit
def test_checker_rejects_unsynced_derived_buffers(tmp_path):
    log_path = _write_log(tmp_path, _synthetic_log(derived=False))
    with pytest.raises(AssertionError, match="condition 5"):
        draft_update_checks.check_draft_update_evidence(
            log_path,
            num_rollouts=3,
            min_accept_length=2.0,
            require_draft_weight_fingerprint=True,
        )


@pytest.mark.unit
def test_checker_ignores_fingerprint_when_not_required(tmp_path):
    lines = [
        "External Draft training: {'draft_version': 1, 'trained': 1}",
        '"POST /start_draft_weight_update HTTP/1.1" 200 OK',
        '"POST /update_weights HTTP/1.1" 200 OK',
        '"POST /finish_weight_update HTTP/1.1" 200 OK',
        "perf 0: {'rollout/spec_accept_length': 3.0}",
    ]
    log_path = _write_log(tmp_path, lines)
    draft_update_checks.check_draft_update_evidence(log_path, num_rollouts=1, min_accept_length=2.0)


@pytest.mark.unit
def test_checker_rejects_missing_engine_fingerprint_evidence(tmp_path):
    lines = [line for line in _synthetic_log() if "engine fingerprint" not in line]
    log_path = _write_log(tmp_path, lines)
    with pytest.raises(AssertionError, match="no engine draft-weight fingerprint evidence"):
        draft_update_checks.check_draft_update_evidence(
            log_path,
            num_rollouts=3,
            min_accept_length=2.0,
            require_draft_weight_fingerprint=True,
        )
