import __future__
import ast
from argparse import Namespace
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from vime.speculative_training.feature_collector import DraftFeatureCollector, find_target_output_weight


class _Layer(torch.nn.Module):
    def forward(self, hidden):
        return hidden + 1


class _Target(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = torch.nn.Module()
        self.decoder.layers = torch.nn.ModuleList([_Layer() for _ in range(5)])
        self.output_layer = torch.nn.Linear(4, 8, bias=False)

    def forward(self, hidden):
        for layer in self.decoder.layers:
            hidden = layer(hidden)
        return self.output_layer(hidden)


class _TiedTarget(_Target):
    def __init__(self):
        super().__init__()
        self.output_layer.register_parameter("weight", None)
        self.embedding_weight = torch.nn.Parameter(torch.randn(8, 4))

    def shared_embedding_or_output_weight(self):
        return self.embedding_weight


def _args(**overrides):
    values = {
        "num_layers": 5,
        "draft_feature_layer_ids": [0, 2, 4],
        "draft_collection_sample_rate": 1.0,
        "draft_max_samples_per_rollout_per_dp": 4,
        "draft_max_tokens_per_rollout_per_dp": 32,
        "draft_hidden_window_tokens": 6,
        "draft_hidden_window_mode": "front",
        "draft_random_seed": 1,
        "sequence_parallel": False,
    }
    values.update(overrides)
    return Namespace(**values)


@pytest.mark.unit
def test_find_target_output_weight_supports_tied_megatron_embeddings():
    target = _TiedTarget()

    assert find_target_output_weight([target]) is target.embedding_weight


@pytest.mark.unit
@pytest.mark.parametrize("reentrant", [True, False])
def test_training_collection_ignores_backward_recompute(monkeypatch, reentrant):
    target = _Target()
    hidden = torch.arange(24.0).view(6, 1, 4).requires_grad_()
    reference = target(hidden)
    reference.sum().backward()
    expected_weight_grad = target.output_layer.weight.grad.clone()
    target.zero_grad(set_to_none=True)
    expected = hidden.grad.clone()
    hidden.grad = None
    batch = {
        "unconcat_tokens": [torch.arange(6)],
        "total_lengths": [6],
        "response_lengths": [3],
        "loss_masks": [torch.ones(3)],
    }
    calls = []

    def run(hidden):
        calls.append(True)
        return target(hidden)

    def checkpointed(hidden):
        return checkpoint(run, hidden, use_reentrant=reentrant)

    with DraftFeatureCollector(_args(), [target], rollout_id=2, target_weight_version="11") as collector:
        monkeypatch.setattr(collector, "_gather_sequence_parallel", lambda tensor: tensor)
        monkeypatch.setattr(collector, "_is_export_rank", lambda: True)
        monkeypatch.setattr(collector, "_dp_rank", lambda: 0)
        output = collector.forward(checkpointed, {"hidden": hidden}, batch, [7])
        torch.testing.assert_close(output, reference)
        output.sum().backward()
        torch.testing.assert_close(target.output_layer.weight.grad, expected_weight_grad)
        assert len(calls) == 2
        assert not collector._captured_layers
        (payload,) = collector.pop_payloads()
        assert not payload["aux_hidden_states"].requires_grad
        assert not payload["final_hidden_states"].requires_grad
        features = hidden.detach()[2:, 0]
        torch.testing.assert_close(
            payload["aux_hidden_states"], torch.cat([features, features + 2, features + 4], -1).bfloat16()
        )
        torch.testing.assert_close(payload["final_hidden_states"], (hidden.detach()[2:, 0] + 5).bfloat16())
        torch.testing.assert_close(hidden.grad, expected)


@pytest.mark.unit
def test_collector_reconstructs_sample_window_and_aux_layers(monkeypatch):
    target = _Target()
    collector = DraftFeatureCollector(_args(), [target], rollout_id=2, target_weight_version="11")
    monkeypatch.setattr(collector, "_gather_sequence_parallel", lambda tensor: tensor)
    monkeypatch.setattr(collector, "_is_export_rank", lambda: True)
    monkeypatch.setattr(collector, "_dp_rank", lambda: 3)
    tokens = torch.tensor([10, 11, 12, 13, 14, 15])
    batch = {
        "unconcat_tokens": [tokens],
        "total_lengths": [6],
        "response_lengths": [3],
        "loss_masks": [torch.tensor([1, 1, 1])],
    }

    try:
        collector.begin_microbatch(batch, [7])
        target(torch.zeros(6, 1, 4))
        collector.end_microbatch()
        payloads = collector.pop_payloads()
    finally:
        collector.close()

    assert len(payloads) == 1
    payload = payloads[0]
    assert payload["input_ids"].tolist() == [12, 13, 14, 15]
    assert payload["loss_mask"].tolist() == [0.0, 1.0, 1.0, 1.0]
    assert tuple(payload["aux_hidden_states"].shape) == (4, 12)
    assert tuple(payload["final_hidden_states"].shape) == (4, 4)
    assert payload["position_ids"].tolist() == [2, 3, 4, 5]
    assert payload["original_sample_id"] == "dp3-sample7"
    assert payload["target_weight_version"] == "11"


@pytest.mark.unit
@pytest.mark.parametrize(("response_length", "expected_payloads"), [(3, 0), (4, 1)])
def test_dspark_collector_requires_one_complete_future_block(
    monkeypatch,
    response_length,
    expected_payloads,
):
    target = _Target()
    collector = DraftFeatureCollector(
        _args(draft_algorithm="dspark", draft_dspark_block_size=3, draft_hidden_window_tokens=8),
        [target],
        rollout_id=2,
        target_weight_version="11",
    )
    monkeypatch.setattr(collector, "_gather_sequence_parallel", lambda tensor: tensor)
    monkeypatch.setattr(collector, "_is_export_rank", lambda: True)
    monkeypatch.setattr(collector, "_dp_rank", lambda: 0)
    tokens = torch.arange(8)
    batch = {
        "unconcat_tokens": [tokens],
        "total_lengths": [8],
        "response_lengths": [response_length],
        "loss_masks": [torch.ones(response_length)],
    }

    try:
        collector.begin_microbatch(batch, [0])
        target(torch.zeros(8, 1, 4))
        collector.end_microbatch()
        payloads = collector.pop_payloads()
    finally:
        collector.close()

    assert len(payloads) == expected_payloads
    if payloads:
        assert payloads[0]["algorithm"] == "dspark"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("algorithm", "config", "expected_ids"),
    [
        ("eagle3", {"eagle_aux_hidden_state_layer_ids": [1, 17, 32]}, [1, 17, 32]),
        ("dspark", {"target_layer_ids": [1, 9, 17, 25, 33]}, [2, 10, 18, 26, 34]),
        ("eagle3", {"eagle_aux_hidden_state_layer_ids": [0, 1, 36]}, [0, 1, 36]),
    ],
)
def test_qwen3_aux_hidden_state_parity(tmp_path, monkeypatch, algorithm, config, expected_ids):
    import json

    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    args = _args(
        num_layers=36,
        draft_model_path=str(tmp_path),
        draft_algorithm=algorithm,
        draft_feature_layer_ids=None,
        draft_dspark_block_size=7 if algorithm == "dspark" else 0,
        draft_hidden_window_tokens=12,
    )
    target = _Target()
    target.decoder.layers = torch.nn.ModuleList(_Layer() for _ in range(36))
    collector = DraftFeatureCollector(args, [target], rollout_id=1, target_weight_version="1")
    monkeypatch.setattr(collector, "_gather_sequence_parallel", lambda x: x)
    monkeypatch.setattr(collector, "_is_export_rank", lambda: True)
    monkeypatch.setattr(collector, "_dp_rank", lambda: 0)
    batch = {
        "unconcat_tokens": [torch.arange(12)],
        "total_lengths": [12],
        "response_lengths": [10],
        "loss_masks": [torch.ones(10)],
    }
    hidden = torch.arange(48, dtype=torch.float32).view(12, 1, 4)
    try:
        collector.begin_microbatch(batch, [0])
        target(hidden)
        collector.end_microbatch()
        payload = collector.pop_payloads()[0]
    finally:
        collector.close()

    # vLLM starts at state 0 and records block idx at state idx + 1.
    # Each toy block adds one. The captured window starts at prompt_length - 1.
    rows = hidden[1:, 0]
    expected = torch.cat([rows + i for i in expected_ids], dim=-1)
    torch.testing.assert_close(payload["aux_hidden_states"].float(), expected)
    torch.testing.assert_close(payload["final_hidden_states"].float(), rows + 36)


@pytest.mark.unit
@pytest.mark.parametrize("layer_ids", [[1, 1], [4, 2]])
def test_collector_rejects_ambiguous_aux_order(layer_ids):
    with pytest.raises(ValueError, match="unique"):
        DraftFeatureCollector(
            _args(draft_feature_layer_ids=layer_ids), [_Target()], rollout_id=0, target_weight_version="0"
        )


@pytest.mark.unit
def test_collector_snapshots_dynamic_sample_order():
    iterator = SimpleNamespace(micro_batch_indices=[[2, 0], [1]], offset=0)
    indices = DraftFeatureCollector.get_original_indices(iterator)
    iterator.offset += 1
    assert indices == [2, 0]
    assert DraftFeatureCollector.get_original_indices(iterator) == [1]
    iterator.offset += 1
    with pytest.raises(RuntimeError, match="micro-batch indices"):
        DraftFeatureCollector.get_original_indices(iterator)


@pytest.mark.unit
def test_failed_forward_resets_capture_and_removes_hooks():
    target = _Target()
    collector = DraftFeatureCollector(_args(), [target], rollout_id=2, target_weight_version="11")

    def fail():
        target(torch.zeros(6, 1, 4))
        raise RuntimeError("forward failed")

    with pytest.raises(RuntimeError, match="forward failed"), collector:
        collector.forward(fail, {}, {}, [0])
    assert collector._current_batch is None
    assert not collector._captured_layers and collector._captured_final is None
    assert not collector.pop_payloads()
    assert not target.output_layer._forward_pre_hooks
    assert not target.decoder.layers[1]._forward_hooks


@pytest.mark.unit
@pytest.mark.parametrize(
    ("options", "steps", "expected_pass"),
    [
        ({}, [2], "train"),
        ({"enable_external_draft_training": False}, [2], None),
        ({"draft_collect_interval": 2}, [2], None),
        ({}, [1, 1], "eval"),
        ({"use_rollout_logprobs": True}, [1, 1], "eval"),
        ({"get_mismatch_metrics": True}, [2], "eval"),
        ({"attention_dropout": 0.1}, [2], "eval"),
        ({"log_correct_samples": True}, [2], "eval"),
        ({"overlap_moe_expert_parallel_comm": True}, [2], "eval"),
        ({"compute_advantages_and_returns": False}, [2], "eval"),
        ({"use_opd": True}, [2], "eval"),
    ],
)
def test_actor_selects_one_draft_capture_pass(monkeypatch, options, steps, expected_pass):
    # Isolate Actor orchestration from Ray and Megatron, as in test_reference_top_p_replay.
    path = Path(__file__).resolve().parents[2] / "vime/backends/megatron_utils/actor.py"
    actor = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == "MegatronTrainRayActor"
    )
    methods = [
        n
        for n in actor.body
        if isinstance(n, ast.FunctionDef) and n.name in {"train_actor", "compute_log_prob", "_new_draft_collector"}
    ]
    args = _args(
        enable_external_draft_training=True,
        draft_collect_interval=1,
        compute_advantages_and_returns=True,
        loss_type="policy_loss",
        kl_coef=0,
        use_rollout_logprobs=False,
        get_mismatch_metrics=False,
        use_critic=False,
        use_opd=False,
        use_routing_replay=False,
        use_rollout_routing_replay=False,
        advantage_estimator="grpo",
        attention_dropout=0,
        hidden_dropout=0,
        use_rollout_entropy=False,
        log_correct_samples=False,
        custom_megatron_before_log_prob_hook_path=None,
        custom_megatron_before_train_step_hook_path=None,
        save_debug_train_data=None,
        ref_update_interval=None,
    )
    vars(args).update(options)
    worker = MagicMock(args=args, model=[_Target()], rollout_data_postprocess=None, _active_model_tag="actor")
    worker.weights_backuper.backup_tags = ["ref", "teacher"] if args.use_opd else []
    worker.weight_updater.weight_version = 11
    events = []

    def snapshot():
        events.append("snapshot")
        return "head", "embedding"

    worker._export_draft_targets.side_effect = snapshot
    monkeypatch.setattr(DraftFeatureCollector, "_is_export_rank", staticmethod(lambda: True))
    monkeypatch.setattr(DraftFeatureCollector, "_dp_rank", staticmethod(lambda: 0))
    monkeypatch.setattr(DraftFeatureCollector, "_gather_sequence_parallel", lambda self, x: x)

    def capture(name, feature_collector):
        events.append(name)
        if feature_collector is not None:
            events.append("capture:" + name)
            batch = dict(
                unconcat_tokens=[torch.arange(6)], total_lengths=[6], response_lengths=[3], loss_masks=[torch.ones(3)]
            )
            feature_collector.forward(worker.model[0], {"hidden": torch.zeros(6, 1, 4)}, batch, [7])

    def forward_only(*args, store_prefix, feature_collector=None, **kwargs):
        capture(store_prefix or "eval", feature_collector)
        return {}

    def train(*args, feature_collector=None):
        capture("train", feature_collector)

    env = dict(
        timer=nullcontext,
        inverse_timer=nullcontext,
        nullcontext=nullcontext,
        train=train,
        forward_only=forward_only,
        get_log_probs_and_entropy=Mock(),
        get_data_iterator=Mock(),
        compute_advantages_and_returns=Mock(),
        train_metric_utils=Mock(),
        train_data_utils=Mock(),
        ray=Mock(put=lambda data: data),
        dist=Mock(get_rank=lambda: 0),
    )
    exec(
        compile(
            ast.Module(body=methods, type_ignores=[]), str(path), "exec", flags=__future__.annotations.compiler_flag
        ),
        env,
    )
    for method in methods:
        setattr(worker, method.name, env[method.name].__get__(worker))
    result = worker.train_actor(
        0, dict(num_microbatches=steps, global_batch_sizes=steps, rollout_log_probs=[torch.zeros(3)])
    )
    expected = ["ref_", "teacher_"] if args.use_opd else []
    if expected_pass == "eval":
        expected += ["eval", "capture:eval"]
    if expected_pass:
        expected.append("snapshot")
    expected.append("train")
    if expected_pass == "train":
        expected.append("capture:train")
    assert events == expected
    if expected_pass:
        assert result["draft_target_lm_head_ref"] == "head"
        assert result["draft_target_embedding_ref"] == "embedding"
        (sample,) = result["draft_features_ref"]
        assert sample["target_weight_version"] == "11"
        assert sample["original_sample_id"] == "dp0-sample7"
    else:
        assert result is None
    assert not worker.model[0].output_layer._forward_pre_hooks
