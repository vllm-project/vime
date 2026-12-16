from argparse import Namespace

import pytest
import torch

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
