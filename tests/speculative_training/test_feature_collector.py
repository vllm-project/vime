from argparse import Namespace

import pytest
import torch

from vime.backends.speculative_training.feature_collector import (
    DraftFeatureCollector,
    find_target_input_weight,
    find_target_output_weight,
)


class _Layer(torch.nn.Module):
    def forward(self, hidden_states):
        return hidden_states + 1


class _Target(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = torch.nn.Module()
        self.decoder.layers = torch.nn.ModuleList([_Layer() for _ in range(5)])
        self.output_layer = torch.nn.Linear(4, 8, bias=False)

    def forward(self, hidden):
        for layer in self.decoder.layers:
            # Match Megatron's keyword invocation of decoder layers.
            hidden = layer(hidden_states=hidden)
        return self.output_layer(hidden)


class _TiedTarget(_Target):
    def __init__(self):
        super().__init__()
        self.output_layer.register_parameter("weight", None)
        self.embedding = torch.nn.Module()
        self.embedding.word_embeddings = torch.nn.Linear(4, 8, bias=False)

    def shared_embedding_or_output_weight(self):
        return self.embedding.word_embeddings.weight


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

    assert find_target_output_weight([target]) is target.embedding.word_embeddings.weight


@pytest.mark.unit
def test_find_target_input_weight_is_distinct_from_untied_output_weight():
    target = _Target()
    target.embedding = torch.nn.Module()
    target.embedding.word_embeddings = torch.nn.Linear(4, 8, bias=False)

    assert find_target_input_weight([target]) is target.embedding.word_embeddings.weight
    assert find_target_input_weight([target]) is not find_target_output_weight([target])


@pytest.mark.unit
def test_find_target_input_weight_returns_tied_shared_weight():
    target = _TiedTarget()

    assert find_target_input_weight([target]) is find_target_output_weight([target])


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
    # Capture ids follow vLLM: 0 is the embedding output and k is the output
    # after decoder block k - 1. With five blocks adding 1 each, ids 0, 2, 4
    # capture 0 (embedding), 2 (block 1) and 4 (block 3).
    assert payload["aux_hidden_states"][0].tolist() == [0.0] * 4 + [2.0] * 4 + [4.0] * 4
    assert tuple(payload["final_hidden_states"].shape) == (4, 4)
    assert payload["position_ids"].tolist() == [2, 3, 4, 5]
    assert payload["original_sample_id"] == "dp3-sample7"
    assert payload["target_weight_version"] == "11"


@pytest.mark.unit
def test_collector_captures_last_decoder_block_for_capture_id_equal_to_depth(monkeypatch):
    target = _Target()
    collector = DraftFeatureCollector(
        _args(draft_feature_layer_ids=[5], draft_hidden_window_tokens=6),
        [target],
        rollout_id=0,
        target_weight_version="1",
    )
    monkeypatch.setattr(collector, "_gather_sequence_parallel", lambda tensor: tensor)
    monkeypatch.setattr(collector, "_is_export_rank", lambda: True)
    tokens = torch.arange(3)
    batch = {
        "unconcat_tokens": [tokens],
        "total_lengths": [3],
        "response_lengths": [2],
        "loss_masks": [torch.ones(2)],
    }

    try:
        collector.begin_microbatch(batch, [0])
        target(torch.zeros(3, 1, 4))
        collector.end_microbatch()
        payloads = collector.pop_payloads()
    finally:
        collector.close()

    assert len(payloads) == 1
    # Capture id 5 is the output of the fifth (last) decoder block.
    assert payloads[0]["aux_hidden_states"][0].tolist() == [5.0] * 4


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


@pytest.mark.unit
@pytest.mark.parametrize(("response_length", "expected_payloads"), [(9, 0), (10, 1)])
def test_dflash2_collector_requires_supervised_token_after_tail_mask(
    monkeypatch,
    response_length,
    expected_payloads,
):
    target = _Target()
    collector = DraftFeatureCollector(
        _args(draft_algorithm="dflash2", draft_dflash2_block_size=8, draft_hidden_window_tokens=512),
        [target],
        rollout_id=2,
        target_weight_version="11",
    )
    monkeypatch.setattr(collector, "_gather_sequence_parallel", lambda tensor: tensor)
    monkeypatch.setattr(collector, "_is_export_rank", lambda: True)
    total_length = response_length + 1
    batch = {
        "unconcat_tokens": [torch.arange(total_length)],
        "total_lengths": [total_length],
        "response_lengths": [response_length],
        "loss_masks": [torch.ones(response_length)],
    }

    try:
        collector.begin_microbatch(batch, [0])
        target(torch.zeros(total_length, 1, 4))
        collector.end_microbatch()
        payloads = collector.pop_payloads()
    finally:
        collector.close()

    assert len(payloads) == expected_payloads
    if payloads:
        assert payloads[0]["algorithm"] == "dflash2"
        assert payloads[0]["window_start"] == 0
        assert payloads[0]["window_end"] == total_length


@pytest.mark.unit
def test_dflash2_collector_rejects_sparse_response_mask_without_supervision(monkeypatch):
    target = _Target()
    collector = DraftFeatureCollector(
        _args(draft_algorithm="dflash2", draft_dflash2_block_size=8, draft_hidden_window_tokens=512),
        [target],
        rollout_id=2,
        target_weight_version="11",
    )
    monkeypatch.setattr(collector, "_gather_sequence_parallel", lambda tensor: tensor)
    monkeypatch.setattr(collector, "_is_export_rank", lambda: True)
    # Enough rows for anchor eligibility, but the only response row that
    # survives the collator's trailing mask is the anchor itself.
    total_length = 11
    response_mask = torch.tensor([1.0, 0.0] + [1.0] * 8)
    batch = {
        "unconcat_tokens": [torch.arange(total_length)],
        "total_lengths": [total_length],
        "response_lengths": [10],
        "loss_masks": [response_mask],
    }

    try:
        collector.begin_microbatch(batch, [0])
        target(torch.zeros(total_length, 1, 4))
        collector.end_microbatch()
        payloads = collector.pop_payloads()
    finally:
        collector.close()

    assert payloads == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
