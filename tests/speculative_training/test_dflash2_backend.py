from __future__ import annotations

import ast
import json
import logging
from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch

from vime.backends.speculative_training.backends import dflash2
from vime.backends.speculative_training.backends.dflash2 import (
    collate_dflash2_samples,
    compute_dflash2_loss,
    dflash2_trainer_kwargs,
)
from vime.backends.speculative_training.config import resolve_dflash2_block_size
from vime.backends.speculative_training.draft_trainer import ExternalDraftTrainer, _training_only_tensor
from vime.backends.speculative_training.factories.speculators_dflash2 import _validate_config
from vime.backends.speculative_training.feature_schema import DraftFeatureSample


def _sample(sample_id: str, offset: int = 0, algorithm: str = "dflash2") -> DraftFeatureSample:
    rows = 10
    positions = torch.arange(offset, offset + rows)
    return DraftFeatureSample(
        input_ids=torch.arange(10, 10 + rows),
        loss_mask=torch.tensor([0] + [1] * (rows - 1), dtype=torch.float32),
        position_ids=positions,
        aux_hidden_states=torch.randn(rows, 6),
        final_hidden_states=torch.randn(rows, 2),
        rollout_id=1,
        target_weight_version="4",
        original_sample_id=sample_id,
        prompt_length=1,
        response_length=rows - 1,
        window_start=offset,
        window_end=offset + rows,
        aux_layer_ids=(1, 9, 17, 25, 33),
        algorithm=algorithm,
    )


@pytest.mark.unit
def test_dflash2_collator_isolates_documents_and_masks_each_tail():
    batch = collate_dflash2_samples([_sample("a"), _sample("b", 20)], "cpu", block_size=3)

    assert tuple(batch["input_ids"].shape) == (1, 20)
    assert batch["document_ids"].tolist() == [[0] * 10 + [1] * 10]
    assert batch["loss_mask"][0, 7:10].tolist() == [0, 0, 0]
    assert batch["loss_mask"][0, 17:20].tolist() == [0, 0, 0]
    assert batch["position_ids"].tolist() == [list(range(10)) + list(range(20, 30))]


@pytest.mark.unit
def test_dflash2_collator_rejects_foreign_algorithm():
    with pytest.raises(ValueError, match="DFlash2 collator received"):
        collate_dflash2_samples([_sample("a", algorithm="eagle3")], "cpu", block_size=3)


@pytest.mark.unit
def test_dflash2_collator_rejects_short_window():
    with pytest.raises(ValueError, match="too short for one draft block"):
        collate_dflash2_samples([_sample("a")], "cpu", block_size=10)


class _FakeDFlash2(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(2.0))

    def forward(self, **batch):
        loss = self.scale.square()
        device = batch["input_ids"].device

        def scalar(value):
            return torch.tensor(value, device=device)

        metrics = {
            "full_acc_sum": scalar(3.0),
            "full_acc_total": scalar(5.0),
            "accept_rate_sum": scalar(4.0),
            "accept_rate_total": scalar(5.0),
            "accept_len_sum": scalar(6.0),
            "accept_len_total": scalar(2.0),
            "eal_sum": scalar(7.0),
            "eal_total": scalar(2.0),
            "ce_loss_sum": scalar(2.0),
            "ce_loss_total": scalar(1.0),
            "tv_loss_sum": scalar(6.0),
            "tv_loss_total": scalar(2.0),
            "unary_loss_sum": scalar(8.0),
            "unary_loss_total": scalar(4.0),
            "selector_loss_sum": scalar(3.0),
            "selector_loss_total": scalar(1.0),
        }
        return None, loss, metrics


@pytest.mark.unit
def test_dflash2_loss_adapts_speculators_metrics():
    batch = collate_dflash2_samples([_sample("a")], "cpu", block_size=3)

    loss, metrics = compute_dflash2_loss(_FakeDFlash2(), batch, {})

    assert loss.item() == 4.0
    assert metrics["loss_sum"].item() == 20.0
    assert metrics["token_count"].item() == 5.0
    assert metrics["top1_correct"].item() == 3.0
    assert metrics["accept_rate_sum"].item() == 4.0
    assert metrics["accept_len_sum"].item() == 6.0
    assert metrics["accept_len_total"].item() == 2.0
    assert metrics["eal_sum"].item() == 7.0
    assert metrics["eal_total"].item() == 2.0
    assert metrics["ce_loss_sum"].item() == 2.0
    assert metrics["unary_loss_sum"].item() == 8.0
    assert metrics["selector_loss_sum"].item() == 3.0


class _TrainerKwargsModel(torch.nn.Module):
    def __init__(self, *, supports_explicit_loss=True):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))
        self.supports_explicit_loss = supports_explicit_loss
        self.resolved_kwargs = None

    def get_trainer_kwargs(self, **kwargs):
        self.resolved_kwargs = kwargs
        train_kwargs = {
            "loss_config": {"ce": 0.1, "tv": 0.9},
            "max_anchors": kwargs["max_anchors"],
            "selector_loss_alpha": kwargs["selector_loss_alpha"],
        }
        if self.supports_explicit_loss:
            train_kwargs["tv_loss_fn"] = kwargs["loss_implementation"]
        return train_kwargs, {}


def _trainer_args():
    return Namespace(
        draft_dflash2_loss_fn='{"ce": 0.1, "tv": 0.9}',
        draft_dflash2_decay_gamma=4.0,
        draft_dflash2_max_anchors=64,
        draft_dflash2_selector_loss_alpha=0.1,
        draft_dflash2_per_position_loss_weight="fixed-exp-decay",
        draft_dflash2_dpace_alpha=0.5,
    )


@pytest.mark.unit
@pytest.mark.parametrize(("npu", "implementation"), [(True, "eager"), (False, "fused")])
def test_dflash2_selects_native_loss_implementation(monkeypatch, npu, implementation):
    model = _TrainerKwargsModel()
    monkeypatch.setattr(dflash2, "current_platform", lambda: SimpleNamespace(is_npu=npu))

    train_kwargs = dflash2_trainer_kwargs(model, _trainer_args())

    assert model.resolved_kwargs["loss_implementation"] == implementation
    assert model.resolved_kwargs["selector_loss_alpha"] == 0.1
    assert train_kwargs["tv_loss_fn"] == implementation


@pytest.mark.unit
def test_dflash2_rejects_legacy_fused_loss_resolver_on_npu(monkeypatch):
    model = _TrainerKwargsModel(supports_explicit_loss=False)
    monkeypatch.setattr(dflash2, "current_platform", lambda: SimpleNamespace(is_npu=True))

    with pytest.raises(RuntimeError, match="explicit eager DFlash2 losses"):
        dflash2_trainer_kwargs(model, _trainer_args())


@pytest.mark.unit
def test_dflash2_training_only_filter_protects_target_owned_tensors():
    assert _training_only_tensor("embed_tokens.weight", "dflash2")
    assert _training_only_tensor("lm_head.weight", "dflash2")
    assert _training_only_tensor("verifier_lm_head.weight", "dflash2")
    assert _training_only_tensor("verifier_norm.weight", "dflash2")
    assert _training_only_tensor("t2d", "dflash2")
    assert _training_only_tensor("d2t", "dflash2")
    assert not _training_only_tensor("layers.0.self_attn.q_proj.weight", "dflash2")
    assert not _training_only_tensor("candidate_selector.hidden_projection.weight", "dflash2")
    # DSpark publishes its own LM head; only the shared embed is excluded there.
    assert not _training_only_tensor("lm_head.weight", "dspark")
    assert _training_only_tensor("t2d", "dspark")
    # d2t is required by reduced-vocabulary DSpark serving, not training-only.
    assert not _training_only_tensor("d2t", "dspark")


class _DFlash2Draft(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(4, 3)
        self.lm_head = torch.nn.Linear(3, 4, bias=False)
        self.verifier_lm_head = torch.nn.Linear(3, 4, bias=False)
        layer = torch.nn.Module()
        layer.self_attn = torch.nn.Module()
        layer.self_attn.q_proj = torch.nn.Linear(3, 3, bias=False)
        layer.self_attn.k_proj = torch.nn.Linear(3, 3, bias=False)
        layer.mlp = torch.nn.Module()
        layer.mlp.gate_proj = torch.nn.Linear(3, 3, bias=False)
        self.layers = torch.nn.ModuleList([layer])
        self.candidate_selector = torch.nn.Module()
        self.candidate_selector.hidden_projection = torch.nn.Linear(3, 3, bias=False)


@pytest.mark.unit
def test_dflash2_publish_excludes_target_owned_and_puts_self_attn_first(caplog):
    model = _DFlash2Draft()
    model.embed_tokens.weight.requires_grad_(False)
    model.lm_head.weight.requires_grad_(False)
    model.verifier_lm_head.weight.requires_grad_(False)
    # DFlash2 is full-vocabulary only; even an exporter-provided d2t must not
    # be published for this algorithm.
    model.register_buffer("d2t", torch.arange(4, dtype=torch.long))
    trainer = ExternalDraftTrainer.__new__(ExternalDraftTrainer)
    trainer.rank = 0
    trainer.draft_version = 2
    trainer.target_weight_version = "9"
    trainer.algorithm = "dflash2"
    trainer.args = Namespace(draft_publish_dtype="bf16")
    trainer.model = model
    trainer.architecture_fingerprint = "fingerprint"

    with caplog.at_level(logging.INFO):
        snapshot = trainer.prepare_publish_snapshot()

    assert "External Draft publish fingerprint: " in caplog.text
    fingerprint_line = next(
        line for line in caplog.text.splitlines() if "External Draft publish fingerprint: " in line
    )
    fingerprint_text = fingerprint_line.split("External Draft publish fingerprint: ", 1)[1]
    fingerprint_payload = ast.literal_eval(fingerprint_text)
    assert fingerprint_payload["draft_version"] == "2"
    names = [name for name, _ in snapshot["named_tensors"]]
    assert snapshot["algorithm"] == "dflash2"
    assert "embed_tokens.weight" not in names
    assert "lm_head.weight" not in names
    assert "verifier_lm_head.weight" not in names
    assert "d2t" not in names
    assert "candidate_selector.hidden_projection.weight" in names
    first_non_attention = next(index for index, name in enumerate(names) if ".self_attn." not in name)
    assert all(".self_attn." in name for name in names[:first_non_attention])
    assert all(".self_attn." not in name for name in names[first_non_attention:])
    assert dict(snapshot["named_tensors"])["layers.0.mlp.gate_proj.weight"].dtype == torch.bfloat16


@pytest.mark.unit
def test_dflash2_resolves_block_size_from_checkpoint(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"block_size": 8}), encoding="utf-8")
    args = Namespace(draft_model_path=str(tmp_path), draft_dflash2_block_size=None)

    assert resolve_dflash2_block_size(args) == 8


@pytest.mark.unit
def test_dflash2_rejects_reduced_vocabulary():
    config = SimpleNamespace(
        transformer_layer_config=SimpleNamespace(model_type="qwen3", hidden_size=2560, vocab_size=151936),
        target_hidden_size=2560,
        draft_vocab_size=32000,
        selector_top_k=16,
        mask_token_id=151669,
        conv_group_size=16,
    )
    args = Namespace(hidden_size=2560)

    with pytest.raises(ValueError, match="full verifier vocabulary"):
        _validate_config(args, config)


class _SyncQueue:
    def __init__(self):
        self.cleared = None

    def clear_except(self, version):
        self.cleared = version


def _sync_trainer(
    model,
    *,
    algorithm="dflash2",
    draft_to_target_rows=None,
    draft_vocab_size=4,
):
    trainer = ExternalDraftTrainer.__new__(ExternalDraftTrainer)
    trainer.algorithm = algorithm
    trainer.device = torch.device("cpu")
    trainer.model = model
    trainer.draft_to_target_rows = draft_to_target_rows
    trainer.draft_vocab_size = draft_vocab_size
    trainer.target_weight_version = None
    trainer.queue = _SyncQueue()
    return trainer


@pytest.mark.unit
def test_dflash2_sync_target_weights_updates_tied_embedding_and_heads():
    model = _DFlash2Draft()
    model.embed_tokens.weight.requires_grad_(False)
    model.lm_head.weight.requires_grad_(False)
    model.verifier_lm_head.weight.requires_grad_(False)
    trainer = _sync_trainer(model)
    target = torch.arange(12, dtype=torch.float32).reshape(4, 3)

    trainer.sync_target_weights({"lm_head": target, "embedding": None}, "7")

    assert torch.equal(model.embed_tokens.weight, target)
    assert torch.equal(model.lm_head.weight, target)
    assert torch.equal(model.verifier_lm_head.weight, target)
    assert trainer.target_weight_version == "7"
    assert trainer.queue.cleared == "7"


@pytest.mark.unit
def test_dflash2_sync_target_weights_uses_distinct_untied_embedding():
    model = _DFlash2Draft()
    model.embed_tokens.weight.requires_grad_(False)
    model.lm_head.weight.requires_grad_(False)
    model.verifier_lm_head.weight.requires_grad_(False)
    trainer = _sync_trainer(model)
    target_head = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    target_embedding = target_head + 100.0

    trainer.sync_target_weights({"lm_head": target_head, "embedding": target_embedding}, "8")

    assert torch.equal(model.embed_tokens.weight, target_embedding)
    assert torch.equal(model.lm_head.weight, target_head)
    assert torch.equal(model.verifier_lm_head.weight, target_head)


@pytest.mark.unit
def test_dspark_sync_target_weights_keeps_full_embedding_for_reduced_vocab_heads():
    model = torch.nn.Module()
    model.embed_tokens = torch.nn.Embedding(5, 3)
    model.lm_head = torch.nn.Linear(3, 3, bias=False)
    model.verifier_lm_head = torch.nn.Linear(3, 3, bias=False)
    model.embed_tokens.weight.requires_grad_(False)
    model.lm_head.weight.requires_grad_(False)
    model.verifier_lm_head.weight.requires_grad_(False)
    trainer = _sync_trainer(
        model,
        algorithm="dspark",
        draft_to_target_rows=torch.tensor([0, 2, 4]),
        draft_vocab_size=3,
    )
    target_head = torch.arange(15, dtype=torch.float32).reshape(5, 3)
    target_embedding = target_head + 100.0

    trainer.sync_target_weights({"lm_head": target_head, "embedding": target_embedding}, "9")

    assert torch.equal(model.embed_tokens.weight, target_embedding)
    assert torch.equal(model.lm_head.weight, target_head[[0, 2, 4]])
    assert torch.equal(model.verifier_lm_head.weight, target_head[[0, 2, 4]])


@pytest.mark.unit
def test_sync_target_weights_does_not_overwrite_trainable_embedding():
    model = _DFlash2Draft()
    model.embed_tokens.weight.requires_grad_(True)
    with torch.no_grad():
        model.embed_tokens.weight.fill_(7.0)
    model.lm_head.weight.requires_grad_(False)
    model.verifier_lm_head.weight.requires_grad_(False)
    trainer = _sync_trainer(model)
    target = torch.zeros(4, 3)

    trainer.sync_target_weights({"lm_head": target, "embedding": None}, "10")

    assert bool((model.embed_tokens.weight == 7.0).all())
    assert torch.equal(model.lm_head.weight, target)
    assert torch.equal(model.verifier_lm_head.weight, target)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
