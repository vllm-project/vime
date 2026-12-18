import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

# The fake actor lives with the draft-group tests; tests/ is not a package, so
# import it the same way pytest collects it.
from test_draft_group import DraftTrainingLoop, ExternalDraftTrainGroup, _Actor  # noqa: E402

from vime.speculative_training.draft_trainer import (
    ExternalDraftTrainer,
    _architecture_fingerprint,
    _load_target_embedding,
    draft_checkpoint_for_round,
    resolve_expected_draft_round,
    restored_rollout_id_from_load,
    select_draft_checkpoint,
)
from vime.speculative_training.lm_head_ownership import capture_load_time_lm_head, tensor_digest


class _FakeAccel:
    """Minimal stand-in for vime.utils.accelerator.Accelerator."""

    def __init__(self, device_type="cpu", backend="gloo", index=0):
        self.device_type = device_type
        self.communication_backend_name = backend
        self._index = index

    def device(self, index=None):
        import torch

        if self.device_type == "cpu":
            return torch.device("cpu")
        return torch.device(self.device_type, self._index if index is None else index)

    def current_device(self):
        return self._index


def _fake_accel(device_type="cpu", backend="gloo"):
    return lambda: _FakeAccel(device_type, backend)


class _Draft(torch.nn.Module):
    def __init__(self, rows=4, hidden=3):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(rows, hidden)
        self.proj = torch.nn.Linear(hidden, hidden, bias=False)

    def get_trainer_kwargs(self, **kwargs):
        return {"ttt_steps": 1, "ttt_step_loss_decay": 1.0, "loss_config": {}}, {}


def _serialized_dspark_config() -> str:
    return json.dumps(
        {
            "speculators_model_type": "dspark",
            "speculators_config": None,
            "aux_hidden_state_layer_ids": [2, 4],
            "block_size": 7,
            "mask_token_id": 3,
            "markov_rank": 2,
            "markov_head_type": "vanilla",
            "enable_confidence_head": True,
            "confidence_head_with_markov": True,
            "sample_from_anchor": True,
            "transformer_layer_config": {
                "model_type": "qwen3",
                "hidden_size": 3,
                "intermediate_size": 6,
                "num_hidden_layers": 1,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "vocab_size": 4,
            },
        }
    )


def _flat_dspark_config() -> dict:
    return {
        "architectures": ["Qwen3DSparkModel"],
        "attention_bias": False,
        "block_size": 7,
        "confidence_head_with_markov": True,
        "dtype": "bfloat16",
        "enable_confidence_head": True,
        "hidden_size": 3,
        "model_type": "qwen3",
        "num_anchors": 512,
        "num_target_layers": 4,
        "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"},
        "target_layer_ids": [1, 3],
        "transformers_version": "5.10.2",
        "vocab_size": 4,
    }


@pytest.mark.unit
def test_generic_target_embedding_loader_reads_pytorch_checkpoint(tmp_path):
    source = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    torch.save({"model.embed_tokens.weight": source}, tmp_path / "pytorch_model.bin")
    model = _Draft()
    args = Namespace(
        draft_target_embedding_path=str(tmp_path),
        draft_target_embedding_key="model.embed_tokens.weight",
        hf_checkpoint=None,
    )

    _load_target_embedding(model, args)

    assert torch.equal(model.embed_tokens.weight, source)


@pytest.mark.unit
def test_architecture_fingerprint_changes_with_parameter_layout():
    assert _architecture_fingerprint(_Draft(rows=4)) != _architecture_fingerprint(_Draft(rows=5))


@pytest.mark.unit
def test_architecture_fingerprint_tracks_feature_layer_ids():
    model = _Draft(rows=4)

    assert _architecture_fingerprint(model, algorithm="eagle3", feature_layer_ids=[1, 17, 32]) != (
        _architecture_fingerprint(model, algorithm="eagle3", feature_layer_ids=[2, 18, 33])
    )
    assert _architecture_fingerprint(model, algorithm="eagle3", feature_layer_ids=[1, 17, 32]) == (
        _architecture_fingerprint(model, algorithm="eagle3", feature_layer_ids=[1, 17, 32])
    )


@pytest.mark.unit
def test_architecture_fingerprint_tracks_algorithm_and_vocab_mapping():
    model = _Draft(rows=4)
    base = _architecture_fingerprint(model, algorithm="eagle3", feature_layer_ids=[1, 2])

    assert _architecture_fingerprint(model, algorithm="dspark", feature_layer_ids=[1, 2]) != base

    model.t2d = torch.tensor([True, False, True, False])
    assert _architecture_fingerprint(model, algorithm="eagle3", feature_layer_ids=[1, 2]) != base


@pytest.mark.unit
def test_actor_colocated_trainer_does_not_join_actor_process_group(monkeypatch):
    import vime.speculative_training.draft_trainer as module

    model = _Draft()
    monkeypatch.setattr(module, "get_accelerator", _fake_accel("cpu", "gloo"))
    # draft_trainer delegates loss-implementation selection to the backend
    # module, which binds get_accelerator in its own namespace.
    import vime.speculative_training.backends.eagle3 as eagle3_module

    monkeypatch.setattr(eagle3_module, "get_accelerator", _fake_accel("cpu", "gloo"))
    monkeypatch.setattr(module, "_load_draft_model", lambda args, device: model)
    monkeypatch.setattr(module, "_load_target_embedding", lambda model, args: None)
    monkeypatch.setattr(module.dist, "get_rank", lambda: pytest.fail("must not query Actor rank"))
    monkeypatch.setattr(module.dist, "get_world_size", lambda: pytest.fail("must not query Actor world size"))
    args = Namespace(
        draft_algorithm="eagle3",
        draft_freeze_embeddings=True,
        draft_vocab_mapping_path=None,
        draft_eagle3_loss_fn="kl_div",
        draft_ttt_length=1,
        draft_temporal_decay=1.0,
        draft_learning_rate=1e-5,
        draft_weight_decay=0.0,
        draft_lr_warmup_steps=0,
        draft_lr_total_steps=1,
        draft_lr_scheduler_type="constant",
        draft_train_interval=1,
        draft_train_steps_per_trigger=1,
        draft_queue_max_samples=4,
        num_rollout=1,
        draft_checkpoint_path=None,
    )

    trainer = ExternalDraftTrainer(args, distributed=False)

    assert trainer.rank == 0
    assert trainer.world_size == 1
    assert trainer.model is model


@pytest.mark.unit
def test_dspark_train_reports_compound_loss_metrics(monkeypatch):

    model = torch.nn.Linear(1, 1, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    trainer = ExternalDraftTrainer.__new__(ExternalDraftTrainer)
    trainer.target_weight_version = "9"
    trainer.algorithm = "dspark"
    trainer.device = torch.device("cpu")
    trainer.device_type = "cpu"
    trainer.world_size = 1
    trainer.model = model
    trainer.algorithm_train_kwargs = {"loss_config": {"ce": (None, 0.1), "tv": (None, 0.9)}}
    trainer.args = Namespace(
        draft_train_steps_per_trigger=2,
        draft_batch_size_per_gpu=1,
        draft_dspark_block_size=2,
        draft_max_grad_norm=1.0,
    )
    trainer.queue = type(
        "Queue",
        (),
        {
            "count": lambda self, version: 1,
            "take": lambda self, version, batch_size, repeat: [object()],
        },
    )()
    trainer.optimizer = optimizer
    trainer.scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    trainer.trainable_parameters = list(model.parameters())
    trainer.optimizer_steps = 0
    trainer.draft_version = 0

    metric_steps = iter(
        [
            (2.0, 1.0, 6.0, 2.0, 3.0, 1.0),
            (4.0, 1.0, 10.0, 2.0, 5.0, 1.0),
        ]
    )

    def compute_loss(model, batch, train_kwargs):
        ce_sum, ce_total, tv_sum, tv_total, confidence_sum, confidence_total = next(metric_steps)
        loss = model.weight.square().sum()
        scalar = loss.detach().new_tensor
        return loss, {
            "loss_sum": loss.detach() * 5,
            "token_count": scalar(5.0),
            "top1_correct": scalar(3.0),
            "top5_correct": scalar(0.0),
            "ce_loss_sum": scalar(ce_sum),
            "ce_loss_total": scalar(ce_total),
            "tv_loss_sum": scalar(tv_sum),
            "tv_loss_total": scalar(tv_total),
            "confidence_loss_sum": scalar(confidence_sum),
            "confidence_loss_total": scalar(confidence_total),
        }

    # The algorithm hooks live in backends.dspark now; the trainer goes through
    # the DraftAlgorithm bundle, so patch the bundle's underlying functions.
    from vime.speculative_training.backends import dspark as dspark_hooks

    monkeypatch.setattr(dspark_hooks, "collate_dspark_samples", lambda *args, **kwargs: {})
    monkeypatch.setattr(dspark_hooks, "compute_dspark_loss", compute_loss)

    result = trainer.train(4)

    assert result["ce_loss"] == pytest.approx(3.0)
    assert result["tv_loss"] == pytest.approx(4.0)
    assert result["confidence_loss"] == pytest.approx(4.0)


@pytest.mark.unit
def test_dspark_publish_includes_synced_frozen_lm_head():
    model = _Draft(rows=4, hidden=3)
    model.embed_tokens.weight.requires_grad_(False)
    model.lm_head = torch.nn.Linear(3, 4, bias=False)
    model.lm_head.weight.requires_grad_(False)
    model.verifier_lm_head = torch.nn.Linear(3, 4, bias=False)
    model.verifier_norm = torch.nn.LayerNorm(3)
    model.confidence_head = torch.nn.Linear(3, 1)
    trainer = ExternalDraftTrainer.__new__(ExternalDraftTrainer)
    trainer.rank = 0
    trainer.draft_version = 2
    trainer.target_weight_version = "9"
    trainer.algorithm = "dspark"
    trainer.args = Namespace(draft_publish_dtype="bf16")
    trainer.model = model
    trainer.architecture_fingerprint = "fingerprint"

    snapshot = trainer.prepare_publish_snapshot()

    assert snapshot["algorithm"] == "dspark"
    names = {name for name, _ in snapshot["named_tensors"]}
    assert "lm_head.weight" in names
    assert "embed_tokens.weight" not in names
    assert "verifier_lm_head.weight" not in names
    assert "verifier_norm.weight" not in names
    assert "verifier_norm.bias" not in names
    tensors = dict(snapshot["named_tensors"])
    assert tensors["lm_head.weight"].dtype == torch.bfloat16
    assert tensors["confidence_head.weight"].dtype == torch.float32
    assert tensors["confidence_head.bias"].dtype == torch.float32


def _dspark_trainer_for_head_check(model, *, head):
    trainer = ExternalDraftTrainer.__new__(ExternalDraftTrainer)
    trainer.rank = 0
    trainer.draft_version = 2
    trainer.target_weight_version = None
    trainer.algorithm = "dspark"
    trainer.args = Namespace(draft_publish_dtype="bf16")
    trainer.model = model
    trainer.architecture_fingerprint = "fingerprint"
    trainer.device = torch.device("cpu")
    trainer.draft_to_target_rows = None
    trainer.draft_vocab_size = None
    trainer.queue = SimpleNamespace(clear_except=lambda version: None)
    trainer.sync_target_lm_head(head, "9")
    return trainer


@pytest.mark.unit
def test_publish_omits_lm_head_aliased_by_the_serving_draft(monkeypatch):
    """Publishing a head the engine aliases to the Target would revert the Target."""

    import vime.speculative_training.draft_trainer as module

    monkeypatch.setattr(module, "sync_speculator_lm_heads", lambda *args, **kwargs: None)
    model = _Draft(rows=4, hidden=3)
    model.embed_tokens.weight.requires_grad_(False)
    model.lm_head = torch.nn.Linear(3, 4, bias=False)
    model.lm_head.weight.requires_grad_(False)
    model.verifier_lm_head = torch.nn.Linear(3, 4, bias=False)
    model.confidence_head = torch.nn.Linear(3, 1)
    head = torch.arange(12, dtype=torch.float32).view(4, 3)
    with torch.no_grad():
        model.lm_head.weight.copy_(head)
    trainer = _dspark_trainer_for_head_check(model, head=head)

    snapshot = trainer.prepare_publish_snapshot()

    names = {name for name, _ in snapshot["named_tensors"]}
    assert trainer.target_lm_head_shared is True
    assert "lm_head.weight" not in names
    assert "confidence_head.weight" in names


@pytest.mark.unit
def test_publish_keeps_an_independent_lm_head(monkeypatch):
    import vime.speculative_training.draft_trainer as module

    monkeypatch.setattr(module, "sync_speculator_lm_heads", lambda *args, **kwargs: None)
    model = _Draft(rows=4, hidden=3)
    model.embed_tokens.weight.requires_grad_(False)
    model.lm_head = torch.nn.Linear(3, 4, bias=False)
    model.lm_head.weight.requires_grad_(False)
    model.verifier_lm_head = torch.nn.Linear(3, 4, bias=False)
    model.confidence_head = torch.nn.Linear(3, 1)
    trainer = _dspark_trainer_for_head_check(model, head=torch.zeros(4, 3))

    snapshot = trainer.prepare_publish_snapshot()

    names = {name for name, _ in snapshot["named_tensors"]}
    assert trainer.target_lm_head_shared is False
    assert "lm_head.weight" in names


@pytest.mark.unit
def test_sync_target_embedding_updates_a_frozen_draft_embedding():
    model = _Draft(rows=4, hidden=3)
    model.embed_tokens.weight.requires_grad_(False)
    trainer = ExternalDraftTrainer.__new__(ExternalDraftTrainer)
    trainer.model = model
    trainer.device = torch.device("cpu")
    weight = torch.arange(12, dtype=torch.float32).view(4, 3)

    trainer.sync_target_embedding(weight, "2")

    assert torch.equal(model.embed_tokens.weight, weight.to(model.embed_tokens.weight.dtype))


@pytest.mark.unit
def test_sync_target_embedding_keeps_a_trainable_draft_embedding():
    model = _Draft(rows=4, hidden=3)
    before = model.embed_tokens.weight.detach().clone()
    trainer = ExternalDraftTrainer.__new__(ExternalDraftTrainer)
    trainer.model = model
    trainer.device = torch.device("cpu")

    trainer.sync_target_embedding(torch.zeros(4, 3), "2")

    assert torch.equal(model.embed_tokens.weight, before)


@pytest.mark.unit
def test_eagle3_publish_restores_vllm_midlayer_layout():
    class _WeightNorm(torch.nn.Module):
        def __init__(self, hidden):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(hidden))

    class _Eagle3Draft(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(4, 3)
            self.fc = torch.nn.Linear(9, 3, bias=False)
            self.layers = torch.nn.ModuleList([torch.nn.ModuleList([torch.nn.Linear(6, 3, bias=False)])])
            self.norm = _WeightNorm(3)
            self.lm_head = torch.nn.Linear(3, 4, bias=False)
            self.verifier_lm_head = torch.nn.Linear(3, 4, bias=False)
            self.verifier_norm = _WeightNorm(3)

    model = _Eagle3Draft()
    model.embed_tokens.weight.requires_grad_(False)
    model.verifier_lm_head.weight.requires_grad_(False)
    model.verifier_norm.weight.requires_grad_(False)
    trainer = ExternalDraftTrainer.__new__(ExternalDraftTrainer)
    trainer.rank = 0
    trainer.draft_version = 2
    trainer.target_weight_version = "9"
    trainer.algorithm = "eagle3"
    trainer.args = Namespace(draft_publish_dtype="bf16")
    trainer.model = model
    trainer.architecture_fingerprint = "fingerprint"

    snapshot = trainer.prepare_publish_snapshot()

    assert snapshot["algorithm"] == "eagle3"
    names = {name for name, _ in snapshot["named_tensors"]}
    assert names == {
        "fc.weight",
        "midlayer.0.weight",
        "norm.weight",
        "lm_head.weight",
    }
    tensors = dict(snapshot["named_tensors"])
    assert tensors["lm_head.weight"].dtype == torch.bfloat16


@pytest.mark.unit
def test_dspark_export_uses_custom_rollout_directory(tmp_path):
    model = _Draft()
    saved_tensors = {}
    source = tmp_path / "original"
    source.mkdir()
    source_config = _flat_dspark_config()
    source_with_runtime_metadata = {**source_config, "_commit_hash": "test-revision"}
    (source / "config.json").write_text(json.dumps(source_with_runtime_metadata), encoding="utf-8")

    def save_pretrained(path, **kwargs):
        assert kwargs["safe_serialization"] is True
        assert kwargs["max_shard_size"] == "100GB"
        saved_tensors.update(
            {name: (tensor.device.type, tensor.is_contiguous()) for name, tensor in kwargs["state_dict"].items()}
        )
        (path / "config.json").write_text(
            _serialized_dspark_config(),
            encoding="utf-8",
        )
        save_file(kwargs["state_dict"], path / "model.safetensors")
        (path / "generation_config.json").write_text("{}", encoding="utf-8")

    model.save_pretrained = save_pretrained
    trainer = ExternalDraftTrainer.__new__(ExternalDraftTrainer)
    trainer.rank = 0
    trainer.algorithm = "dspark"
    trainer.model = model
    trainer.args = Namespace(
        draft_model_path=str(source),
        draft_save_hf=str(tmp_path / "export-{rollout_id}"),
        save_hf=None,
    )

    result = trainer.export_hf_model(7)

    expected = tmp_path / "export-7"
    assert result == str(expected.resolve())
    assert expected.is_dir()
    assert set(saved_tensors) == set(model.state_dict())
    assert all(device == "cpu" and contiguous for device, contiguous in saved_tensors.values())
    saved_state_dict = load_file(expected / "model.safetensors")
    assert set(saved_state_dict) == set(model.state_dict())
    assert all(torch.equal(saved_state_dict[name], value.cpu()) for name, value in model.state_dict().items())
    saved_config = json.loads((expected / "config.json").read_text(encoding="utf-8"))
    assert saved_config == source_config
    # The ownership marker is part of the layout: it lets a later export tell
    # its own output apart from somebody else's directory.
    assert {path.name for path in expected.iterdir()} == {
        "config.json",
        "model.safetensors",
        ".vime_draft_export",
    }
    assert not list(tmp_path.glob(".export-7.tmp-*"))
    assert not list(tmp_path.glob(".export-7.backup-*"))


@pytest.mark.unit
def test_failed_dspark_export_preserves_previous_valid_directory(tmp_path):
    output = tmp_path / "export"
    output.mkdir()
    # A previous export of ours carries the ownership marker, so replacing it is
    # allowed; this test then checks that a *failed* export leaves it untouched.
    (output / ".vime_draft_export").write_text('{"producer": "vime.external_draft"}\n')
    marker = output / "previous-model.bin"
    marker.write_bytes(b"previous weights")
    model = _Draft()
    model.save_pretrained = lambda path, **kwargs: (path / "config.json").write_text(
        '{"speculators_model_type":"dspark"}', encoding="utf-8"
    )
    trainer = ExternalDraftTrainer.__new__(ExternalDraftTrainer)
    trainer.rank = 0
    trainer.algorithm = "dspark"
    trainer.model = model
    trainer.args = Namespace(
        draft_model_path=str(tmp_path / "original"),
        draft_save_hf=str(output),
        save_hf=None,
    )

    with pytest.raises(RuntimeError, match="non-empty model.safetensors"):
        trainer.export_hf_model(2)

    assert marker.read_bytes() == b"previous weights"


@pytest.mark.unit
@pytest.mark.parametrize("collision", ["source", "actor"])
def test_dspark_export_rejects_unsafe_output_directory(tmp_path, collision):
    source = tmp_path / "original"
    source.mkdir()
    model = _Draft()
    model.save_pretrained = lambda *args, **kwargs: pytest.fail("must not overwrite another model")
    trainer = ExternalDraftTrainer.__new__(ExternalDraftTrainer)
    trainer.rank = 0
    trainer.algorithm = "dspark"
    trainer.model = model
    output_template = str(source if collision == "source" else tmp_path / "actor-{rollout_id}")
    trainer.args = Namespace(
        draft_model_path=str(source),
        draft_save_hf=output_template,
        save_hf=output_template if collision == "actor" else None,
    )

    with pytest.raises(ValueError, match="must not overwrite"):
        trainer.export_hf_model(3)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))


@pytest.mark.unit
def test_dspark_export_rejects_unmanaged_directory(tmp_path):
    """An existing directory we did not create must never be replaced."""

    source = tmp_path / "original"
    source.mkdir()
    output = tmp_path / "user-data"
    output.mkdir()
    (output / "notes.txt").write_text("keep me")

    model = _Draft()
    model.save_pretrained = lambda *args, **kwargs: pytest.fail("must not write into user data")
    trainer = ExternalDraftTrainer.__new__(ExternalDraftTrainer)
    trainer.rank = 0
    trainer.algorithm = "dspark"
    trainer.model = model
    trainer.args = Namespace(
        draft_model_path=str(source),
        draft_save_hf=str(output),
        save_hf=None,
    )

    with pytest.raises(ValueError, match="unmanaged directory"):
        trainer.export_hf_model(3)

    assert (output / "notes.txt").read_text() == "keep me", "user data must survive"


@pytest.mark.unit
def test_dspark_export_may_replace_its_own_output(tmp_path):
    """A directory carrying our marker is a previous export and is replaceable."""

    source = tmp_path / "original"
    source.mkdir()
    output = tmp_path / "exported"
    output.mkdir()
    (output / ".vime_draft_export").write_text('{"producer": "vime.external_draft"}\n')
    (output / "stale.txt").write_text("old")

    written = {}

    def fake_save_pretrained(target, state_dict=None, **kwargs):
        written["path"] = Path(str(target))
        (Path(str(target)) / "model.safetensors").write_bytes(b"weights")
        (Path(str(target)) / "config.json").write_text("{}")

    model = _Draft()
    model.save_pretrained = fake_save_pretrained
    trainer = ExternalDraftTrainer.__new__(ExternalDraftTrainer)
    trainer.rank = 0
    trainer.algorithm = "dspark"
    trainer.model = model
    trainer.args = Namespace(
        draft_model_path=str(source),
        draft_save_hf=str(output),
        save_hf=None,
    )

    from unittest import mock

    with mock.patch(
        "vime.speculative_training.draft_trainer.load_draft_checkpoint_config",
        return_value={"architectures": ["Qwen3DSparkModel"]},
    ):
        result = trainer.export_hf_model(3)

    assert result == str(output.resolve())
    assert (output / "model.safetensors").is_file()
    assert (output / ".vime_draft_export").is_file(), "the replacement keeps the marker"
    assert not (output / "stale.txt").exists(), "stale artifacts are pruned"


@pytest.mark.unit
def test_algorithm_registry_contract():
    """Every registered algorithm must satisfy the hook contract."""

    from vime.speculative_training.backends import ALGORITHMS, get_algorithm

    assert set(ALGORITHMS) >= {"dspark", "eagle3"}
    for name in ALGORITHMS:
        alg = get_algorithm(name)
        assert alg.name == name
        for hook in ("train_kwargs", "collate", "compute_loss", "loss_metric_names"):
            assert callable(getattr(alg, hook)), f"{name}.{hook} is not callable"
        # No hook may use None as "meaning everything"; the trainer passes the
        # value straight through to a loop.
        assert isinstance(alg.sync_lm_head_heads, tuple) and alg.sync_lm_head_heads
        assert all(isinstance(head, str) for head in alg.sync_lm_head_heads)
        assert isinstance(alg.extra_published_params, tuple)

    with pytest.raises(ValueError, match="No draft algorithm registered"):
        get_algorithm("dfalsh-typo")


@pytest.mark.unit
def test_dspark_algorithm_syncs_both_lm_heads():
    """DSpark must sync both projections; the hook list is what the trainer uses."""

    from vime.speculative_training.backends import get_algorithm

    heads = get_algorithm("dspark").sync_lm_head_heads
    assert heads == ("lm_head", "verifier_lm_head")


@pytest.mark.unit
def test_eagle3_algorithm_keeps_trainable_lm_head():
    """EAGLE3 owns lm_head itself, so only the verifier head follows the Target."""

    from vime.speculative_training.backends import get_algorithm

    heads = get_algorithm("eagle3").sync_lm_head_heads
    assert heads == ("verifier_lm_head",)


@pytest.mark.unit
@pytest.mark.parametrize("algorithm", ["dspark", "eagle3"])
def test_trainer_sync_passes_hook_heads_to_sync_function(algorithm, monkeypatch):
    """Trainer -> Algorithm -> sync function: the list must arrive intact."""

    import vime.speculative_training.backends.dspark as dspark_hooks
    import vime.speculative_training.draft_trainer as module
    from vime.speculative_training.backends import get_algorithm

    captured = {}

    def fake_sync(model, weight, rows, *, heads):
        captured["heads"] = heads

    monkeypatch.setattr(dspark_hooks, "sync_speculator_lm_heads", fake_sync)
    monkeypatch.setattr(module, "sync_speculator_lm_heads", fake_sync)

    trainer = ExternalDraftTrainer.__new__(ExternalDraftTrainer)
    trainer.algorithm = algorithm
    trainer.model = _Draft()
    trainer.device = torch.device("cpu")
    trainer.draft_to_target_rows = None
    trainer.draft_vocab_size = None
    trainer.queue = SimpleNamespace(clear_except=lambda version: None)
    trainer.target_weight_version = None

    trainer.sync_target_lm_head(torch.zeros(8, 4), "1")

    expected = get_algorithm(algorithm).sync_lm_head_heads
    assert captured["heads"] == expected


@pytest.mark.unit
def test_commit_publish_is_a_noop_without_a_staged_snapshot(monkeypatch):
    """A fresh run reaches the startup commit with nothing staged."""

    import vime.speculative_training.draft_group as module

    monkeypatch.setattr(module.ray, "get", lambda value: value)
    monkeypatch.setattr(module.ray, "put", lambda value: ("object-ref", value))

    actor = _Actor()  # trained_version=0, nothing published
    group = ExternalDraftTrainGroup(Namespace(), Namespace(_actor_handlers=[actor, _Actor()]))
    loop = DraftTrainingLoop(Namespace(draft_save_hf=None), group)
    group.create()

    loop.resume_snapshot()
    assert loop.pending_snapshot is None

    loop.commit_publish(0)  # must not raise
    assert group.last_published_draft_version == -1


@pytest.mark.unit
def test_restore_pairs_the_draft_with_the_actors_committed_round(tmp_path):
    """A crash between the two saves must not pair round 20 with round 19."""
    for round_id in (19, 20):
        draft_checkpoint_for_round(tmp_path, round_id).write_bytes(b"round")
    (tmp_path / "draft_latest.pt").write_bytes(b"stale")

    # The Actor restored at round 21, so it needs the draft saved in round 20 -
    # not the newest file, which is the half-written one from the interrupted run.
    assert select_draft_checkpoint(tmp_path, 20) == draft_checkpoint_for_round(tmp_path, 20)
    assert select_draft_checkpoint(tmp_path, 19) == draft_checkpoint_for_round(tmp_path, 19)


@pytest.mark.unit
def test_restore_refuses_latest_when_the_round_checkpoint_is_missing(tmp_path):
    assert select_draft_checkpoint(tmp_path, 20) is None
    (tmp_path / "draft_latest.pt").write_bytes(b"only")
    with pytest.raises(RuntimeError, match="round 20"):
        select_draft_checkpoint(tmp_path, 20)


@pytest.mark.unit
def test_resume_refuses_a_silently_fresh_draft_when_no_checkpoint_exists(tmp_path):
    with pytest.raises(RuntimeError, match="no external Draft checkpoint"):
        _restore_head_trainer(tmp_path, _DsparkHeadDraft(), expected_round=5)


@pytest.mark.unit
def test_resume_can_explicitly_start_the_draft_from_initial_weights(tmp_path):
    trainer = _restore_head_trainer(tmp_path, _DsparkHeadDraft(), expected_round=5, allow_missing=True)
    assert trainer.last_trained_rollout == -1
    assert trainer.draft_version == 0


class _DsparkHeadDraft(torch.nn.Module):
    """Small DSpark-shaped Draft used by the LM Head ownership tests."""

    def __init__(self, rows=4, hidden=3):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(rows, hidden)
        self.proj = torch.nn.Linear(hidden, hidden, bias=False)
        self.lm_head = torch.nn.Linear(hidden, rows, bias=False)
        self.verifier_lm_head = torch.nn.Linear(hidden, rows, bias=False)
        self.verifier_norm = torch.nn.LayerNorm(hidden)
        self.confidence_head = torch.nn.Linear(hidden, 1)
        for parameter in (
            self.embed_tokens.weight,
            self.lm_head.weight,
            self.verifier_lm_head.weight,
            self.verifier_norm.weight,
            self.verifier_norm.bias,
        ):
            parameter.requires_grad_(False)

    def get_trainer_kwargs(self, **kwargs):
        return {"loss_config": {}}, {}


def _attach_head_optimizer(trainer):
    trainer.optimizer = torch.optim.AdamW([p for p in trainer.model.parameters() if p.requires_grad], lr=1e-5)
    trainer.scheduler = torch.optim.lr_scheduler.LambdaLR(trainer.optimizer, lambda _: 1.0)


def _head_trainer(model, *, checkpoint_path=None, shared=None, draft_version=2, fingerprint="fp"):
    trainer = ExternalDraftTrainer.__new__(ExternalDraftTrainer)
    trainer.rank = 0
    trainer.algorithm = "dspark"
    trainer.device = torch.device("cpu")
    trainer.model = model
    trainer.args = Namespace(
        draft_publish_dtype="bf16",
        draft_checkpoint_path=None if checkpoint_path is None else str(checkpoint_path),
    )
    trainer.draft_version = draft_version
    trainer.published_draft_version = 0
    trainer.target_weight_version = "9"
    trainer.target_lm_head_shared = shared
    trainer.architecture_fingerprint = fingerprint
    trainer.draft_to_target_rows = None
    trainer.draft_vocab_size = None
    trainer.queue = SimpleNamespace(clear_except=lambda version: None)
    trainer.optimizer_steps = 0
    trainer.last_trained_rollout = -1
    _attach_head_optimizer(trainer)
    return trainer


def _restore_head_trainer(
    tmp_path, model, *, expected_round=5, fingerprint="fp", target_path=None, allow_missing=False
):
    trainer = ExternalDraftTrainer.__new__(ExternalDraftTrainer)
    trainer.rank = 0
    trainer.algorithm = "dspark"
    trainer.device = torch.device("cpu")
    trainer.model = model
    trainer.args = Namespace(
        draft_checkpoint_path=str(tmp_path),
        start_rollout_id=int(expected_round) + 1,
        draft_publish_dtype="bf16",
        hf_checkpoint=None if target_path is None else str(target_path),
        draft_target_embedding_key="model.embed_tokens.weight",
        draft_allow_missing_checkpoint=allow_missing,
    )
    trainer.architecture_fingerprint = fingerprint
    trainer.draft_version = 0
    trainer.published_draft_version = -1
    trainer.target_weight_version = None
    trainer.optimizer_steps = 0
    trainer.last_trained_rollout = -1
    trainer.target_lm_head_shared = None
    trainer.draft_to_target_rows = None
    trainer.draft_vocab_size = None
    trainer.queue = SimpleNamespace(clear_except=lambda version: None)
    _attach_head_optimizer(trainer)
    trainer._load_checkpoint_if_present()
    return trainer


@pytest.mark.unit
def test_shared_head_normal_training_leaves_the_target_head_unchanged():
    target_head = torch.arange(12, dtype=torch.float32).reshape(4, 3) + 1.0
    newer_target_head = target_head + 100.0
    model = _DsparkHeadDraft()
    with torch.no_grad():
        model.lm_head.weight.copy_(target_head)
        model.verifier_lm_head.weight.copy_(target_head)
    trainer = _head_trainer(model)

    trainer.sync_target_lm_head(target_head, "9")

    assert trainer.target_lm_head_shared is True
    snapshot = trainer.prepare_publish_snapshot()
    named_tensors = dict(snapshot["named_tensors"])
    assert "lm_head.weight" not in named_tensors
    assert "verifier_lm_head.weight" not in named_tensors
    # Applying the publication to an engine whose Target moved on must leave the
    # fresh Target head alone.
    engine_head = newer_target_head.clone()
    for name, tensor in named_tensors.items():
        if name == "lm_head.weight":
            engine_head.copy_(tensor)
    assert torch.equal(engine_head, newer_target_head)
    assert named_tensors["proj.weight"].device.type == "cpu"

    # An independent Draft head still has to reach the engine.
    independent = _DsparkHeadDraft()
    own_head = target_head + 7.0
    with torch.no_grad():
        independent.lm_head.weight.copy_(own_head)
        independent.verifier_lm_head.weight.copy_(own_head)
    independent_trainer = _head_trainer(independent)
    independent_trainer.sync_target_lm_head(target_head, "9")
    independent_snapshot = independent_trainer.prepare_publish_snapshot()
    independent_tensors = dict(independent_snapshot["named_tensors"])
    assert independent_trainer.target_lm_head_shared is False
    assert torch.equal(
        independent_tensors["lm_head.weight"],
        target_head.to(torch.bfloat16),
    )


@pytest.mark.unit
def test_shared_head_resume_first_publication_leaves_the_target_head_unchanged(tmp_path):
    old_target_head = torch.arange(12, dtype=torch.float32).reshape(4, 3) + 1.0
    newer_target_head = old_target_head + 100.0
    source_model = _DsparkHeadDraft()
    with torch.no_grad():
        source_model.lm_head.weight.copy_(old_target_head)
        source_model.verifier_lm_head.weight.copy_(old_target_head)
    source = _head_trainer(source_model, checkpoint_path=tmp_path, shared=True)
    source.save_checkpoint(5)

    resumed = _restore_head_trainer(tmp_path, _DsparkHeadDraft(), expected_round=5)
    # The first resume publication happens before feature collection exports a
    # Target head; it must not need that path to decide the alias.
    resumed.sync_target_lm_head = lambda *args, **kwargs: pytest.fail(
        "resume publication must not require feature collection"
    )

    assert resumed.target_lm_head_shared is True
    snapshot = resumed.prepare_publish_snapshot()
    named_tensors = dict(snapshot["named_tensors"])
    assert "lm_head.weight" not in named_tensors
    engine_head = newer_target_head.clone()
    for name, tensor in named_tensors.items():
        if name == "lm_head.weight":
            engine_head.copy_(tensor)
    assert torch.equal(engine_head, newer_target_head)


@pytest.mark.unit
def test_independent_head_resume_publishes_the_saved_draft_head(tmp_path):
    draft_head = torch.arange(12, dtype=torch.float32).reshape(4, 3) + 20.0
    target_head = torch.zeros(4, 3)
    source_model = _DsparkHeadDraft()
    with torch.no_grad():
        source_model.lm_head.weight.copy_(draft_head)
    source = _head_trainer(source_model, checkpoint_path=tmp_path, shared=False)
    source.save_checkpoint(5)

    resumed = _restore_head_trainer(tmp_path, _DsparkHeadDraft(), expected_round=5)

    assert resumed.target_lm_head_shared is False
    snapshot = resumed.prepare_publish_snapshot()
    named_tensors = dict(snapshot["named_tensors"])
    assert "lm_head.weight" in named_tensors
    expected = draft_head.to(torch.bfloat16)
    assert torch.equal(named_tensors["lm_head.weight"], expected)
    assert not torch.equal(expected, target_head.to(torch.bfloat16))
    engine_head = target_head.clone()
    engine_head.copy_(named_tensors["lm_head.weight"])
    assert torch.equal(engine_head, expected)


@pytest.mark.unit
def test_resume_establishes_shared_head_ownership_before_feature_collection(monkeypatch, tmp_path):
    import vime.speculative_training.backends.dspark as dspark_hooks
    import vime.speculative_training.draft_trainer as module

    target_head = torch.arange(12, dtype=torch.float32).reshape(4, 3) + 1.0
    source_model = _DsparkHeadDraft()
    with torch.no_grad():
        source_model.lm_head.weight.copy_(target_head)
        source_model.verifier_lm_head.weight.copy_(target_head)
    fingerprint = _architecture_fingerprint(source_model, algorithm="dspark", feature_layer_ids=())
    source = _head_trainer(
        source_model,
        checkpoint_path=tmp_path,
        shared=True,
        fingerprint=fingerprint,
    )
    source.save_checkpoint(5)

    resumed_model = _DsparkHeadDraft()
    args = Namespace(
        draft_algorithm="dspark",
        draft_freeze_embeddings=True,
        draft_vocab_mapping_path=None,
        draft_learning_rate=1e-5,
        draft_weight_decay=0.0,
        draft_lr_warmup_steps=0,
        draft_lr_total_steps=1,
        draft_lr_scheduler_type="constant",
        draft_train_interval=1,
        draft_train_steps_per_trigger=1,
        draft_queue_max_samples=4,
        num_rollout=1,
        draft_checkpoint_path=str(tmp_path),
        start_rollout_id=6,
        draft_model_path="ignored",
        draft_feature_layer_ids=(),
        draft_publish_dtype="bf16",
        draft_target_embedding_key="model.embed_tokens.weight",
        draft_dspark_loss_fn="kl_div",
        draft_dspark_decay_gamma=1.0,
        draft_dspark_max_anchors=4,
        draft_dspark_confidence_head_alpha=0.0,
        draft_dspark_per_position_loss_weight="none",
        draft_dspark_dpace_alpha=0.0,
        hf_checkpoint=None,
    )
    monkeypatch.setattr(module, "_load_draft_model", lambda args, device: resumed_model)
    monkeypatch.setattr(module, "_load_target_embedding", lambda model, args: None)
    monkeypatch.setattr(module, "get_accelerator", _fake_accel("cpu", "gloo"))
    monkeypatch.setattr(dspark_hooks, "get_accelerator", _fake_accel("cpu", "gloo"))

    trainer = ExternalDraftTrainer(args, distributed=False)

    assert trainer.draft_version == 2
    assert trainer.target_lm_head_shared is True
    snapshot = trainer.prepare_publish_snapshot()
    assert snapshot is not None
    assert "lm_head.weight" not in {name for name, _ in snapshot["named_tensors"]}


@pytest.mark.unit
def test_legacy_checkpoint_rebuilds_shared_head_ownership_from_load_time_heads(tmp_path):
    target_head = torch.arange(12, dtype=torch.float32).reshape(4, 3) + 1.0
    target_dir = tmp_path / "target"
    target_dir.mkdir()
    torch.save({"lm_head.weight": target_head}, target_dir / "pytorch_model.bin")
    source_model = _DsparkHeadDraft()
    with torch.no_grad():
        source_model.lm_head.weight.copy_(target_head)
    draft_dir = tmp_path / "draft"
    source = _head_trainer(source_model, checkpoint_path=draft_dir, shared=True)
    source.save_checkpoint(5)
    checkpoint_path = draft_checkpoint_for_round(draft_dir, 5)
    state = torch.load(checkpoint_path, map_location="cpu")
    state.pop("target_lm_head_shared", None)
    torch.save(state, checkpoint_path)

    resumed_model = _DsparkHeadDraft()
    # The resume starts from the original Draft checkpoint, whose head matches
    # the Target checkpoint the serving engine loads.
    with torch.no_grad():
        resumed_model.lm_head.weight.copy_(target_head)
    resumed = _restore_head_trainer(
        draft_dir,
        resumed_model,
        expected_round=5,
        target_path=target_dir,
    )

    assert resumed.target_lm_head_shared is True
    snapshot = resumed.prepare_publish_snapshot()
    assert "lm_head.weight" not in {name for name, _ in snapshot["named_tensors"]}


@pytest.mark.unit
def test_expected_draft_round_prefers_the_actors_restored_round():
    args = Namespace(start_rollout_id=None)
    assert resolve_expected_draft_round(args, 10) == 10
    assert resolve_expected_draft_round(Namespace(start_rollout_id=11), None) == 10
    assert resolve_expected_draft_round(args, None) == -1


@pytest.mark.unit
def test_resumed_draft_loads_the_actors_round_when_a_newer_one_exists(tmp_path):
    draft_checkpoint_for_round(tmp_path, 10).write_bytes(b"")
    draft_checkpoint_for_round(tmp_path, 11).write_bytes(b"")
    (tmp_path / "draft_latest.pt").write_bytes(b"")

    assert select_draft_checkpoint(tmp_path, 10) == draft_checkpoint_for_round(tmp_path, 10)


@pytest.mark.unit
def test_resumed_draft_rejects_a_checkpoint_from_a_newer_round(tmp_path):
    draft_checkpoint_for_round(tmp_path, 11).write_bytes(b"")

    with pytest.raises(RuntimeError, match="round 10"):
        select_draft_checkpoint(tmp_path, 10)


@pytest.mark.unit
def test_fresh_training_has_no_expected_draft_round(tmp_path):
    assert resolve_expected_draft_round(Namespace(start_rollout_id=None), None) == -1
    assert select_draft_checkpoint(tmp_path, -1) is None


@pytest.mark.unit
def test_load_time_head_digest_survives_the_verifier_overwrite():
    model = _DsparkHeadDraft()
    original = model.lm_head.weight.detach().clone()
    capture_load_time_lm_head(model)
    assert model._vime_draft_lm_head_digest == tensor_digest(original)
    assert model._vime_draft_has_own_lm_head is True
    with torch.no_grad():
        model.lm_head.weight.copy_(torch.zeros_like(model.lm_head.weight))
    assert model._vime_draft_lm_head_digest == tensor_digest(original)


@pytest.mark.unit
def test_ownership_uses_the_load_time_head_after_the_factory_overwrite(monkeypatch):
    import vime.speculative_training.draft_trainer as module

    monkeypatch.setattr(module, "sync_speculator_lm_heads", lambda *args, **kwargs: None)
    target_head = torch.zeros(4, 3)
    model = _DsparkHeadDraft()
    with torch.no_grad():
        model.lm_head.weight.copy_(target_head)
    model._vime_draft_lm_head_digest = tensor_digest(torch.ones(4, 3))
    model._vime_draft_has_own_lm_head = True
    trainer = _head_trainer(model, shared=None)

    trainer.sync_target_lm_head(target_head, "9")

    assert trainer.target_lm_head_shared is False
    names = {name for name, _ in trainer.prepare_publish_snapshot()["named_tensors"]}
    assert "lm_head.weight" in names


@pytest.mark.unit
def test_ownership_is_shared_when_the_load_time_head_equals_the_target(monkeypatch):
    import vime.speculative_training.draft_trainer as module

    monkeypatch.setattr(module, "sync_speculator_lm_heads", lambda *args, **kwargs: None)
    target_head = torch.zeros(4, 3)
    model = _DsparkHeadDraft()
    model._vime_draft_lm_head_digest = tensor_digest(target_head)
    model._vime_draft_has_own_lm_head = True
    trainer = _head_trainer(model, shared=None)

    trainer.sync_target_lm_head(target_head, "9")

    assert trainer.target_lm_head_shared is True
    names = {name for name, _ in trainer.prepare_publish_snapshot()["named_tensors"]}
    assert "lm_head.weight" not in names


@pytest.mark.unit
def test_explicit_independent_ownership_publishes_an_equal_head(monkeypatch):
    import vime.speculative_training.draft_trainer as module

    monkeypatch.setattr(module, "sync_speculator_lm_heads", lambda *args, **kwargs: None)
    target_head = torch.zeros(4, 3)
    model = _DsparkHeadDraft()
    with torch.no_grad():
        model.lm_head.weight.copy_(target_head)
    model._vime_draft_lm_head_digest = tensor_digest(target_head)
    model._vime_draft_has_own_lm_head = True
    trainer = _head_trainer(model, shared=False)

    trainer.sync_target_lm_head(target_head, "9")

    assert trainer.target_lm_head_shared is False
    names = {name for name, _ in trainer.prepare_publish_snapshot()["named_tensors"]}
    assert "lm_head.weight" in names


@pytest.mark.unit
def test_reduced_vocab_head_is_published(monkeypatch):
    import vime.speculative_training.draft_trainer as module

    monkeypatch.setattr(module, "sync_speculator_lm_heads", lambda *args, **kwargs: None)
    target_head = torch.zeros(4, 3)
    model = _DsparkHeadDraft()
    model._vime_draft_lm_head_digest = tensor_digest(target_head)
    model._vime_draft_has_own_lm_head = True
    trainer = _head_trainer(model, shared=None)
    trainer.draft_to_target_rows = torch.arange(4)

    trainer.sync_target_lm_head(target_head, "9")

    assert trainer.target_lm_head_shared is False
    names = {name for name, _ in trainer.prepare_publish_snapshot()["named_tensors"]}
    assert "lm_head.weight" in names


@pytest.mark.unit
def test_independent_head_publishes_the_latest_target_version(monkeypatch):
    import vime.speculative_training.draft_trainer as module

    def _sync(raw_model, target_weight, rows, *, heads=()):
        for head in heads:
            getattr(raw_model, head).weight.copy_(target_weight)

    monkeypatch.setattr(module, "sync_speculator_lm_heads", _sync)
    target_v1 = torch.zeros(4, 3)
    target_v2 = torch.full((4, 3), 2.0)
    model = _DsparkHeadDraft()
    model._vime_draft_lm_head_digest = tensor_digest(torch.ones(4, 3))
    model._vime_draft_has_own_lm_head = True
    trainer = _head_trainer(model, shared=False)

    trainer.sync_target_lm_head(target_v1, "1")
    trainer.sync_target_lm_head(target_v2, "2")

    snapshot = dict(trainer.prepare_publish_snapshot()["named_tensors"])
    assert torch.equal(snapshot["lm_head.weight"], target_v2.to(torch.bfloat16))


@pytest.mark.unit
def test_missing_checkpoint_lm_head_is_treated_as_shared(monkeypatch):
    from test_dspark_factory import _args as _dspark_args
    from test_dspark_factory import _install_fake_speculators

    import vime.speculative_training.draft_trainer as module
    from vime.speculative_training.factories import speculators_dspark

    monkeypatch.setattr(module, "sync_speculator_lm_heads", lambda *args, **kwargs: None)
    model, _, _ = _install_fake_speculators(
        monkeypatch,
        loading_info={"missing_keys": ["lm_head.weight"], "mismatched_keys": []},
    )

    built = speculators_dspark.build_model(_dspark_args(), torch.device("cpu"))

    assert built._vime_draft_has_own_lm_head is False
    trainer = _head_trainer(built, shared=None)
    trainer.sync_target_lm_head(torch.zeros(4, 3), "9")
    assert trainer.target_lm_head_shared is True
    names = {name for name, _ in trainer.prepare_publish_snapshot()["named_tensors"]}
    assert "lm_head.weight" not in names


@pytest.mark.unit
def test_checkpoint_lm_head_probe_reads_the_safetensors_header(tmp_path):
    from vime.speculative_training.lm_head_ownership import checkpoint_has_lm_head

    with_lm = tmp_path / "with"
    with_lm.mkdir()
    save_file({"lm_head.weight": torch.zeros(2, 2)}, str(with_lm / "model.safetensors"))
    without_lm = tmp_path / "without"
    without_lm.mkdir()
    save_file({"model.embed_tokens.weight": torch.zeros(2, 2)}, str(without_lm / "model.safetensors"))

    assert checkpoint_has_lm_head(with_lm) is True
    assert checkpoint_has_lm_head(without_lm) is False
    assert checkpoint_has_lm_head(tmp_path / "missing") is None


@pytest.mark.unit
def test_fresh_hf_start_does_not_expect_a_draft_checkpoint(tmp_path):
    hf = tmp_path / "hf"
    hf.mkdir()
    (hf / "config.json").write_text("{}", encoding="utf-8")

    assert restored_rollout_id_from_load(Namespace(load=str(hf)), 0) is None


@pytest.mark.unit
def test_training_checkpoint_passes_the_loaded_round(tmp_path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "latest_checkpointed_iteration.txt").write_text("0", encoding="utf-8")

    assert restored_rollout_id_from_load(Namespace(load=str(ckpt)), 0) == 0
    iter_dir = tmp_path / "iter_0000005"
    iter_dir.mkdir()
    assert restored_rollout_id_from_load(Namespace(load=str(iter_dir)), 5) == 5


@pytest.mark.unit
def test_finetune_from_megatron_weights_does_not_expect_a_draft_checkpoint(tmp_path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "latest_checkpointed_iteration.txt").write_text("0", encoding="utf-8")

    assert restored_rollout_id_from_load(Namespace(load=str(ckpt), finetune=True), 0) is None
    assert restored_rollout_id_from_load(Namespace(load=str(ckpt), finetune=False), 0) == 0


@pytest.mark.unit
def test_resumed_draft_loads_round_zero(tmp_path):
    source = _head_trainer(_DsparkHeadDraft(), checkpoint_path=tmp_path, shared=False)
    source.save_checkpoint(0)

    resumed = _restore_head_trainer(tmp_path, _DsparkHeadDraft(), expected_round=0)

    assert resumed.last_trained_rollout == 0


@pytest.mark.unit
def test_missing_round_with_other_checkpoints_is_an_error(tmp_path):
    draft_checkpoint_for_round(tmp_path, 3).write_bytes(b"old")
    (tmp_path / "draft_latest.pt").write_bytes(b"old")

    with pytest.raises(RuntimeError, match="round 4"):
        _restore_head_trainer(tmp_path, _DsparkHeadDraft(), expected_round=4)


@pytest.mark.unit
def test_missing_round_can_start_from_initial_weights_with_allow_missing(tmp_path):
    draft_checkpoint_for_round(tmp_path, 3).write_bytes(b"old")
    (tmp_path / "draft_latest.pt").write_bytes(b"old")

    trainer = _restore_head_trainer(tmp_path, _DsparkHeadDraft(), expected_round=4, allow_missing=True)

    assert trainer.last_trained_rollout == -1
    assert trainer.draft_version == 0


@pytest.mark.unit
def test_fresh_training_restores_the_latest_draft_when_the_directory_is_reused(tmp_path):
    (tmp_path / "draft_latest.pt").write_bytes(b"old")

    assert select_draft_checkpoint(tmp_path, -1) == tmp_path / "draft_latest.pt"
