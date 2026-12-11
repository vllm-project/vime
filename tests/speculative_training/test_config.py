import json
from argparse import Namespace

import pytest

from vime.speculative_training.config import (
    resolve_feature_layer_ids,
    should_run_draft_interval,
    validate_external_draft_args,
)


def _args(**overrides):
    values = {
        "enable_external_draft_training": True,
        "draft_algorithm": "eagle3",
        "draft_model_path": "/models/eagle3",
        "hf_checkpoint": "/models/target",
        "draft_target_embedding_path": None,
        "draft_target_embedding_key": "model.embed_tokens.weight",
        "draft_num_nodes": 1,
        "draft_num_gpus_per_node": 1,
        "train_backend": "megatron",
        "debug_rollout_only": False,
        "colocate": False,
        "release_train": False,
        "keep_old_actor": False,
        "enable_mtp_training": False,
        "use_routing_replay": False,
        "use_rollout_routing_replay": False,
        "update_weight_mode": "full",
        "update_weight_transport": "nccl",
        "pipeline_model_parallel_size": 1,
        "context_parallel_size": 1,
        "virtual_pipeline_model_parallel_size": 1,
        "vllm_speculative_config": {"method": "eagle3", "model": "/models/eagle3"},
        "num_layers": 32,
        "draft_feature_layer_ids": None,
        "draft_collect_interval": 1,
        "draft_train_interval": 1,
        "draft_publish_interval": 1,
        "draft_train_steps_per_trigger": 2,
        "draft_batch_size_per_gpu": 2,
        "draft_hidden_window_tokens": 64,
        "draft_collection_sample_rate": 1.0,
        "draft_lr_warmup_steps": 0,
        "draft_lr_total_steps": 0,
        "draft_dspark_block_size": None,
        "draft_dspark_max_anchors": 64,
        "draft_dspark_loss_fn": '{"ce": 0.1, "tv": 0.9}',
    }
    values.update(overrides)
    return Namespace(**values)


@pytest.mark.unit
def test_eagle3_layers_default_to_checkpoint_declaration(tmp_path):
    (tmp_path / "config.json").write_text(
        '{"eagle_aux_hidden_state_layer_ids": [1, 17, 32]}', encoding="utf-8"
    )
    assert resolve_feature_layer_ids(
        _args(draft_model_path=str(tmp_path), num_layers=36)
    ) == [1, 17, 32]
    assert not should_run_draft_interval(0, 2)
    assert should_run_draft_interval(1, 2)


@pytest.mark.unit
def test_eagle3_layers_without_declaration_are_rejected(tmp_path):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="eagle_aux_hidden_state_layer_ids"):
        resolve_feature_layer_ids(_args(draft_model_path=str(tmp_path)))


@pytest.mark.unit
def test_dense_dspark_target_layer_ids_are_converted_to_capture_ids(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "architectures": ["Qwen3DSparkModel"],
                "target_layer_ids": [1, 9, 17, 25, 33],
            }
        ),
        encoding="utf-8",
    )
    args = Namespace(
        draft_algorithm="dspark",
        draft_model_path=str(tmp_path),
        draft_feature_layer_ids=None,
        num_layers=36,
    )

    assert resolve_feature_layer_ids(args) == [2, 10, 18, 26, 34]


@pytest.mark.unit
def test_external_draft_validation_resolves_layers(tmp_path):
    (tmp_path / "config.json").write_text(
        '{"eagle_aux_hidden_state_layer_ids": [2, 10, 29]}', encoding="utf-8"
    )
    args = _args(
        draft_model_path=str(tmp_path),
        draft_feature_layer_ids="2,10,29",
        vllm_speculative_config={"method": "eagle3", "model": str(tmp_path)},
    )
    validate_external_draft_args(args)
    assert args.draft_feature_layer_ids == [2, 10, 29]


@pytest.mark.unit
def test_eagle3_validation_adopts_declared_layer_ids(tmp_path):
    (tmp_path / "config.json").write_text(
        '{"eagle_aux_hidden_state_layer_ids": [1, 17, 32]}', encoding="utf-8"
    )
    args = _args(
        draft_model_path=str(tmp_path),
        draft_feature_layer_ids=None,
        num_layers=36,
        vllm_speculative_config={"method": "eagle3", "model": str(tmp_path)},
    )
    validate_external_draft_args(args)
    assert args.draft_feature_layer_ids == [1, 17, 32]


@pytest.mark.unit
def test_eagle3_validation_rejects_undeclared_checkpoint_layers(tmp_path):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    args = _args(
        draft_model_path=str(tmp_path),
        vllm_speculative_config={"method": "eagle3", "model": str(tmp_path)},
    )
    with pytest.raises(ValueError, match="eagle_aux_hidden_state_layer_ids"):
        validate_external_draft_args(args)


@pytest.mark.unit
def test_eagle3_validation_rejects_conflicting_layer_ids(tmp_path):
    (tmp_path / "config.json").write_text(
        '{"eagle_aux_hidden_state_layer_ids": [1, 17, 32]}', encoding="utf-8"
    )
    args = _args(
        draft_model_path=str(tmp_path),
        draft_feature_layer_ids="1,17,33",
        num_layers=36,
        vllm_speculative_config={"method": "eagle3", "model": str(tmp_path)},
    )
    with pytest.raises(ValueError, match="conflicts with the checkpoint's"):
        validate_external_draft_args(args)


@pytest.mark.unit
def test_dspark_validation_uses_qwen_speculators_checkpoint_config(tmp_path):
    (tmp_path / "config.json").write_text(
        '{"speculators_model_type":"dspark","block_size":8,'
        '"aux_hidden_state_layer_ids":[2,14,29],'
        '"transformer_layer_config":{"model_type":"qwen3"}}',
        encoding="utf-8",
    )
    args = _args(
        draft_algorithm="dspark",
        draft_model_path=str(tmp_path),
        draft_feature_layer_ids=None,
        vllm_speculative_config={"method": "dspark", "model": str(tmp_path)},
    )

    validate_external_draft_args(args)

    assert args.draft_feature_layer_ids == [2, 14, 29]
    assert args.draft_dspark_block_size == 8


@pytest.mark.unit
def test_dspark_inference_export_request_activates_trainable_draft(tmp_path):
    (tmp_path / "config.json").write_text(
        '{"speculators_model_type":"dspark","block_size":8,'
        '"aux_hidden_state_layer_ids":[2,14,29],'
        '"transformer_layer_config":{"model_type":"qwen3"}}',
        encoding="utf-8",
    )
    args = _args(
        enable_external_draft_training=False,
        draft_algorithm="eagle3",
        draft_model_path=None,
        draft_save_hf="/exports/dspark-{rollout_id}",
        vllm_speculative_config={"method": "dspark", "model": str(tmp_path)},
        # vime_validate_args computes this before validate_external_draft_args
        # runs; simulate that state so the test covers the real ordering.
        dspark_enabled=True,
    )

    validate_external_draft_args(args)

    assert args.dspark_enabled is False
    assert args.enable_external_draft_training is True
    assert args.draft_algorithm == "dspark"
    assert args.draft_model_path == str(tmp_path)
    assert args.draft_feature_layer_ids == [2, 14, 29]
    assert args.draft_dspark_block_size == 8


@pytest.mark.unit
def test_dspark_missing_local_checkpoint_has_actionable_error(tmp_path):
    missing = tmp_path / "missing-dspark"
    args = _args(
        enable_external_draft_training=False,
        draft_model_path=None,
        draft_save_hf=str(tmp_path / "after"),
        vllm_speculative_config={"method": "dspark", "model": str(missing)},
    )

    with pytest.raises(ValueError, match="does not exist on the VIME driver"):
        validate_external_draft_args(args)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {
                "enable_external_draft_training": False,
                "draft_save_hf": "/exports/draft-{rollout_id}",
            },
            "requires DSpark inference",
        ),
        (
            {
                "enable_external_draft_training": False,
                "draft_model_path": None,
                "draft_save_hf": "/exports/draft-{rollout_id}",
                "vllm_speculative_config": {"method": "dspark"},
            },
            "requires a model",
        ),
    ],
)
def test_invalid_dspark_export_request_is_rejected(overrides, message):
    with pytest.raises(ValueError, match=message):
        validate_external_draft_args(_args(**overrides))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"train_backend": "fsdp"}, "megatron"),
        ({"pipeline_model_parallel_size": 2}, "pipeline"),
        ({"keep_old_actor": True}, "same model copy"),
        ({"vllm_speculative_config": {"method": "mtp"}}, "eagle"),
        ({"update_weight_transport": "disk"}, "nccl"),
    ],
)
def test_external_draft_validation_rejects_unsupported_mvp_modes(override, message):
    with pytest.raises(ValueError, match=message):
        validate_external_draft_args(_args(**override))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("overrides", "flag"),
    [
        ({"draft_model_path": "/models/eagle3"}, "--draft-model-path"),
        (
            {"draft_model_path": None, "draft_checkpoint_path": "/ckpt/draft"},
            "--draft-checkpoint-path",
        ),
        (
            {"draft_model_path": None, "draft_target_embedding_path": "/models/emb"},
            "--draft-target-embedding-path",
        ),
    ],
)
def test_draft_training_flags_without_external_training_are_rejected(overrides, flag):
    """Integrated draft training exists for DSpark only.

    A flag that only makes sense for draft training must not be accepted and then
    silently ignored, because the run would look like it trains a draft while it
    only serves a fixed one.
    """

    args = _args(enable_external_draft_training=False, **overrides)

    with pytest.raises(ValueError) as exc:
        validate_external_draft_args(args)

    message = str(exc.value)
    assert flag in message
    assert "--enable-external-draft-training" in message


@pytest.mark.unit
def test_plain_spec_decoding_without_draft_flags_is_allowed():
    """Serving a fixed draft needs no draft-training flags and must stay valid."""

    args = _args(enable_external_draft_training=False, draft_model_path=None)

    validate_external_draft_args(args)

    assert args.enable_external_draft_training is False


@pytest.mark.unit
def test_external_draft_with_colocate_is_rejected():
    """Both flags are valid alone; the pair is outside the implementation.

    The rejection must name the requirement and the action, and it must happen
    during argument validation rather than after devices and Ray workers exist.
    """

    args = _args(colocate=True)

    with pytest.raises(ValueError) as exc:
        validate_external_draft_args(args)

    message = str(exc.value)
    assert "separate Actor and rollout devices" in message
    assert "Remove --colocate" in message


@pytest.mark.unit
def test_integrated_dspark_with_colocate_passes_this_check(tmp_path):
    """The colocated GPU path must keep working: external training is off here.

    Integrated DSpark owns its Megatron training path and supports colocation, so
    the external-draft validation has nothing to object to.
    """

    (tmp_path / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")
    args = _args(
        enable_external_draft_training=False,
        colocate=True,
        dspark_enabled=True,
        draft_model_path=None,
        vllm_speculative_config={"method": "dspark", "model": str(tmp_path)},
        dspark_pretrained_model=str(tmp_path),
        dspark_intermediate_size=9728,
    )

    validate_external_draft_args(args)

    assert args.colocate is True
    assert args.enable_external_draft_training is False
