from __future__ import annotations

import json
from argparse import Namespace
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

_DRAFT_CONFIG_CACHE_ATTR = "_vime_draft_checkpoint_config"
_DRAFT_CAPTURE_LAYER_ID_KEYS = (
    "aux_hidden_state_layer_ids",
    "eagle_aux_hidden_state_layer_ids",
    "target_hidden_layer_ids",
)

# The four mutually exclusive training modes.  ``training_mode`` is derived
# once from the final CLI + YAML arguments; consumers read it (or the
# compatibility flags derived from it) instead of recomputing the mode from
# the speculative config.
TRAINING_MODE_NORMAL = "normal"
TRAINING_MODE_INTEGRATED_DSPARK = "integrated_dspark"
TRAINING_MODE_EXTERNAL_DSPARK = "external_dspark"
TRAINING_MODE_EXTERNAL_EAGLE3 = "external_eagle3"
_EXTERNAL_MODES = {
    "dspark": TRAINING_MODE_EXTERNAL_DSPARK,
    "eagle3": TRAINING_MODE_EXTERNAL_EAGLE3,
}


def external_draft_enabled(args: Namespace) -> bool:
    return bool(getattr(args, "enable_external_draft_training", False))


def resolve_training_mode(args: Namespace) -> str:
    external = external_draft_enabled(args)

    if external:
        algorithm = str(getattr(args, "draft_algorithm", "eagle3")).lower()
        mode = _EXTERNAL_MODES.get(algorithm)
        if mode is None:
            raise ValueError(f"Unsupported draft algorithm: {algorithm!r}")
    else:
        method = str(_speculative_config(args).get("method", "")).strip().lower()
        mode = TRAINING_MODE_INTEGRATED_DSPARK if method == "dspark" else TRAINING_MODE_NORMAL

    args.training_mode = mode
    args.enable_external_draft_training = external
    args.dspark_enabled = mode == TRAINING_MODE_INTEGRATED_DSPARK
    return mode


def parse_int_list(value: object) -> list[int] | None:
    if value is None:
        return None
    if isinstance(value, int):
        return [int(value)]
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
        if value.startswith("["):
            value = json.loads(value)
        else:
            value = [item.strip() for item in value.split(",") if item.strip()]
    if not isinstance(value, Sequence):
        raise TypeError(f"Expected a list of integers, got {type(value).__name__}")
    result = [int(item) for item in value]
    if len(set(result)) != len(result):
        raise ValueError(f"Draft feature layer ids must be unique, got {result}")
    return result


def _looks_like_local_path(value: str, path: Path) -> bool:
    return path.exists() or path.is_absolute() or PurePosixPath(value).is_absolute() or value.startswith(("./", "../"))


def load_draft_checkpoint_config(args: Namespace) -> dict:
    cached = getattr(args, _DRAFT_CONFIG_CACHE_ATTR, None)
    if isinstance(cached, dict):
        return cached

    model_path = getattr(args, "draft_model_path", None)
    if not model_path:
        return {}
    model_id = str(model_path)
    local_path = Path(model_id).expanduser()
    if _looks_like_local_path(model_id, local_path):
        if not local_path.exists():
            raise ValueError(
                f"DSpark checkpoint path {model_id!r} does not exist on the VIME driver. "
                "Mount the checkpoint at the same path used by the rollout workers, or use a Hugging Face model ID."
            )
        if not local_path.is_dir():
            raise ValueError(f"DSpark checkpoint path {model_id!r} must be a directory")
        config_path = local_path / "config.json"
        if not config_path.is_file():
            raise ValueError(f"DSpark checkpoint directory {model_id!r} does not contain config.json")
        try:
            with config_path.open(encoding="utf-8") as handle:
                value = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Unable to read DSpark checkpoint config {config_path}") from exc
    else:
        try:
            from transformers import PretrainedConfig

            value, _ = PretrainedConfig.get_config_dict(model_id)
        except Exception as exc:
            raise ValueError(
                f"Unable to load config.json for DSpark checkpoint {model_id!r}. "
                "If this is a local checkpoint, pass an existing path visible to the VIME driver."
            ) from exc
    if not isinstance(value, dict):
        raise TypeError(f"Draft config for {model_id!r} must contain a JSON object")
    setattr(args, _DRAFT_CONFIG_CACHE_ATTR, value)
    return value


def _draft_config_value(config: dict, keys: Sequence[str]) -> object | None:
    """Read a DSpark field across Speculators and vLLM checkpoint schemas."""

    for key in keys:
        if config.get(key) is not None:
            return config[key]
    for container_key in ("hf_config", "draft_model_config", "eagle_config"):
        nested = config.get(container_key)
        if isinstance(nested, dict):
            for key in keys:
                if nested.get(key) is not None:
                    return nested[key]
    return None


def eagle3_declared_layer_ids(args: Namespace) -> list[int] | None:
    """Layer ids an EAGLE3 draft checkpoint declares for its fc input features.

    vLLM reads the same field when serving the draft; it is the only source
    of truth shared between the engine and VIME.
    """
    return parse_int_list(
        _draft_config_value(load_draft_checkpoint_config(args), ("eagle_aux_hidden_state_layer_ids",))
    )


def require_eagle3_declared_layer_ids(args: Namespace) -> list[int]:
    """Refuse an EAGLE3 draft whose config does not declare its aux layers.

    Without the field vLLM silently serves with its fallback layers
    [2, num_layers // 2, num_layers - 3], so the engine and Draft training
    would consume different layers than the fc weight was trained on.
    """
    declared = eagle3_declared_layer_ids(args)
    if not declared:
        raise ValueError(
            f"EAGLE3 draft checkpoint {getattr(args, 'draft_model_path', None)!r} must declare "
            "eagle_aux_hidden_state_layer_ids in config.json: vLLM silently serves with its "
            "fallback layers [2, num_layers // 2, num_layers - 3] when the field is missing. "
            'For the AngelSlim Qwen3-4B draft add "eagle_aux_hidden_state_layer_ids": [1, 17, 32].'
        )
    return declared


def resolve_feature_layer_ids(args: Namespace) -> list[int]:
    explicit = parse_int_list(getattr(args, "draft_feature_layer_ids", None))
    num_layers = int(getattr(args, "num_layers", 0) or 0)
    algorithm = str(getattr(args, "draft_algorithm", "eagle3")).lower()
    if explicit is None:
        if algorithm == "dspark":
            draft_config = load_draft_checkpoint_config(args)
            explicit = parse_int_list(_draft_config_value(draft_config, _DRAFT_CAPTURE_LAYER_ID_KEYS))
            if explicit is None:
                dense_target_layer_ids = parse_int_list(_draft_config_value(draft_config, ("target_layer_ids",)))
                if dense_target_layer_ids is not None:
                    # Dense vLLM/DeepSpec DSpark checkpoints store the decoder
                    # layer preceding each captured hidden state.
                    explicit = [layer_id + 1 for layer_id in dense_target_layer_ids]
            if explicit is None:
                if num_layers < 5:
                    raise ValueError(
                        f"DSpark checkpoint {args.draft_model_path!r} config.json does not define any of "
                        f"{[*_DRAFT_CAPTURE_LAYER_ID_KEYS, 'target_layer_ids']}, and the Target layer count "
                        "is unavailable; "
                        "pass --draft-feature-layer-ids explicitly"
                    )
                # Match Speculators' resolve_target_layer_ids default for
                # checkpoints created without an explicit target layer list.
                explicit = [2, num_layers // 2, num_layers - 3]
        else:
            # vLLM serves the draft with the layers declared in its
            # config.json and silently falls back to
            # [2, num_layers // 2, num_layers - 3] when they are missing;
            # adopting the declaration (rather than guessing the same
            # formula) keeps collection on the layers the fc weight was
            # actually trained on.
            explicit = require_eagle3_declared_layer_ids(args)
    normalized = []
    for layer_id in explicit:
        if layer_id < 0:
            if num_layers <= 0:
                raise ValueError("Negative Draft layer ids require --num-layers")
            layer_id += num_layers
        if layer_id < 0 or (num_layers > 0 and layer_id > num_layers):
            raise ValueError(f"Draft feature layer id {layer_id} is outside Target depth {num_layers}")
        normalized.append(layer_id)
    if not normalized or normalized != sorted(set(normalized)):
        raise ValueError("Draft feature layer ids must be unique and strictly increasing")
    return normalized


def resolve_dspark_block_size(args: Namespace) -> int:
    value = getattr(args, "draft_dspark_block_size", None)
    if value is None:
        value = _draft_config_value(load_draft_checkpoint_config(args), ("block_size",))
    if value is None:
        raise ValueError(
            f"DSpark checkpoint {args.draft_model_path!r} config.json does not define block_size; "
            "pass --draft-dspark-block-size explicitly"
        )
    value = int(value)
    if value < 2:
        raise ValueError("DSpark block size must be at least 2")
    return value


def should_run_draft_interval(rollout_id: int, interval: int | None) -> bool:
    if interval is None or int(interval) <= 0:
        return False
    return (int(rollout_id) + 1) % int(interval) == 0


def _speculative_config(args: Namespace) -> dict:
    value = getattr(args, "vllm_speculative_config", None)
    if isinstance(value, str):
        value = json.loads(value)
    return value if isinstance(value, dict) else {}


def _activate_dspark_training_for_export(args: Namespace) -> None:
    """Turn a DSpark inference export request into an explicit training setup."""

    if not getattr(args, "draft_save_hf", None):
        return
    spec_config = _speculative_config(args)
    method = str(spec_config.get("method", "")).strip().lower()
    if method != "dspark":
        # HF draft export is implemented for the DSpark trainer only, so requesting
        # it against another serving method cannot work; say so before the run starts.
        raise ValueError(
            "--draft-save-hf requires DSpark inference (--vllm-speculative-config method=dspark); "
            f"got method={method!r}. Drop the flag to train a draft without exporting it."
        )

    args.enable_external_draft_training = True
    args.draft_algorithm = "dspark"
    if not getattr(args, "draft_model_path", None):
        configured_model = spec_config.get("model")
        if not configured_model:
            raise ValueError(
                "--draft-save-hf with DSpark inference requires a model in --vllm-speculative-config "
                "or --draft-model-path"
            )
        args.draft_model_path = str(configured_model)


_DRAFT_TRAINING_ONLY_FLAGS = (
    "draft_model_path",
    "draft_checkpoint_path",
    "draft_target_embedding_path",
)


def reject_orphan_draft_training_flags(args: Namespace) -> None:
    """Draft-training flags without --enable-external-draft-training do nothing.

    Integrated draft training exists for DSpark only, so a mixture such as
    ``--draft-algorithm eagle3 --draft-checkpoint-path ...`` would otherwise be
    accepted and quietly ignored.
    """

    if external_draft_enabled(args):
        return
    given = [name for name in _DRAFT_TRAINING_ONLY_FLAGS if getattr(args, name, None)]
    if not given:
        return
    flags = ", ".join("--" + name.replace("_", "-") for name in given)
    raise ValueError(
        f"{flags} only take effect together with --enable-external-draft-training. "
        "Integrated draft training is available for DSpark only: serve it with "
        "--vllm-speculative-config method=dspark and set --dspark-pretrained-model. "
        "For EAGLE3 or for external DSpark, also pass --enable-external-draft-training "
        "and --draft-model-path."
    )


def _validate_external_draft_requirements(args: Namespace, algorithm: str) -> None:
    """Validate the basic requirements for external Draft training."""
    if algorithm not in {"eagle3", "dspark"}:
        raise ValueError("External Draft training supports --draft-algorithm=eagle3 or dspark")

    if not getattr(args, "draft_model_path", None):
        raise ValueError("--enable-external-draft-training requires --draft-model-path")

    if not (getattr(args, "draft_target_embedding_path", None) or getattr(args, "hf_checkpoint", None)):
        raise ValueError("External Draft training requires --hf-checkpoint or --draft-target-embedding-path")

    if not str(getattr(args, "draft_target_embedding_key", "") or "").strip():
        raise ValueError("--draft-target-embedding-key must be non-empty")


def _validate_external_draft_limitations(args: Namespace) -> None:
    """Reject configurations not supported by the current implementation."""
    if str(getattr(args, "train_backend", "megatron")) != "megatron":
        raise ValueError("External Draft feature collection currently requires --train-backend=megatron")

    if bool(getattr(args, "debug_rollout_only", False)):
        raise ValueError("External Draft training is unavailable with --debug-rollout-only")

    if bool(getattr(args, "colocate", False)):
        raise ValueError(
            "External draft training requires separate Actor and rollout devices. "
            "Remove --colocate to use external draft training; colocated weight "
            "publication is only available for integrated DSpark."
        )

    if bool(getattr(args, "release_train", False)):
        raise ValueError("The external Draft MVP does not support --release-train")

    if bool(getattr(args, "keep_old_actor", False)):
        raise ValueError(
            "The external Draft MVP does not support --keep-old-actor because hidden states and the "
            "supervising LM Head must come from the same model copy"
        )

    if bool(getattr(args, "enable_mtp_training", False)):
        raise ValueError("External Draft training and inline MTP training cannot be enabled together")

    if bool(getattr(args, "use_routing_replay", False)) or bool(getattr(args, "use_rollout_routing_replay", False)):
        raise ValueError("The external Draft MVP does not yet support MoE routing replay during feature capture")

    if str(getattr(args, "update_weight_mode", "full")) != "full":
        raise ValueError("External Draft publication requires --update-weight-mode=full")

    # Both platforms use "nccl" on the CLI.
    # The accelerator selects NCCL on CUDA and HCCL on Ascend.
    transport = str(getattr(args, "update_weight_transport", "nccl"))
    if transport != "nccl":
        raise ValueError(
            f"External Draft publication requires --update-weight-transport to be 'nccl', got {transport!r}"
        )

    if int(getattr(args, "pipeline_model_parallel_size", 1) or 1) != 1:
        raise ValueError("The external Draft MVP currently requires pipeline model parallel size 1")

    if int(getattr(args, "context_parallel_size", 1) or 1) != 1:
        raise ValueError("The external Draft MVP currently requires context parallel size 1")

    if int(getattr(args, "virtual_pipeline_model_parallel_size", 1) or 1) != 1:
        raise ValueError("The external Draft MVP currently requires virtual pipeline parallel size 1")


def _validate_draft_rollout_config(args: Namespace, algorithm: str) -> None:
    """Ensure training and rollout use compatible Draft configurations."""
    spec_config = _speculative_config(args)
    if not spec_config:
        raise ValueError("External Draft training requires --vllm-speculative-config")

    method = str(spec_config.get("method", "")).strip().lower()
    expected_methods = {"eagle", "eagle3"} if algorithm == "eagle3" else {"dspark"}

    if method not in expected_methods:
        expected = "'eagle' or 'eagle3'" if algorithm == "eagle3" else "'dspark'"
        raise ValueError(f"External {algorithm} training requires vLLM speculative method {expected}")

    configured_model = spec_config.get("model")
    if configured_model and str(configured_model) != str(args.draft_model_path):
        raise ValueError(
            "vLLM speculative model and --draft-model-path must identify the same checkpoint: "
            f"{configured_model!r} != {args.draft_model_path!r}"
        )

    acceptance_method = str(spec_config.get("acceptance_method", "")).strip().lower()
    if acceptance_method in {"typical_acceptance_sampler", "typical", "topk"}:
        raise ValueError("External Draft RL rollout requires a lossless speculative acceptance method")


def _resolve_and_validate_dspark_args(args: Namespace) -> None:
    """Resolve and validate DSpark-specific training parameters."""
    args.draft_dspark_block_size = resolve_dspark_block_size(args)

    if int(getattr(args, "draft_dspark_max_anchors", 0) or 0) <= 0:
        raise ValueError("--draft-dspark-max-anchors must be positive")


def _validate_eagle3_args(args: Namespace) -> None:
    """Ensure EAGLE3 training collects the same features used by the serving engine."""
    layer_ids = args.draft_feature_layer_ids

    # vLLM resolves feature layers from the Draft checkpoint.
    # Training must use the same layers to avoid a silent feature mismatch.
    declared = require_eagle3_declared_layer_ids(args)
    if layer_ids != declared:
        raise ValueError(
            f"--draft-feature-layer-ids {layer_ids} conflicts with the checkpoint's "
            f"eagle_aux_hidden_state_layer_ids {declared} at {args.draft_model_path!r}; "
            "pass the ids the draft was trained on"
        )


def _resolve_draft_export_path(args: Namespace) -> None:
    """Validate the optional HuggingFace export template and normalize its path."""
    draft_save_hf = getattr(args, "draft_save_hf", None)
    if not draft_save_hf:
        return

    try:
        str(draft_save_hf).format(rollout_id=0)
    except (IndexError, KeyError, ValueError) as exc:
        raise ValueError("--draft-save-hf must be a valid path template using only {rollout_id}") from exc

    export_path = Path(str(draft_save_hf)).expanduser()
    if not export_path.is_absolute():
        export_path = Path.cwd() / export_path

    args.draft_save_hf = str(export_path)


def _validate_draft_schedule(args: Namespace) -> None:
    """Validate collection, training, publication and learning-rate schedules."""
    positive_names = (
        "draft_collect_interval",
        "draft_train_interval",
        "draft_publish_interval",
        "draft_train_steps_per_trigger",
        "draft_batch_size_per_gpu",
        "draft_hidden_window_tokens",
        "draft_max_samples_per_rollout_per_dp",
        "draft_max_tokens_per_rollout_per_dp",
    )

    for name in positive_names:
        if int(getattr(args, name, 0) or 0) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")

    # Collection stops once either budget is exhausted.  Both the window and
    # the token budget must cover the minimum sample window, otherwise every
    # candidate is dropped forever and no training features are ever collected.
    algorithm = str(getattr(args, "draft_algorithm", "eagle3")).lower()
    min_window_rows = 3
    if algorithm == "dspark":
        min_window_rows = int(getattr(args, "draft_dspark_block_size", 0) or 0) + 2
    for name in ("draft_hidden_window_tokens", "draft_max_tokens_per_rollout_per_dp"):
        if int(getattr(args, name, 0) or 0) < min_window_rows:
            raise ValueError(
                f"--{name.replace('_', '-')} must be at least {min_window_rows} for {algorithm}: "
                "a smaller value cannot collect even one minimum sample window"
            )

    rate = float(getattr(args, "draft_collection_sample_rate", 1.0))
    if rate <= 0 or rate > 1:
        raise ValueError("--draft-collection-sample-rate must be in (0, 1]")

    # Each training round requires freshly collected features.
    # Otherwise, the effective training interval would become
    # lcm(collect_interval, train_interval), diverging from the LR schedule.
    collect_interval = int(getattr(args, "draft_collect_interval", 1) or 1)
    train_interval = int(getattr(args, "draft_train_interval", 1) or 1)

    if collect_interval > 0 and train_interval % collect_interval != 0:
        raise ValueError(
            "--draft-train-interval must be a multiple of --draft-collect-interval "
            f"(got collect={collect_interval}, train={train_interval}): every training "
            "round needs a fresh feature collection"
        )

    if int(getattr(args, "draft_lr_warmup_steps", 0)) < 0 or int(getattr(args, "draft_lr_total_steps", 0)) < 0:
        raise ValueError("Draft LR warmup and total steps must be non-negative")


def validate_external_draft_args(args: Namespace) -> None:
    """Activate, validate and normalize external Draft settings after CLI and YAML overrides."""
    _activate_dspark_training_for_export(args)
    reject_orphan_draft_training_flags(args)

    if not external_draft_enabled(args):
        return

    algorithm = str(getattr(args, "draft_algorithm", "eagle3")).lower()

    _validate_external_draft_requirements(args, algorithm)
    _validate_external_draft_limitations(args)
    _validate_draft_rollout_config(args, algorithm)

    args.draft_feature_layer_ids = resolve_feature_layer_ids(args)

    if algorithm == "dspark":
        _resolve_and_validate_dspark_args(args)
    elif algorithm == "eagle3":
        _validate_eagle3_args(args)

    _resolve_draft_export_path(args)
    _validate_draft_schedule(args)
