from __future__ import annotations

import hashlib
import inspect
import json
import logging
import math
import os
import re
import shutil
from argparse import Namespace
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from vime.utils.accelerator import get_accelerator
from vime.utils.misc import load_function

from .backends import get_algorithm
from .backends.dspark import sync_speculator_lm_heads
from .config import load_draft_checkpoint_config
from .feature_schema import DraftFeatureSample, VersionedFeatureQueue
from .lm_head_ownership import should_share_target_lm_head, tensor_digest

logger = logging.getLogger(__name__)

# Written into every directory this exporter produces, so a later export can tell
# "my own previous output" (safe to replace) from "someone else's data here"
# (must never be deleted).
_DRAFT_EXPORT_MARKER = ".vime_draft_export"


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if isinstance(model, DistributedDataParallel) else model


def _ensure_safe_export_path(output_path: Path, protected: dict[str, Path]) -> None:
    """Refuse export targets that would replace, contain, or sit inside protected trees.

    ``os.replace`` + ``shutil.rmtree`` on the swapped-out backup means a target
    that merely *contains* a protected directory destroys it, so an equality
    check is not enough.
    """

    output = output_path.resolve()
    for label, raw in protected.items():
        if not raw:
            continue
        other = Path(str(raw)).expanduser().resolve()
        if output == other or output.is_relative_to(other) or other.is_relative_to(output):
            raise ValueError(
                f"--draft-save-hf must not overwrite or contain the {label} directory: " f"{output} vs {other}"
            )


def _cpu_contiguous_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Materialize a portable state dict before a worker writes it to disk.

    In particular, safetensors cannot reliably serialize Ascend NPU storages
    directly.  Keeping the staging tensors on CPU also prevents the saved
    checkpoint from depending on the accelerator device tag.
    """

    return {name: value.detach().to(device="cpu").contiguous() for name, value in model.state_dict().items()}


def _publish_dtype(name: str) -> torch.dtype:
    return {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[name]


# _dspark_training_only_tensor moved to backends.dspark (DraftAlgorithm hook).


def _load_draft_model(args: Namespace, device: torch.device) -> torch.nn.Module:
    factory_path = getattr(args, "draft_model_factory_path", None)
    algorithm = str(getattr(args, "draft_algorithm", "eagle3")).lower()
    builtin_factory = not factory_path and algorithm in ("eagle3", "dspark")
    if builtin_factory:
        factory_path = (
            "vime.speculative_training.factories.speculators_eagle3.build_model"
            if algorithm == "eagle3"
            else "vime.speculative_training.factories.speculators_dspark.build_model"
        )
    if factory_path:
        model = load_function(factory_path)(args, device)
    else:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            args.draft_model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )
    if not isinstance(model, torch.nn.Module):
        raise TypeError("The external Draft model factory must return torch.nn.Module")
    model = model.to(device)
    if builtin_factory:
        return model

    # Custom factories keep a small interface check. The built-in Speculators
    # factories have already validated their concrete model and checkpoint.
    signature = inspect.signature(model.forward)
    accepts_kwargs = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values())
    required = {"input_ids", "hidden_states", "loss_mask"}
    if algorithm in ("dspark", "eagle3"):
        required.update({"verifier_last_hidden_states", "document_ids"})
    missing = required - set(signature.parameters)
    if missing and not accepts_kwargs:
        raise TypeError(
            f"The loaded Draft model is not {algorithm} training compatible; its forward must accept "
            f"{sorted(required)}. Missing {sorted(missing)}. Supply --draft-model-factory-path "
            "for checkpoints without Transformers auto_map training code."
        )
    config = getattr(model, "config", None)
    configured_target_hidden = getattr(config, "target_hidden_size", None)
    transformer_config = getattr(config, "transformer_layer_config", None)
    if configured_target_hidden is None and transformer_config is not None:
        configured_target_hidden = getattr(transformer_config, "hidden_size", None)
    target_hidden = int(getattr(args, "hidden_size", 0) or 0)
    if configured_target_hidden is not None and target_hidden > 0 and int(configured_target_hidden) != target_hidden:
        raise ValueError(
            "Draft checkpoint target_hidden_size does not match the Megatron Target: "
            f"{configured_target_hidden} != {target_hidden}"
        )
    configured_layer_ids = getattr(config, "aux_hidden_state_layer_ids", None)
    configured_aux_count = getattr(config, "num_aux_hidden_states", None)
    if configured_aux_count is None and configured_layer_ids is not None:
        configured_aux_count = len(configured_layer_ids)
    expected_layer_ids = tuple(int(value) for value in args.draft_feature_layer_ids)
    if configured_aux_count is not None and int(configured_aux_count) != len(expected_layer_ids):
        raise ValueError(
            "Draft checkpoint num_aux_hidden_states does not match --draft-feature-layer-ids: "
            f"{configured_aux_count} != {len(expected_layer_ids)}"
        )
    for value in (
        configured_layer_ids,
        getattr(config, "eagle_aux_hidden_state_layer_ids", None),
        getattr(config, "target_hidden_layer_ids", None),
        (
            (getattr(config, "eagle_config", None) or {}).get("target_hidden_layer_ids")
            if isinstance(getattr(config, "eagle_config", None), dict)
            else None
        ),
    ):
        if value is not None:
            configured_layer_ids = tuple(int(item) for item in value)
            break
    if configured_layer_ids is not None:
        target_depth = int(getattr(args, "num_layers", 0) or 0)
        configured_layer_ids = tuple(
            item + target_depth if item < 0 and target_depth > 0 else item for item in configured_layer_ids
        )
        if configured_layer_ids != expected_layer_ids:
            raise ValueError(
                "Draft checkpoint Target layer ids do not match feature collection: "
                f"{configured_layer_ids} != {expected_layer_ids}"
            )
    return model


# Bump when the captured feature semantics change without changing the numbers a
# config reports (for example the state-id vs layer-id convention): a checkpoint
# from before the change must not be restored silently.
_FEATURE_CAPTURE_SEMANTICS_VERSION = 2


def _vocab_mapping_digest(model: torch.nn.Module) -> str:
    """Digest of the t2d/d2t tables: they change which rows mean which tokens."""
    digest = hashlib.sha256()
    for name in ("t2d", "d2t"):
        tensor = getattr(model, name, None)
        if torch.is_tensor(tensor):
            digest.update(name.encode("utf-8"))
            digest.update(tensor.detach().to(device="cpu").contiguous().numpy().tobytes())
    return digest.hexdigest()


def _architecture_fingerprint(
    model: torch.nn.Module,
    *,
    algorithm: str | None = None,
    feature_layer_ids: Sequence[int] = (),
    semantics_version: int = _FEATURE_CAPTURE_SEMANTICS_VERSION,
) -> str:
    config = getattr(model, "config", None)
    config_dict = config.to_dict() if config is not None and hasattr(config, "to_dict") else {}
    identity = {
        "architectures": config_dict.get("architectures"),
        "model_type": config_dict.get("model_type"),
        "hidden_size": config_dict.get("hidden_size"),
        "draft_vocab_size": config_dict.get("draft_vocab_size", config_dict.get("vocab_size")),
        "num_aux_hidden_states": config_dict.get("num_aux_hidden_states"),
        "algorithm": algorithm,
        "feature_layer_ids": [int(value) for value in feature_layer_ids],
        "feature_capture_semantics_version": int(semantics_version),
        "vocab_mapping": _vocab_mapping_digest(model),
        "parameters": [(name, list(parameter.shape)) for name, parameter in model.named_parameters()],
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_checkpoint_tensor(model_path: str, key: str) -> torch.Tensor:
    path = Path(model_path)
    if not path.exists():
        from huggingface_hub import snapshot_download

        path = Path(snapshot_download(repo_id=model_path))

    index_paths = sorted(path.glob("*.safetensors.index.json")) + sorted(path.glob("*.bin.index.json"))
    checkpoint_path = None
    for index_path in index_paths:
        with index_path.open(encoding="utf-8") as handle:
            weight_map = json.load(handle).get("weight_map", {})
        if key in weight_map:
            checkpoint_path = path / weight_map[key]
            break
    if checkpoint_path is None:
        for filename in ("model.safetensors", "pytorch_model.bin"):
            candidate = path / filename
            if candidate.exists():
                checkpoint_path = candidate
                break
    if checkpoint_path is None:
        raise FileNotFoundError(f"Cannot locate Target checkpoint tensor {key!r} under {model_path!r}")
    if checkpoint_path.suffix == ".safetensors":
        from safetensors import safe_open

        with safe_open(checkpoint_path, framework="pt", device="cpu") as handle:
            if key not in handle.keys():
                raise KeyError(f"Target checkpoint {checkpoint_path} does not contain {key!r}")
            return handle.get_tensor(key)
    state = torch.load(checkpoint_path, map_location="cpu")
    if key not in state:
        raise KeyError(f"Target checkpoint {checkpoint_path} does not contain {key!r}")
    return state[key]


def _load_target_lm_head(model_path: str, args: Namespace) -> torch.Tensor:
    """Read the Target LM Head the serving engine loads from a checkpoint.

    Most checkpoints store it as ``lm_head.weight``.  Tied-embedding checkpoints
    omit that key and use the input embedding as the output projection, which is
    also how ``--draft-target-embedding-key`` names the target tensor.
    """

    keys = ["lm_head.weight"]
    embedding_key = str(getattr(args, "draft_target_embedding_key", "model.embed_tokens.weight"))
    if embedding_key and embedding_key not in keys:
        keys.append(embedding_key)
    missing: Exception | None = None
    for key in keys:
        try:
            return _load_checkpoint_tensor(str(model_path), key)
        except (KeyError, FileNotFoundError) as error:
            missing = error
    if missing is not None:
        raise missing
    raise KeyError("Target checkpoint does not expose an LM Head tensor")


def _load_target_embedding(model: torch.nn.Module, args: Namespace) -> None:
    model_path = getattr(args, "draft_target_embedding_path", None) or getattr(args, "hf_checkpoint", None)
    if not model_path:
        raise ValueError("External Draft training requires a Target checkpoint for Draft embedding initialization")
    key = str(getattr(args, "draft_target_embedding_key", "model.embed_tokens.weight"))
    custom_loader = getattr(model, "load_embedding", None)
    if callable(custom_loader):
        custom_loader(model_path, embedding_key=key)
        return
    embedding = getattr(model, "embed_tokens", None)
    if embedding is None:
        nested_model = getattr(model, "model", None)
        embedding = getattr(nested_model, "embed_tokens", None)
    weight = getattr(embedding, "weight", None)
    if not torch.is_tensor(weight):
        raise RuntimeError("External Draft model does not expose embed_tokens.weight or load_embedding()")
    source = _load_checkpoint_tensor(str(model_path), key)
    if source.shape != weight.shape:
        raise ValueError(
            f"Target embedding shape {tuple(source.shape)} does not match Draft embedding {tuple(weight.shape)}"
        )
    with torch.no_grad():
        weight.copy_(source.to(device=weight.device, dtype=weight.dtype))


def draft_checkpoint_for_round(directory: str | Path, rollout_id: int) -> Path:
    """Path of the Draft checkpoint saved alongside Actor round ``rollout_id``."""
    return Path(directory) / f"draft_round_{int(rollout_id):05d}.pt"


def select_draft_checkpoint(
    directory: str | Path, expected_round: int | None, *, allow_missing: bool = False
) -> Path | None:
    """Pick the Draft checkpoint that belongs to the Actor's committed round.

    The Actor and the Draft save on independent schedules, and a crash between
    their two saves leaves ``draft_latest.pt`` one round ahead of the Actor. The
    round-numbered copies survive that window, so the matching one is required
    when the Actor restored at a known round: falling back to
    ``draft_latest.pt`` would pair the Actor with a Draft from another round.
    With ``allow_missing`` the missing round is accepted so the Draft starts
    from its initial weights; it still never loads another round's checkpoint.

    A fresh training start (``expected_round < 0`` or ``None``) restores
    ``draft_latest.pt`` when the directory already has one, for example a Draft
    warmed up by an earlier run using the same ``--draft-checkpoint-path``. The
    rollout handshake rejects a mismatched Actor/Draft pair, so use a new
    directory to start the Draft from its initial weights.
    """
    directory = Path(directory)
    if expected_round is not None and int(expected_round) >= 0:
        candidate = draft_checkpoint_for_round(directory, int(expected_round))
        if candidate.is_file():
            return candidate
        others = sorted(directory.glob("draft_round_*.pt"))
        latest = directory / "draft_latest.pt"
        if others or latest.is_file():
            if allow_missing:
                return None
            available = [path.name for path in others] + ([latest.name] if latest.is_file() else [])
            raise RuntimeError(
                f"External Draft checkpoint for round {int(expected_round)} is missing under {directory}; "
                f"refusing to fall back to {available}, which may belong to another round"
            )
        return None
    latest = directory / "draft_latest.pt"
    return latest if latest.is_file() else None


def resolve_expected_draft_round(args: Namespace, restored_rollout_id: int | None) -> int:
    """Round whose Draft checkpoint belongs to the Actor's committed round.

    The Actor passes the round it actually restored from; ``args.start_rollout_id``
    is only assigned after the Actor has initialized, so it stays as a fallback
    for callers that construct the trainer on their own.
    """
    if restored_rollout_id is not None:
        return int(restored_rollout_id)
    return int(getattr(args, "start_rollout_id", 0) or 0) - 1


def restored_rollout_id_from_load(args: Namespace, loaded_rollout_id: int | None) -> int | None:
    """Rollout the Actor restored from, or None when it starts from initial weights.

    ``load_checkpoint`` reports iteration 0 both for a fresh HuggingFace
    initialization and for a Megatron checkpoint saved at round 0, so the
    checkpoint source decides whether a Draft checkpoint is expected.
    Mirrors ``vime.backends.megatron_utils.checkpoint._is_megatron_checkpoint``
    without importing Megatron from the Draft trainer.
    """
    if loaded_rollout_id is None or getattr(args, "finetune", False):
        return None
    load_path = getattr(args, "load", None)
    if not load_path:
        return None
    path = Path(str(load_path))
    is_training_checkpoint = (path / "latest_checkpointed_iteration.txt").is_file() or bool(
        re.fullmatch(r"iter_\d{7}", path.name)
    )
    return int(loaded_rollout_id) if is_training_checkpoint else None


def _atomic_torch_save(state: dict, path: Path, *, link_from: Path | None = None) -> None:
    # Never overwrite an existing checkpoint in place: latest may share its inode.
    temporary = path.with_name(f".{path.name}.tmp-{uuid4().hex}")
    try:
        if link_from is None:
            torch.save(state, temporary)
        else:
            try:
                os.link(link_from, temporary)
            except OSError as exc:
                logger.warning("Cannot hard-link %s to %s, saving a separate copy: %s", link_from, path, exc)
                temporary = path.with_name(f".{path.name}.tmp-{uuid4().hex}")
                torch.save(state, temporary)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


class ExternalDraftTrainer:
    def __init__(
        self,
        args: Namespace,
        *,
        distributed: bool = True,
        device: Any | None = None,
        restored_rollout_id: int | None = None,
    ) -> None:
        self.args = args
        self.restored_rollout_id = restored_rollout_id
        self.algorithm = str(getattr(args, "draft_algorithm", "eagle3")).lower()
        # The caller may inject a device (CPU tests do); otherwise ask the
        # selected accelerator.  Nothing here branches on the vendor.
        if device is None:
            accel = get_accelerator()
            device = accel.device(accel.current_device())
        self.device = torch.device(device)
        self.device_type = self.device.type
        self.current_device = self.device.index
        # A dedicated Draft group participates in its own torch.distributed
        # process group.  The Actor-colocated mode deliberately runs only on
        # Actor rank zero, even though the surrounding Actor process belongs to
        # a TP process group.  Treat it as a local trainer so Draft backward
        # never enters Actor TP/DDP collectives while the other Actor ranks are
        # idle.
        self.distributed = bool(distributed)
        self.rank = dist.get_rank() if self.distributed else 0
        self.world_size = dist.get_world_size() if self.distributed else 1
        self.model = _load_draft_model(args, self.device)
        raw_model = _unwrap_model(self.model)
        _load_target_embedding(raw_model, args)
        if bool(getattr(args, "draft_freeze_embeddings", True)):
            embedding = getattr(raw_model, "embed_tokens", None)
            if embedding is not None and hasattr(embedding, "weight"):
                embedding.weight.requires_grad_(False)
        mapping_path = getattr(args, "draft_vocab_mapping_path", None)
        if mapping_path:
            if hasattr(raw_model, "load_vocab_mapping"):
                raw_model.load_vocab_mapping(mapping_path)
            else:
                mapping = torch.load(mapping_path, map_location=self.device)
                for name in ("t2d", "d2t"):
                    if name in mapping and hasattr(raw_model, name):
                        getattr(raw_model, name).copy_(mapping[name].to(getattr(raw_model, name).device))
        t2d = getattr(raw_model, "t2d", None)
        self.architecture_fingerprint = _architecture_fingerprint(
            raw_model,
            algorithm=self.algorithm,
            feature_layer_ids=getattr(args, "draft_feature_layer_ids", ()) or (),
        )
        self.draft_to_target_rows = None
        output_layer = getattr(raw_model, "lm_head", None)
        output_weight = getattr(output_layer, "weight", None)
        configured_draft_vocab = getattr(getattr(raw_model, "config", None), "draft_vocab_size", None)
        self.draft_vocab_size = (
            int(output_weight.size(0))
            if torch.is_tensor(output_weight)
            else (int(configured_draft_vocab) if configured_draft_vocab is not None else None)
        )
        if torch.is_tensor(t2d):
            self.draft_to_target_rows = torch.nonzero(t2d.detach().bool(), as_tuple=False).reshape(-1)
            if torch.is_tensor(output_weight) and output_weight.size(0) != self.draft_to_target_rows.numel():
                raise ValueError(
                    "Draft t2d mapping selects a different number of Target rows than the Draft LM Head: "
                    f"{self.draft_to_target_rows.numel()} != {output_weight.size(0)}"
                )
        self.algorithm_train_kwargs = self._alg.train_kwargs(raw_model, args)
        self.trainable_parameters = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        if not self.trainable_parameters:
            raise RuntimeError("External Draft model has no trainable parameters")
        if self.world_size > 1:
            self.model = DistributedDataParallel(
                self.model,
                device_ids=[self.current_device],
                output_device=self.current_device,
            )
        self.optimizer = torch.optim.AdamW(
            self.trainable_parameters,
            lr=float(args.draft_learning_rate),
            weight_decay=float(args.draft_weight_decay),
        )
        warmup_steps = int(getattr(args, "draft_lr_warmup_steps", 0))
        configured_total = int(getattr(args, "draft_lr_total_steps", 0))
        estimated_triggers = max(
            int(getattr(args, "num_rollout", 1) or 1) // int(args.draft_train_interval),
            1,
        )
        total_steps = configured_total or estimated_triggers * int(args.draft_train_steps_per_trigger)

        def lr_multiplier(step: int) -> float:
            if warmup_steps > 0 and step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            if str(getattr(args, "draft_lr_scheduler_type", "constant")) == "constant":
                return 1.0
            progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            progress = min(max(progress, 0.0), 1.0)
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_multiplier)
        self.queue = VersionedFeatureQueue(max_samples=int(args.draft_queue_max_samples))
        self.target_weight_version: str | None = None
        self.optimizer_steps = 0
        self.draft_version = 0
        self.published_draft_version = -1
        self.last_trained_rollout = -1
        self.target_lm_head_shared: bool | None = None
        self._load_checkpoint_if_present()

    def collect(self, payloads: list[dict[str, Any]], expected_version: str) -> int:
        samples = [DraftFeatureSample.from_payload(payload) for payload in payloads]
        return self.queue.add(samples, expected_version=str(expected_version))

    def sync_target_lm_head(self, weight: torch.Tensor, target_version: str) -> None:
        if not torch.is_tensor(weight) or weight.dim() != 2:
            raise ValueError("Target LM Head snapshot must be a two-dimensional tensor")
        if self.draft_to_target_rows is not None:
            if self.draft_to_target_rows.numel() == 0 or int(self.draft_to_target_rows.max().item()) >= weight.size(0):
                raise ValueError("Draft t2d mapping references rows outside the exported Target LM Head")
        elif self.draft_vocab_size is not None:
            if weight.size(0) < self.draft_vocab_size:
                raise ValueError(
                    f"Target LM Head has {weight.size(0)} rows but Draft logits use {self.draft_vocab_size} rows"
                )
            if weight.size(0) > self.draft_vocab_size:
                self.draft_to_target_rows = torch.arange(
                    self.draft_vocab_size,
                    dtype=torch.long,
                    device=self.device,
                )
        target_lm_head_weight = weight.detach().to(device=self.device, dtype=torch.bfloat16).contiguous()
        if getattr(self, "target_lm_head_shared", None) is None:
            self._record_target_lm_head_sharing(target_lm_head_weight)
        sync_speculator_lm_heads(
            _unwrap_model(self.model),
            target_lm_head_weight,
            self.draft_to_target_rows,
            heads=self._alg.sync_lm_head_heads,
        )
        self.target_weight_version = str(target_version)
        self.queue.clear_except(self.target_weight_version)

    def _record_target_lm_head_sharing(self, target_lm_head_weight: torch.Tensor) -> None:
        """Record whether the serving draft aliases the Target LM head.

        vLLM gives the draft the Target's ``lm_head`` when the draft declares no
        head of its own, or when its load-time head equals the Target's.  The
        load-time head is captured by the Speculators factory before
        ``load_verifier_weights()`` replaces it with the verifier copy.  Only
        when the engine aliases the head is publishing the synced copy unsafe:
        it would revert the Target head to the previous Target version.
        """
        raw = _unwrap_model(self.model)
        current = getattr(getattr(raw, "lm_head", None), "weight", None)
        digest = getattr(raw, "_vime_draft_lm_head_digest", None)
        has_own = getattr(raw, "_vime_draft_has_own_lm_head", None)
        if digest is None:
            # Trainers built without the Speculators factories (unit tests,
            # older Draft models) fall back to the in-memory head.
            digest = tensor_digest(current) if torch.is_tensor(current) else None
        if has_own is None:
            has_own = torch.is_tensor(current)
        self.target_lm_head_shared = should_share_target_lm_head(
            has_own_lm_head=bool(has_own),
            draft_digest=digest,
            target_digest=tensor_digest(target_lm_head_weight),
            reduced_vocab=self.draft_to_target_rows is not None,
        )

    def _resolve_target_lm_head_sharing_from_checkpoint(self) -> None:
        """Rebuild the load-time alias decision for a checkpoint that lacks it.

        The Draft model is loaded from ``--draft-model-path`` before the resume
        checkpoint replaces its weights, so this comparison still sees the same
        Draft LM Head the serving engine loaded.  The Target side comes from the
        Target checkpoint the engine starts from; the actor's current LM Head is
        not exported until feature collection, which has not run at the first
        resume publication.  Older Draft checkpoints predate the recorded
        ownership flag; without a verifiable Target reference the first
        publication must fail rather than guess whether the engine aliases the
        heads.
        """

        args = getattr(self, "args", None)
        target_path = getattr(args, "hf_checkpoint", None) or getattr(args, "draft_target_embedding_path", None)
        if not target_path:
            raise RuntimeError(
                "Cannot rebuild the Draft/Target LM Head sharing decision for a checkpoint without "
                "recorded ownership: no Target checkpoint is configured. Set --hf-checkpoint or "
                "--draft-target-embedding-path, or resume from a checkpoint that records target_lm_head_shared."
            )
        try:
            target_weight = _load_target_lm_head(str(target_path), args)
        except Exception as error:  # noqa: BLE001 - convert loader failure into a fail-fast resume error
            raise RuntimeError(
                "Cannot rebuild the Draft/Target LM Head sharing decision for a checkpoint without "
                f"recorded ownership; refusing to publish an unverified head: {error}"
            ) from error
        self._record_target_lm_head_sharing(
            target_weight.detach().to(device=self.device, dtype=torch.bfloat16).contiguous()
        )

    def sync_target_embedding(self, weight: torch.Tensor, target_version: str) -> None:
        """Keep a frozen Draft input embedding aligned with the current Target.

        The Draft embedding starts as a copy of the Target's; it only follows the
        Target when the Draft does not train it itself.
        """
        if not torch.is_tensor(weight) or weight.dim() != 2:
            raise ValueError("Target embedding snapshot must be a two-dimensional tensor")
        raw = _unwrap_model(self.model)
        embedding = getattr(raw, "embed_tokens", None)
        if embedding is None:
            embedding = getattr(getattr(raw, "model", None), "embed_tokens", None)
        target = getattr(embedding, "weight", None)
        if not torch.is_tensor(target):
            return
        if target.requires_grad:
            # The Draft trains its own embedding; the Target copy is only its seed.
            return
        if tuple(target.shape) != tuple(weight.shape):
            raise ValueError(
                f"Target embedding shape {tuple(weight.shape)} does not match Draft embedding {tuple(target.shape)}"
            )
        with torch.no_grad():
            target.copy_(weight.to(device=target.device, dtype=target.dtype))
        self.target_embedding_version = str(target_version)

    def _local_available(self) -> int:
        if self.target_weight_version is None:
            return 0
        return self.queue.count(self.target_weight_version)

    @property
    def _alg(self):
        """Algorithm hooks; resolved lazily so helpers can be unit-tested
        without running the full constructor."""

        cached = self.__dict__.get("_alg_cache")
        if cached is None:
            cached = get_algorithm(str(getattr(self, "algorithm", "eagle3")).lower())
            self.__dict__["_alg_cache"] = cached
        return cached

    def _alg_collate_kwargs(self) -> dict[str, int]:
        """Per-algorithm collate knobs, read from the CLI once per call."""

        if self.algorithm == "dspark":
            return {"block_size": int(self.args.draft_dspark_block_size)}
        return {"ttt_steps": int(self.args.draft_ttt_length)}

    def train(self, rollout_id: int) -> dict[str, float | int | str]:
        if self.target_weight_version is None:
            return {"trained": 0, "reason": "missing_target_head"}
        local_available = torch.tensor(self._local_available(), dtype=torch.long, device=self.device)
        if self.world_size > 1:
            dist.all_reduce(local_available, op=dist.ReduceOp.MIN)
        if int(local_available.item()) <= 0:
            return {"trained": 0, "reason": "no_version_matched_features"}

        self.model.train()
        steps = int(self.args.draft_train_steps_per_trigger)
        batch_size = int(self.args.draft_batch_size_per_gpu)
        loss_sum = 0.0
        token_sum = 0.0
        top1_sum = 0.0
        top5_sum = 0.0
        accept_rate_sum = 0.0
        accept_rate_total = 0.0
        accept_len_sum = 0.0
        accept_len_total = 0.0
        loss_metric_names: tuple[str, ...] = ()
        loss_metric_names = self._alg.loss_metric_names(self.algorithm_train_kwargs)
        loss_metric_sums = dict.fromkeys(loss_metric_names, 0.0)
        loss_metric_totals = dict.fromkeys(loss_metric_names, 0.0)
        grad_norm_sum = 0.0
        successful_steps = 0
        for _ in range(steps):
            samples = self.queue.take(self.target_weight_version, batch_size, repeat=True)
            if not samples:
                break
            batch = self._alg.collate(samples, self.device, **self._alg_collate_kwargs())
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.device_type, dtype=torch.bfloat16):
                loss, metrics = self._alg.compute_loss(self.model, batch, self.algorithm_train_kwargs)

            local_tokens = metrics["token_count"].detach().float()
            global_tokens = local_tokens.clone()
            finite = torch.tensor(
                float(bool(torch.isfinite(loss).item())),
                dtype=torch.float32,
                device=self.device,
            )
            if self.world_size > 1:
                dist.all_reduce(global_tokens, op=dist.ReduceOp.SUM)
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if global_tokens.item() <= 0 or finite.item() <= 0:
                continue
            # DDP averages gradients across ranks. This scale makes that average
            # equal to global loss-sum / global valid-token-count, even when
            # local batches contain different numbers of active tokens.
            loss = loss * local_tokens * self.world_size / global_tokens
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.trainable_parameters,
                float(self.args.draft_max_grad_norm),
            )
            if not torch.isfinite(grad_norm):
                self.optimizer.zero_grad(set_to_none=True)
                continue
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer_steps += 1
            successful_steps += 1
            loss_sum += float(metrics["loss_sum"].item())
            token_sum += float(metrics["token_count"].item())
            top1_sum += float(metrics["top1_correct"].item())
            top5_sum += float(metrics["top5_correct"].item())
            accept_rate_sum += float(metrics.get("accept_rate_sum", loss.new_zeros(())).item())
            accept_rate_total += float(metrics.get("accept_rate_total", loss.new_zeros(())).item())
            accept_len_sum += float(metrics.get("accept_len_sum", loss.new_zeros(())).item())
            accept_len_total += float(metrics.get("accept_len_total", loss.new_zeros(())).item())
            for name in loss_metric_names:
                metric_sum = metrics.get(f"{name}_sum")
                metric_total = metrics.get(f"{name}_total")
                if torch.is_tensor(metric_sum) and torch.is_tensor(metric_total):
                    loss_metric_sums[name] += float(metric_sum.item())
                    loss_metric_totals[name] += float(metric_total.item())
            grad_norm_sum += float(grad_norm.item())

        if self.world_size > 1:
            loss_metric_values = [
                value for name in loss_metric_names for value in (loss_metric_sums[name], loss_metric_totals[name])
            ]
            reduced = torch.tensor(
                [
                    loss_sum,
                    token_sum,
                    top1_sum,
                    top5_sum,
                    accept_rate_sum,
                    accept_rate_total,
                    accept_len_sum,
                    accept_len_total,
                    grad_norm_sum,
                    float(successful_steps),
                    *loss_metric_values,
                ],
                dtype=torch.float64,
                device=self.device,
            )
            dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
            reduced_values = reduced.tolist()
            base_metric_count = 10
            (
                loss_sum,
                token_sum,
                top1_sum,
                top5_sum,
                accept_rate_sum,
                accept_rate_total,
                accept_len_sum,
                accept_len_total,
                grad_norm_sum,
                successful,
            ) = reduced_values[:base_metric_count]
            for index, name in enumerate(loss_metric_names):
                offset = base_metric_count + 2 * index
                loss_metric_sums[name] = reduced_values[offset]
                loss_metric_totals[name] = reduced_values[offset + 1]
            successful_steps = int(successful / self.world_size)
        if successful_steps <= 0:
            return {"trained": 0, "reason": "no_valid_optimizer_step"}
        self.draft_version += 1
        self.last_trained_rollout = int(rollout_id)
        result = {
            "trained": 1,
            "algorithm": self.algorithm,
            "draft_version": self.draft_version,
            "target_weight_version": self.target_weight_version,
            "successful_steps": successful_steps,
            "loss": loss_sum / max(token_sum, 1.0),
            "top1_accuracy": top1_sum / max(token_sum, 1.0),
            "valid_tokens": int(token_sum),
            "grad_norm": grad_norm_sum / max(successful_steps * self.world_size, 1),
            "optimizer_steps": self.optimizer_steps,
            "queue_samples": self.queue.count(self.target_weight_version),
            "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
        }
        if accept_rate_total > 0:
            result["accept_rate"] = accept_rate_sum / accept_rate_total
        if accept_len_total > 0:
            result["expected_accept_length"] = accept_len_sum / accept_len_total
        for name in loss_metric_names:
            if loss_metric_totals[name] > 0:
                result[name] = loss_metric_sums[name] / loss_metric_totals[name]
        return result

    def prepare_publish_snapshot(self, *, device="cpu") -> dict[str, Any] | None:
        if self.rank != 0 or self.draft_version <= 0:
            return None
        dtype = _publish_dtype(str(self.args.draft_publish_dtype))
        raw_model = _unwrap_model(self.model)
        exporter = getattr(raw_model, "export_for_vllm", None)
        if callable(exporter):
            exported = exporter(dtype=dtype, device=device)
            named_tensors = list(exported.items()) if isinstance(exported, dict) else list(exported)
        else:
            extra = self._alg.extra_published_params
            named_tensors = [
                (name, parameter)
                for name, parameter in raw_model.named_parameters()
                if parameter.requires_grad or name in extra
            ]
        normalized_tensors = []
        shared_head_names = (
            {f"{head}.weight" for head in self._alg.sync_lm_head_heads}
            if getattr(self, "target_lm_head_shared", False)
            else set()
        )
        for name, tensor in named_tensors:
            name = str(name)
            if self._alg.rename_published_tensor is not None:
                renamed = self._alg.rename_published_tensor(name)
                if renamed is None:
                    continue
                name = renamed
            if name in shared_head_names:
                # The engine aliases this head to the Target's, so the Target
                # publication already carries it; a snapshot would revert it.
                continue
            if not tensor.is_floating_point():
                tensor_dtype = tensor.dtype
            elif self._alg.published_dtype is not None:
                tensor_dtype = self._alg.published_dtype(name, dtype)
            else:
                tensor_dtype = dtype
            # Same-device .to() can alias live optimizer storage.
            frozen = tensor.detach().to(device=device, dtype=tensor_dtype, copy=True)
            normalized_tensors.append((name, frozen.contiguous()))
        if not normalized_tensors:
            raise RuntimeError("Draft publication snapshot is empty")
        if self._alg.order_published_tensors is not None:
            normalized_tensors = self._alg.order_published_tensors(normalized_tensors)
        return {
            "named_tensors": normalized_tensors,
            "draft_version": str(self.draft_version),
            "trained_against_target_version": str(self.target_weight_version),
            "architecture_fingerprint": self.architecture_fingerprint,
            "algorithm": self.algorithm,
        }

    def save_checkpoint(self, rollout_id: int) -> str | None:
        checkpoint_path = getattr(self.args, "draft_checkpoint_path", None)
        if self.rank != 0 or not checkpoint_path:
            return None
        directory = Path(checkpoint_path)
        directory.mkdir(parents=True, exist_ok=True)
        state = {
            "model": _unwrap_model(self.model).state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "optimizer_steps": self.optimizer_steps,
            "draft_version": self.draft_version,
            "published_draft_version": self.published_draft_version,
            "target_weight_version": self.target_weight_version,
            "rollout_id": int(rollout_id),
            "architecture_fingerprint": self.architecture_fingerprint,
            # The serving engine's Draft/Target alias is decided when it loads
            # the initial checkpoints, so restore it instead of recomputing it
            # from a resumed Draft head that was already synced to the Target.
            "target_lm_head_shared": getattr(self, "target_lm_head_shared", None),
        }
        # Keep the round-numbered copy first: the Actor checkpoints on its own
        # schedule, so a crash between the two saves must still leave the Draft
        # version that belongs to the Actor's committed round on disk.
        round_path = draft_checkpoint_for_round(directory, rollout_id)
        _atomic_torch_save(state, round_path)
        final_path = directory / "draft_latest.pt"
        _atomic_torch_save(state, final_path, link_from=round_path)
        return str(final_path)

    def export_hf_model(self, rollout_id: int) -> str | None:
        """Export the trained DSpark model as a reloadable HuggingFace directory."""

        export_template = getattr(self.args, "draft_save_hf", None)
        if self.rank != 0 or not export_template:
            return None
        if not self._alg.supports_hf_export:
            raise ValueError(f"--draft-save-hf is not implemented for --draft-algorithm={self.algorithm}")

        output_path = Path(str(export_template).format(rollout_id=int(rollout_id))).expanduser()
        actor_export_template = getattr(self.args, "save_hf", None)
        actor_output_path = (
            Path(str(actor_export_template).format(rollout_id=int(rollout_id))).expanduser()
            if actor_export_template
            else None
        )
        _ensure_safe_export_path(
            output_path,
            {
                "original --draft-model-path": Path(str(self.args.draft_model_path)),
                "Actor --save-hf": actor_output_path,
                "--draft-checkpoint-path": (
                    Path(str(self.args.draft_checkpoint_path))
                    if getattr(self.args, "draft_checkpoint_path", None)
                    else None
                ),
                "target model (--hf-checkpoint)": (
                    Path(str(self.args.hf_checkpoint)) if getattr(self.args, "hf_checkpoint", None) else None
                ),
                "Megatron checkpoint (--save)": (
                    Path(str(self.args.save)) if getattr(self.args, "save", None) else None
                ),
                "target embedding (--draft-target-embedding-path)": (
                    Path(str(self.args.draft_target_embedding_path))
                    if getattr(self.args, "draft_target_embedding_path", None)
                    else None
                ),
            },
        )

        raw_model = _unwrap_model(self.model)

        if output_path.exists() and not (output_path / _DRAFT_EXPORT_MARKER).is_file():
            # Only an empty directory or a previous export of ours may be replaced;
            # the swap-and-rmtree below would otherwise delete user data.
            try:
                empty = not any(output_path.iterdir())
            except OSError as error:
                raise ValueError(f"--draft-save-hf target {output_path} is not readable: {error}") from error
            if not empty:
                raise ValueError(
                    f"Refusing to overwrite the unmanaged directory {output_path}: it was not produced by "
                    f"this exporter (missing {_DRAFT_EXPORT_MARKER})"
                )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = output_path.parent / f".{output_path.name}.tmp-{uuid4().hex}"
        backup_path = output_path.parent / f".{output_path.name}.backup-{uuid4().hex}"
        model_state_dict = _cpu_contiguous_state_dict(raw_model)
        logger.info(
            "Saving %s Draft model in HuggingFace format to %s (%s CPU tensors)",
            self.algorithm,
            output_path,
            len(model_state_dict),
        )
        try:
            temporary_path.mkdir(parents=False, exist_ok=False)
            # Stamp ownership first so the marker survives the artifact pruning
            # below and lands in the swapped-in directory.
            (temporary_path / _DRAFT_EXPORT_MARKER).write_text(
                json.dumps({"producer": "vime.external_draft", "rollout_id": int(rollout_id)}) + "\n",
                encoding="utf-8",
            )
            # The state dict is already materialized as contiguous CPU tensors,
            # so safetensors never sees an Ascend storage. Force one unsharded
            # file to match the original two-file DSpark checkpoint layout.
            raw_model.save_pretrained(
                temporary_path,
                state_dict=model_state_dict,
                safe_serialization=True,
                max_shard_size="100GB",
            )
            config_path = temporary_path / "config.json"
            weight_path = temporary_path / "model.safetensors"
            if not weight_path.is_file() or weight_path.stat().st_size == 0:
                raise RuntimeError(
                    "DSpark save_pretrained() did not produce a non-empty model.safetensors at "
                    f"{temporary_path.resolve()}"
                )
            # Training changes weights, not architecture. Keep the original
            # DeepSeek flat config instead of serializing Speculators' nested
            # training config and trying to reconstruct the serving schema.
            saved_config = dict(load_draft_checkpoint_config(self.args))
            saved_config.pop("_commit_hash", None)
            config_path.write_text(
                json.dumps(saved_config, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            marker_path = temporary_path / _DRAFT_EXPORT_MARKER
            for artifact in temporary_path.iterdir():
                if artifact in (config_path, weight_path, marker_path):
                    continue
                if artifact.is_dir() and not artifact.is_symlink():
                    shutil.rmtree(artifact)
                else:
                    artifact.unlink()

            if output_path.exists():
                os.replace(output_path, backup_path)
            try:
                os.replace(temporary_path, output_path)
            except BaseException:
                if backup_path.exists() and not output_path.exists():
                    os.replace(backup_path, output_path)
                raise
            if backup_path.exists():
                shutil.rmtree(backup_path, ignore_errors=True)
        finally:
            model_state_dict.clear()
            if temporary_path.exists():
                shutil.rmtree(temporary_path, ignore_errors=True)
            if backup_path.exists() and output_path.exists():
                shutil.rmtree(backup_path, ignore_errors=True)

        result = str(output_path.resolve())
        logger.info("Successfully saved external Draft model: %s", result)
        return result

    def _load_checkpoint_if_present(self) -> None:
        checkpoint_path = getattr(self.args, "draft_checkpoint_path", None)
        if not checkpoint_path:
            return
        # The Actor restores at its committed round; ask for the Draft version
        # saved in that round rather than whatever happens to be newest.
        expected_round = resolve_expected_draft_round(self.args, getattr(self, "restored_rollout_id", None))
        allow_missing = bool(getattr(self.args, "draft_allow_missing_checkpoint", False))
        path = select_draft_checkpoint(checkpoint_path, expected_round, allow_missing=allow_missing)
        if path is None:
            if expected_round >= 0 and not allow_missing:
                raise RuntimeError(
                    f"The Actor resumes at rollout {expected_round + 1} but no external Draft "
                    f"checkpoint was found under {checkpoint_path!r}. Point --draft-checkpoint-path "
                    "at the joint Draft checkpoint, or pass --draft-allow-missing-checkpoint to "
                    "start the Draft from its initial weights."
                )
            return
        state = torch.load(path, map_location=self.device)
        saved_fingerprint = state.get("architecture_fingerprint")
        if saved_fingerprint is not None and str(saved_fingerprint) != self.architecture_fingerprint:
            raise RuntimeError(
                "External Draft checkpoint architecture does not match the configured model: "
                f"{saved_fingerprint} != {self.architecture_fingerprint}"
            )
        saved_shared = state.get("target_lm_head_shared")
        if saved_shared is not None:
            # An explicit saved ownership wins; only flag configurations that
            # the current serving layout cannot honour.
            shared = bool(saved_shared)
            raw = _unwrap_model(self.model)
            has_own = getattr(raw, "_vime_draft_has_own_lm_head", None)
            if self.draft_to_target_rows is not None and shared:
                logger.warning(
                    "The saved Draft checkpoint records a shared Target LM Head, but the "
                    "current reduced-vocabulary configuration keeps the Draft head separate; "
                    "publishing the Draft head."
                )
                shared = False
            elif has_own is False and not shared:
                logger.warning(
                    "The saved Draft checkpoint records an independent Target LM Head, but the "
                    "Draft model has no head of its own; treating it as shared."
                )
                shared = True
            self.target_lm_head_shared = shared
        elif getattr(self, "target_lm_head_shared", None) is None:
            # Checkpoints written before the ownership flag was persisted still
            # need a decision before their first publication, which can precede
            # feature collection.
            self._resolve_target_lm_head_sharing_from_checkpoint()
        _unwrap_model(self.model).load_state_dict(state["model"], strict=True)
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])
        if "scheduler" in state:
            self.scheduler.load_state_dict(state["scheduler"])
        self.optimizer_steps = int(state.get("optimizer_steps", 0))
        self.draft_version = int(state.get("draft_version", 0))
        # Version the serving engine has confirmed. Persisting it lets a restart
        # tell "trained but never published" apart from "already serving".
        self.published_draft_version = int(state.get("published_draft_version", -1))
        saved_target_version = state.get("target_weight_version")
        self.target_weight_version = None if saved_target_version is None else str(saved_target_version)
        self.last_trained_rollout = int(state.get("rollout_id", -1))
        logger.info("Restored external Draft checkpoint %s at Draft version %s", path, self.draft_version)
