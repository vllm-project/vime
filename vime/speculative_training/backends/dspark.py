from __future__ import annotations

import os
from typing import Any

import torch

from vime.utils.accelerator import get_accelerator

from ..feature_schema import DraftFeatureSample
from .base import DraftAlgorithm


# A/B switch for the prediction-semantics mask shift (see collate_dspark_samples).
_SHIFT_TO_PREDICTION = os.environ.get("VIME_DSPARK_SHIFT_MASK", "1") == "1"


def collate_dspark_samples(
    samples: list[DraftFeatureSample],
    device: torch.device | str,
    *,
    block_size: int,
) -> dict[str, torch.Tensor]:
    """Pack independent feature windows into Speculators' single-sequence format."""

    if not samples:
        raise ValueError("Cannot collate an empty DSpark batch")
    if block_size < 2:
        raise ValueError("DSpark block size must be at least 2")

    tensors: dict[str, list[torch.Tensor]] = {
        "input_ids": [],
        "hidden_states": [],
        "loss_mask": [],
        "verifier_last_hidden_states": [],
        "document_ids": [],
        "position_ids": [],
    }
    aux_width = int(samples[0].aux_hidden_states.size(-1))
    final_width = int(samples[0].final_hidden_states.size(-1))
    for document_id, sample in enumerate(samples):
        if sample.algorithm.lower() != "dspark":
            raise ValueError(f"DSpark collator received {sample.algorithm!r} features")
        if sample.aux_hidden_states.size(-1) != aux_width or sample.final_hidden_states.size(-1) != final_width:
            raise ValueError("DSpark batch contains inconsistent hidden sizes")
        if sample.input_ids.numel() <= block_size:
            raise ValueError("DSpark feature window is too short for one draft block")

        # VIME's response mask answers "is token x[i] supervised". Speculators
        # asks a different question of the same tensor: with
        # ``sample_from_anchor=True`` (the DSpark default) the output at position
        # i predicts x[i+1] -- ``dflash/core.py`` gathers the target from
        # ``verifier_last_hidden_states[:, anchored_block_indices]`` -- and it
        # reads ``loss_mask[:, anchored_block_indices]`` for supervision, i.e.
        # M[i] instead of M[i+1]. Shifting once here aligns both uses:
        #   * an anchor at i is kept only when its prediction is supervised,
        #   * supervision for that prediction uses the same value.
        # ``select_anchors`` clears the last ``block_size`` of the packed tensor
        # itself (on a clone), so only document seams need help below.
        token_mask = sample.loss_mask.detach().clone().float()
        if _SHIFT_TO_PREDICTION:
            loss_mask = torch.zeros_like(token_mask)
            loss_mask[:-1] = token_mask[1:]
        else:
            loss_mask = token_mask.clone()
        tensors["input_ids"].append(sample.input_ids.long())
        tensors["hidden_states"].append(sample.aux_hidden_states)
        tensors["loss_mask"].append(loss_mask)
        tensors["verifier_last_hidden_states"].append(sample.final_hidden_states)
        tensors["document_ids"].append(torch.full_like(sample.input_ids, document_id, dtype=torch.long))
        tensors["position_ids"].append(sample.position_ids.long())
        if len(samples) > 1 and document_id != len(samples) - 1:
            # A block anchored near one document's tail would spill into the
            # next document.  Pad each document instead of clearing its tail
            # mask: the pad rows carry loss_mask 0 (never supervised, never an
            # anchor) while the document's own tail rows keep their supervision.
            pad = block_size
            tensors["input_ids"].append(torch.zeros(pad, dtype=torch.long))
            tensors["hidden_states"].append(torch.zeros(pad, aux_width, dtype=sample.aux_hidden_states.dtype))
            tensors["loss_mask"].append(torch.zeros(pad, dtype=torch.float32))
            tensors["verifier_last_hidden_states"].append(
                torch.zeros(pad, final_width, dtype=sample.final_hidden_states.dtype)
            )
            tensors["document_ids"].append(torch.full((pad,), document_id, dtype=torch.long))
            tensors["position_ids"].append(torch.zeros(pad, dtype=torch.long))

    def packed(name: str, dtype: torch.dtype) -> torch.Tensor:
        return torch.cat(tensors[name], dim=0).to(device=device, dtype=dtype).unsqueeze(0).contiguous()

    return {
        "input_ids": packed("input_ids", torch.long),
        "hidden_states": packed("hidden_states", torch.bfloat16),
        "loss_mask": packed("loss_mask", torch.float32),
        "verifier_last_hidden_states": packed("verifier_last_hidden_states", torch.bfloat16),
        "document_ids": packed("document_ids", torch.long),
        "position_ids": packed("position_ids", torch.long),
    }


def dspark_trainer_kwargs(model: torch.nn.Module, args: Any) -> dict[str, Any]:
    resolver = getattr(model, "get_trainer_kwargs", None)
    if not callable(resolver):
        raise TypeError("Speculators DSpark model must implement get_trainer_kwargs()")
    loss_implementation = "eager" if get_accelerator().device_type == "npu" else "fused"
    train_kwargs, _ = resolver(
        loss_fn=str(args.draft_dspark_loss_fn),
        dflash_decay_gamma=float(args.draft_dspark_decay_gamma),
        max_anchors=int(args.draft_dspark_max_anchors),
        confidence_head_alpha=float(args.draft_dspark_confidence_head_alpha),
        per_position_loss_weight=str(args.draft_dspark_per_position_loss_weight),
        dpace_alpha=float(args.draft_dspark_dpace_alpha),
        loss_implementation=loss_implementation,
    )
    if loss_implementation == "eager" and "tv_loss_fn" not in train_kwargs:
        raise RuntimeError(
            "Installed Speculators does not support explicit eager DSpark losses; "
            "rebuild the NPU image from docker/Dockerfile.npu."
        )
    return train_kwargs


def compute_dspark_loss(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    train_kwargs: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Run the native Speculators DSpark forward and normalize metric names for VIME."""

    _, loss, raw_metrics = model(**batch, **train_kwargs)

    reference = loss.detach().new_zeros((), dtype=torch.float32)
    token_count = raw_metrics.get("full_acc_total", batch["loss_mask"].sum())
    top1_correct = raw_metrics.get("full_acc_sum", reference)
    token_count = token_count.detach().float()
    top1_correct = top1_correct.detach().float()
    metrics = {
        "loss_sum": loss.detach().float() * token_count,
        "token_count": token_count,
        "top1_correct": top1_correct,
        "top5_correct": reference,
    }
    for name in (
        "accept_rate_sum",
        "accept_rate_total",
        "accept_len_sum",
        "accept_len_total",
    ):
        value = raw_metrics.get(name)
        if torch.is_tensor(value):
            metrics[name] = value.detach().float()

    # Multi-term Speculators loss configurations report each term as a
    # ``*_loss_sum`` / ``*_loss_total`` pair (for example, ce_loss and
    # tv_loss). Keep this generic so newly supported loss functions are logged
    # without an adapter change. The bare loss_sum is intentionally excluded
    # because VIME weights its total loss by valid tokens above.
    for name, value in raw_metrics.items():
        if not name.endswith("_loss_sum") or not torch.is_tensor(value):
            continue
        total_name = f"{name.removesuffix('_sum')}_total"
        total = raw_metrics.get(total_name)
        if torch.is_tensor(total):
            metrics[name] = value.detach().float()
            metrics[total_name] = total.detach().float()
    return loss, metrics


def sync_speculator_lm_heads(
    model: torch.nn.Module,
    target_weight: torch.Tensor,
    draft_to_target_rows: torch.Tensor | None,
    *,
    heads: tuple[str, ...] = ("lm_head", "verifier_lm_head"),
) -> None:
    """Keep the frozen Speculators heads aligned with the current Target version."""

    selected = target_weight
    if draft_to_target_rows is not None:
        selected = selected.index_select(0, draft_to_target_rows.to(device=selected.device, dtype=torch.long))
    for name in heads:
        head = getattr(model, name, None)
        weight = getattr(head, "weight", None)
        if not torch.is_tensor(weight):
            raise RuntimeError(f"Speculators model does not expose {name}.weight")
        if weight.shape != selected.shape:
            raise ValueError(
                f"Target LM Head shape {tuple(selected.shape)} does not match Speculators {name} {tuple(weight.shape)}"
            )
        with torch.no_grad():
            weight.copy_(selected.to(device=weight.device, dtype=weight.dtype))


def _is_training_only_tensor(name: str) -> bool:
    """Return whether a Speculators tensor has no vLLM DSpark counterpart."""

    parts = name.split(".")
    return "verifier_lm_head" in parts or "verifier_norm" in parts or "t2d" in parts


def _loss_metric_names(kwargs) -> tuple[str, ...]:
    loss_config = kwargs.get("loss_config", {})
    return tuple(sorted(f"{name}_loss" for name in loss_config)) + ("confidence_loss",)


def _rename_published(name: str) -> str | None:
    return None if _is_training_only_tensor(name) else name


def _published_dtype(name: str, default_dtype):
    parts = name.split(".")
    return torch.float32 if "confidence_head" in parts else default_dtype


def _order_published(named_tensors):
    # vllm-ascend's packed broadcast chunks the payload at 1 GiB and calls the
    # engine's load_weights once per chunk; the Qwen3DSpark load_weights rebuilds
    # the fused KV buffers by cat-ing every layer's qkv at the end of each call.
    # Layers not yet broadcast are still on the meta device, so a chunk boundary
    # that materializes only part of the layers makes that cat fail on mixed
    # npu/meta devices. The self_attn tensors of all layers (~53 MB per layer)
    # fit in the first chunk, so putting them first materializes every layer's
    # qkv before the first rebuild; later chunks carry no self_attn and are safe.
    return sorted(named_tensors, key=lambda item: 0 if ".self_attn." in item[0] else 1)


def _late_collate(samples, device, **kwargs):
    # Resolve at call time so a patched module attribute takes effect.
    return collate_dspark_samples(samples, device, **kwargs)


def _late_compute_loss(model, batch, kwargs):
    return compute_dspark_loss(model, batch, kwargs)


def _late_train_kwargs(model, args):
    return dspark_trainer_kwargs(model, args)


ALGORITHM = DraftAlgorithm(
    name="dspark",
    train_kwargs=_late_train_kwargs,
    collate=_late_collate,
    compute_loss=_late_compute_loss,
    loss_metric_names=_loss_metric_names,
    rename_published_tensor=_rename_published,
    published_dtype=_published_dtype,
    order_published_tensors=_order_published,
    extra_published_params=("lm_head.weight",),
    # DSpark owns both projections on the Target side.
    sync_lm_head_heads=("lm_head", "verifier_lm_head"),
    supports_hf_export=True,
)
