"""Megatron hidden/head adapter for the independent full-vocabulary KL kernel."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open

from vime.utils.hidden_states import resolve_hidden_states_batch

from .full_vocab_kl import _vocab_parallel_fused_linear_reverse_kl
from .teacher_head import find_lm_head


def load_teacher_head(checkpoint, local_vocab_size, vocab_size, tp_rank, tp_size, device):
    """Read only this vocabulary shard; autograd owns its GPU lifetime through backward."""
    root = Path(checkpoint)
    config = json.loads((root / "config.json").read_text())
    text_config = config.get("text_config") or config
    if text_config["vocab_size"] != vocab_size or local_vocab_size * tp_size < vocab_size:
        raise ValueError("Teacher/student vocabulary sizes differ")
    path, key = find_lm_head(checkpoint)
    start = tp_rank * local_vocab_size
    valid = max(0, min(local_vocab_size, vocab_size - start))
    with safe_open(path, framework="pt", device="cpu") as handle:
        weight = handle.get_slice(key)
        if weight.get_shape()[0] != vocab_size:
            raise ValueError("Teacher output head rows differ from config vocabulary")
        shard = weight[min(start, vocab_size) : min(start + local_vocab_size, vocab_size)]
    if valid != local_vocab_size:
        padded = shard.new_zeros((local_vocab_size, shard.shape[1]))
        padded[:valid].copy_(shard)
        shard = padded
    return shard.to(device=device), valid


def forward_student_hidden(model, **kwargs):
    module = model
    while hasattr(module, "module"):
        module = module.module
    language_model = getattr(module, "language_model", module)
    if not language_model.post_process:
        return model(**kwargs), None
    weight = (
        language_model.shared_embedding_or_output_weight()
        if language_model.share_embeddings_and_output_weights
        else language_model.output_layer.weight
    )
    language_model.post_process = False
    try:
        return model(**kwargs), weight
    finally:
        language_model.post_process = True


def full_vocab_loss(args, batch, hidden, reduce, student_output_weight):
    from megatron.core import mpu, tensor_parallel

    from .cp_utils import response_ranges_for_microbatch_with_cp
    from .loss import get_responses
    from .teacher_head_step import get_teacher_head_manager

    config = args.distillation
    tp_size = mpu.get_tensor_model_parallel_world_size()
    if tp_size > 1:
        if args.sequence_parallel:
            hidden = tensor_parallel.gather_from_sequence_parallel_region(hidden, tensor_parallel_output_grad=True)
        else:
            hidden = tensor_parallel.copy_to_tensor_model_parallel_region(hidden)
    if hidden.shape[1] == 1:
        hidden = hidden.transpose(0, 1)
    responses = list(
        get_responses(
            hidden,
            args=args,
            unconcat_tokens=batch["unconcat_tokens"],
            total_lengths=batch["total_lengths"],
            response_lengths=batch["response_lengths"],
            apply_temperature=False,
            require_float32=False,
        )
    )
    tp_group = mpu.get_tensor_model_parallel_group() if tp_size > 1 else None
    manager = get_teacher_head_manager(args, hidden.device, student_output_weight.shape[0])
    head_batch = batch.get("_teacher_head_batch")
    prefetched = batch.get("_prefetched_teacher_hidden_states")
    kl_events = getattr(args, "_kl_timing_events", None)

    allgather_cp = bool(getattr(args, "allgather_cp", False)) and mpu.get_context_parallel_world_size() > 1
    mb_ranges = None
    if prefetched is None or allgather_cp:
        mb_ranges = response_ranges_for_microbatch_with_cp(
            batch["total_lengths"],
            batch["response_lengths"],
            allgather_cp=allgather_cp,
            data_pad_size_multiplier=int(getattr(args, "data_pad_size_multiplier", 128)),
        )
    if allgather_cp:
        assert mb_ranges is not None
        chunked_loss_masks = [
            loss_mask[rng[0][0] : rng[0][1]] for loss_mask, rng in zip(batch["loss_masks"], mb_ranges, strict=True)
        ]
        cp_chunk_lengths = [m.size(0) for m in chunked_loss_masks]
        sample_denoms = batch.get("rollout_mask_sums") or [m.sum() for m in batch["loss_masks"]]
        if getattr(args, "calculate_per_token_loss", False):

            def reduce(x: torch.Tensor) -> torch.Tensor:
                return sum(
                    [
                        (x_i * m).sum()
                        for x_i, m in zip(x.split(cp_chunk_lengths, dim=0), chunked_loss_masks, strict=True)
                    ]
                )
        else:

            def reduce(x: torch.Tensor) -> torch.Tensor:
                return sum(
                    [
                        (x_i * m).sum() / torch.clamp_min(denom, 1)
                        for x_i, m, denom in zip(
                            x.split(cp_chunk_lengths, dim=0),
                            chunked_loss_masks,
                            sample_denoms,
                            strict=True,
                        )
                    ]
                )

    resolved_map: dict[int, torch.Tensor] = {}
    if prefetched is None:
        assert mb_ranges is not None
        non_null = [
            (seq_idx, payload, mb_ranges[seq_idx])
            for seq_idx, payload in enumerate(batch["teacher_hidden_states"])
            if payload is not None
        ]
        if non_null:
            resolved_cpu_list, _ = resolve_hidden_states_batch([(p, r) for _, p, r in non_null])
            for (seq_idx, _, _), tensor_cpu in zip(non_null, resolved_cpu_list, strict=True):
                resolved_map[seq_idx] = tensor_cpu.to(hidden.device)

    losses = []
    heads = {}
    for seq_idx, ((student_hidden, _response_tokens), payload, name) in enumerate(
        zip(responses, batch["teacher_hidden_states"], batch["teacher_names"], strict=True)
    ):
        if payload is None:
            if batch["loss_masks"][seq_idx].any():
                raise ValueError("Missing teacher states for a trainable response")
            losses.append(student_hidden.sum(dim=-1) * 0)
            continue
        if name not in heads:
            heads[name] = head_batch.get(name) if head_batch is not None else manager.get(name)
        teacher_head, valid = heads[name]
        teacher_hidden = prefetched[seq_idx] if prefetched is not None else resolved_map[seq_idx]
        result = _vocab_parallel_fused_linear_reverse_kl(
            student_hidden,
            teacher_hidden,
            student_output_weight,
            teacher_head,
            config.temperature,
            valid,
            config.token_chunk_size,
            tp_group,
            tp_size,
            config.kernel,
            head_lease=head_batch.lease() if head_batch is not None else None,
            kl_timing_events=kl_events,
        )
        losses.append(result)

    if head_batch is not None:
        head_batch.seal()

    raw_kl = torch.cat(losses)
    loss = reduce(raw_kl)
    if not heads:
        loss = loss + student_output_weight[:0].sum()
    loss = loss + hidden.sum() * 0
    metrics = {"loss": loss.detach(), "full_vocab_kl": reduce(raw_kl.detach())}
    for teacher in config.teachers:
        contribution = torch.cat(
            [
                part.detach() if name == teacher else torch.zeros_like(part)
                for name, part in zip(batch["teacher_names"], losses, strict=True)
            ]
        )
        weight = torch.cat(
            [
                torch.ones_like(part) if name == teacher else torch.zeros_like(part)
                for name, part in zip(batch["teacher_names"], losses, strict=True)
            ]
        )
        metrics[f"teacher/{teacher}/kl_contribution"] = reduce(contribution)
        metrics[f"teacher/{teacher}/weight"] = reduce(weight)
    return loss, metrics
