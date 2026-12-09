"""Chunked exact KL(student || teacher), with vocabulary-parallel normalization.

This numerical primitive is independent of teacher transport and rollout scheduling.
It returns temperature**2-scaled per-token losses; callers apply their loss mask.
"""

import math

import torch
import torch.distributed as dist
import torch.nn.functional as F


def _local_reverse_kl_stats(
    student_scaled_logits: torch.Tensor,
    teacher_scaled_logits: torch.Tensor,
    valid_local_vocab_size: int,
) -> torch.Tensor:
    """Return numerically stable sufficient statistics for one vocab shard."""
    if student_scaled_logits.ndim != 2 or teacher_scaled_logits.ndim != 2:
        raise ValueError("reverse KL logits must be two-dimensional [tokens, local_vocab].")
    if student_scaled_logits.shape != teacher_scaled_logits.shape:
        raise ValueError(
            f"Student and teacher local logits must have matching shapes: "
            f"{student_scaled_logits.shape} != {teacher_scaled_logits.shape}."
        )
    local_vocab_size = student_scaled_logits.shape[1]
    if not 0 <= valid_local_vocab_size <= local_vocab_size:
        raise ValueError(
            f"valid_local_vocab_size must be in [0, {local_vocab_size}], got {valid_local_vocab_size}."
        )
    num_tokens = student_scaled_logits.shape[0]
    if valid_local_vocab_size == 0:
        minus_inf = student_scaled_logits.new_full((num_tokens,), -torch.inf)
        zeros = student_scaled_logits.new_zeros((num_tokens,))
        return torch.stack((minus_inf, zeros, minus_inf, zeros, zeros), dim=-1)
    student_valid = student_scaled_logits[:, :valid_local_vocab_size]
    teacher_valid = teacher_scaled_logits[:, :valid_local_vocab_size]
    student_max = student_valid.max(dim=-1).values
    teacher_max = teacher_valid.max(dim=-1).values
    student_exp = (student_valid - student_max.unsqueeze(-1)).exp()
    teacher_exp = (teacher_valid - teacher_max.unsqueeze(-1)).exp()
    student_sum_exp = student_exp.sum(dim=-1)
    teacher_sum_exp = teacher_exp.sum(dim=-1)
    weighted_logit_difference = (student_exp * (student_valid - teacher_valid)).sum(dim=-1)
    return torch.stack(
        (student_max, student_sum_exp, teacher_max, teacher_sum_exp, weighted_logit_difference),
        dim=-1,
    )


def _merge_reverse_kl_stats(
    gathered_stats: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Merge ``[tp, tokens, 5]`` local statistics into exact global KL."""
    if gathered_stats.ndim != 3 or gathered_stats.shape[-1] != 5:
        raise ValueError(
            f"Expected gathered stats with shape [tp, tokens, 5], got {gathered_stats.shape}."
        )
    student_local_max = gathered_stats[..., 0]
    student_local_sum_exp = gathered_stats[..., 1]
    teacher_local_max = gathered_stats[..., 2]
    teacher_local_sum_exp = gathered_stats[..., 3]
    local_weighted_difference = gathered_stats[..., 4]
    student_max = student_local_max.max(dim=0).values
    teacher_max = teacher_local_max.max(dim=0).values
    student_rescale = torch.where(
        torch.isfinite(student_local_max),
        (student_local_max - student_max.unsqueeze(0)).exp(),
        torch.zeros_like(student_local_max),
    )
    teacher_rescale = torch.where(
        torch.isfinite(teacher_local_max),
        (teacher_local_max - teacher_max.unsqueeze(0)).exp(),
        torch.zeros_like(teacher_local_max),
    )
    student_sum_exp = (student_local_sum_exp * student_rescale).sum(dim=0)
    teacher_sum_exp = (teacher_local_sum_exp * teacher_rescale).sum(dim=0)
    weighted_difference = (local_weighted_difference * student_rescale).sum(dim=0)
    student_expected_difference = weighted_difference / student_sum_exp
    reverse_kl = (
        student_expected_difference
        - student_max
        - student_sum_exp.log()
        + teacher_max
        + teacher_sum_exp.log()
    )
    return (reverse_kl, student_max, student_sum_exp, student_expected_difference)


def _gather_reverse_kl_stats(local_stats: torch.Tensor, tp_group, tp_world_size: int) -> torch.Tensor:
    """Gather all token statistics with exactly one collective per call."""
    if tp_world_size <= 0:
        raise ValueError(f"tp_world_size must be positive, got {tp_world_size}.")
    if tp_world_size == 1:
        return local_stats.unsqueeze(0)
    gathered = torch.empty(
        (tp_world_size * local_stats.shape[0], local_stats.shape[1]),
        dtype=local_stats.dtype,
        device=local_stats.device,
    )
    dist.all_gather_into_tensor(gathered, local_stats.contiguous(), group=tp_group)
    return gathered.view(tp_world_size, local_stats.shape[0], local_stats.shape[1])


def _reverse_kl_accumulation_dtype(*tensors: torch.Tensor) -> torch.dtype:
    """Use FP32 for training dtypes while retaining FP64 for reference tests."""
    return (
        torch.float64
        if any(tensor.dtype == torch.float64 for tensor in tensors)
        else torch.float32
    )


def _student_weight_fp32_main_grad(student_weight: torch.Tensor) -> torch.Tensor | None:
    """Return the MCore FP32 main-grad buffer when fused accumulation is safe."""
    main_grad = getattr(student_weight, "main_grad", None)
    is_compatible = (
        isinstance(main_grad, torch.Tensor)
        and hasattr(student_weight, "grad_added_to_main_grad")
        and student_weight.is_cuda
        and (student_weight.dtype in (torch.float16, torch.bfloat16))
        and (main_grad.dtype == torch.float32)
        and (main_grad.shape == student_weight.shape)
        and (main_grad.device == student_weight.device)
    )
    return main_grad if is_compatible else None


def _accumulate_wgrad_fp32(
    hidden: torch.Tensor, grad_logits: torch.Tensor, main_grad: torch.Tensor
) -> None:
    """Run the same BF16/FP16-input, FP32-accumulating wgrad GEMM as MCore."""
    try:
        import fused_weight_gradient_mlp_cuda
    except (ImportError, ModuleNotFoundError) as error:
        raise RuntimeError(
            "FP32 full-vocabulary wgrad accumulation requires Megatron's fused_weight_gradient_mlp_cuda extension."
        ) from error
    fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp32(
        hidden.contiguous(), grad_logits.contiguous(), main_grad
    )


def _mcore_dummy_wgrad(student_weight: torch.Tensor) -> torch.Tensor:
    """Return MCore's reusable dummy buffer, with a safe fallback without TE."""
    zero = getattr(student_weight, "zero_out_wgrad", False)
    try:
        from transformer_engine.pytorch.module.base import get_dummy_wgrad
    except (ImportError, ModuleNotFoundError):
        return (
            torch.zeros_like(student_weight)
            if zero
            else torch.empty_like(student_weight)
        )
    if zero:
        return get_dummy_wgrad(list(student_weight.shape), student_weight.dtype, zero=True)
    return get_dummy_wgrad(list(student_weight.shape), student_weight.dtype)


def _resolve_full_vocab_implementation(
    implementation: str, *tensors: torch.Tensor
) -> tuple[bool, object | None]:
    """Resolve the explicit Torch/Triton selection without importing Triton for Torch jobs."""
    if implementation not in ("torch", "triton"):
        raise ValueError(f"implementation must be torch or triton, got {implementation}.")
    if implementation == "torch":
        return (False, None)
    supported_dtypes = (torch.float16, torch.bfloat16, torch.float32)
    tensors_supported = all(
        tensor.is_cuda and tensor.dtype in supported_dtypes for tensor in tensors
    )
    if not tensors_supported:
        raise ValueError(
            "The Triton full-vocabulary kernel requires CUDA FP16, BF16, or FP32 tensors."
        )
    try:
        from .kernels import full_vocab_distillation as triton_kernels
    except (ImportError, ModuleNotFoundError) as error:
        raise RuntimeError(
            "The Triton full-vocabulary kernel was requested but Triton could not be imported."
        ) from error
    return (True, triton_kernels)


class _VocabParallelFusedLinearReverseKL(torch.autograd.Function):
    """TP-aware fused-linear exact reverse KL with Torch or Triton statistics kernels."""

    @staticmethod
    def forward(
        ctx,
        student_hidden: torch.Tensor,
        teacher_hidden: torch.Tensor,
        student_weight: torch.Tensor,
        teacher_weight: torch.Tensor,
        temperature: float,
        valid_local_vocab_size: int,
        block_size: int,
        tp_group,
        tp_world_size: int,
        implementation: str,
        head_lease,
        kl_timing_events=None,
    ) -> torch.Tensor:
        fwd_start = None
        if kl_timing_events is not None and student_hidden.is_cuda:
            fwd_start = torch.cuda.Event(enable_timing=True)
            fwd_start.record(torch.cuda.current_stream(student_hidden.device))
        use_triton, triton_kernels = _resolve_full_vocab_implementation(
            implementation,
            student_hidden,
            teacher_hidden,
            student_weight,
            teacher_weight,
        )
        accumulation_dtype = _reverse_kl_accumulation_dtype(
            student_hidden, teacher_hidden, student_weight, teacher_weight
        )
        num_tokens = student_hidden.shape[0]
        local_stats = torch.empty(
            (num_tokens, 5), dtype=accumulation_dtype, device=student_hidden.device
        )
        for start in range(0, num_tokens, block_size):
            end = min(start + block_size, num_tokens)
            student_logits = F.linear(
                student_hidden[start:end].to(dtype=student_weight.dtype), student_weight
            )
            teacher_logits = F.linear(
                teacher_hidden[start:end].to(dtype=teacher_weight.dtype), teacher_weight
            )
            if use_triton:
                local_stats[start:end] = triton_kernels.local_reverse_kl_stats(
                    student_logits, teacher_logits, temperature, valid_local_vocab_size
                )
            else:
                local_stats[start:end] = _local_reverse_kl_stats(
                    student_logits.to(dtype=accumulation_dtype) / temperature,
                    teacher_logits.to(dtype=accumulation_dtype) / temperature,
                    valid_local_vocab_size,
                )
        gathered_stats = _gather_reverse_kl_stats(
            local_stats, tp_group, tp_world_size
        ).contiguous()
        if use_triton:
            reverse_kl, student_max, student_sum_exp, student_expected_difference = (
                triton_kernels.merge_reverse_kl_stats(gathered_stats)
            )
        else:
            reverse_kl, student_max, student_sum_exp, student_expected_difference = (
                _merge_reverse_kl_stats(gathered_stats)
            )
        ctx.temperature = temperature
        ctx.head_lease = head_lease
        ctx.kl_timing_events = kl_timing_events
        ctx.valid_local_vocab_size = valid_local_vocab_size
        ctx.block_size = block_size
        ctx.use_triton = use_triton
        ctx.student_weight_main_grad = _student_weight_fp32_main_grad(student_weight)
        ctx.save_for_backward(
            student_hidden,
            teacher_hidden,
            student_weight,
            teacher_weight,
            student_max,
            student_sum_exp,
            student_expected_difference,
        )
        out = reverse_kl * (temperature * temperature)
        if fwd_start is not None:
            fwd_end = torch.cuda.Event(enable_timing=True)
            fwd_end.record(torch.cuda.current_stream(student_hidden.device))
            kl_timing_events.append((fwd_start, fwd_end))
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (
            student_hidden,
            teacher_hidden,
            student_weight,
            teacher_weight,
            student_max,
            student_sum_exp,
            student_expected_difference,
        ) = ctx.saved_tensors
        if getattr(ctx, "kl_timing_events", None) is not None and student_hidden.is_cuda:
            ctx.bwd_start_event = torch.cuda.Event(enable_timing=True)
            ctx.bwd_start_event.record(torch.cuda.current_stream(student_hidden.device))
        temperature = ctx.temperature
        valid_local_vocab_size = ctx.valid_local_vocab_size
        block_size = ctx.block_size
        use_triton = ctx.use_triton
        accumulation_dtype = student_max.dtype
        num_tokens = student_hidden.shape[0]
        grad_student_hidden = (
            torch.zeros_like(student_hidden) if ctx.needs_input_grad[0] else None
        )
        student_weight_main_grad = (
            ctx.student_weight_main_grad if ctx.needs_input_grad[2] else None
        )
        if student_weight_main_grad is not None:
            student_weight.main_grad = student_weight_main_grad
            grad_student_weight = None
        else:
            grad_student_weight = (
                torch.zeros_like(student_weight) if ctx.needs_input_grad[2] else None
            )
        for start in range(0, num_tokens, block_size):
            end = min(start + block_size, num_tokens)
            student_hidden_block = student_hidden[start:end].to(dtype=student_weight.dtype)
            student_logits = F.linear(student_hidden_block, student_weight)
            teacher_logits = F.linear(
                teacher_hidden[start:end].to(dtype=teacher_weight.dtype), teacher_weight
            )
            if use_triton:
                from .kernels import full_vocab_distillation as triton_kernels

                grad_logits = triton_kernels.reverse_kl_grad(
                    student_logits,
                    teacher_logits,
                    student_max[start:end],
                    student_sum_exp[start:end],
                    student_expected_difference[start:end],
                    grad_output[start:end].contiguous(),
                    temperature,
                    valid_local_vocab_size,
                )
            else:
                student_logits = student_logits.to(dtype=accumulation_dtype)
                teacher_logits = teacher_logits.to(dtype=accumulation_dtype)
                grad_logits = torch.zeros_like(student_logits)
                if valid_local_vocab_size:
                    student_scaled = student_logits[:, :valid_local_vocab_size] / temperature
                    teacher_scaled = teacher_logits[:, :valid_local_vocab_size] / temperature
                    student_prob = (
                        student_scaled - student_max[start:end].unsqueeze(-1)
                    ).exp() / student_sum_exp[start:end].unsqueeze(-1)
                    grad_logits[:, :valid_local_vocab_size] = (
                        temperature
                        * student_prob
                        * (
                            student_scaled
                            - teacher_scaled
                            - student_expected_difference[start:end].unsqueeze(-1)
                        )
                        * grad_output[start:end].to(dtype=accumulation_dtype).unsqueeze(-1)
                    )
                grad_logits = grad_logits.to(dtype=student_weight.dtype)
            if grad_student_hidden is not None:
                grad_student_hidden[start:end] = (grad_logits @ student_weight).to(
                    dtype=student_hidden.dtype
                )
            if student_weight_main_grad is not None:
                _accumulate_wgrad_fp32(
                    student_hidden_block, grad_logits, student_weight_main_grad
                )
            elif grad_student_weight is not None:
                grad_student_weight.add_(grad_logits.transpose(0, 1) @ student_hidden_block)
        if student_weight_main_grad is not None:
            student_weight.grad_added_to_main_grad = True
            grad_student_weight = _mcore_dummy_wgrad(student_weight)
        if ctx.head_lease is not None:
            ctx.head_lease.complete()
        if getattr(ctx, "kl_timing_events", None) is not None and student_hidden.is_cuda:
            bwd_end = torch.cuda.Event(enable_timing=True)
            bwd_end.record(torch.cuda.current_stream(student_hidden.device))
            ctx.kl_timing_events.append((ctx.bwd_start_event, bwd_end))
        return (
            grad_student_hidden,
            None,
            grad_student_weight,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _vocab_parallel_fused_linear_reverse_kl(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    student_weight: torch.Tensor,
    teacher_weight: torch.Tensor,
    temperature: float,
    valid_local_vocab_size: int,
    block_size: int,
    tp_group,
    tp_world_size: int,
    implementation: str = "triton",
    head_lease=None,
    kl_timing_events=None,
) -> torch.Tensor:
    """Exact vocabulary-parallel fused-linear reverse KL."""
    if student_hidden.ndim != 2 or teacher_hidden.ndim != 2:
        raise ValueError(
            "Student and teacher hidden states must be two-dimensional [tokens, hidden]."
        )
    if student_weight.ndim != 2 or teacher_weight.ndim != 2:
        raise ValueError(
            "Student and teacher weights must be two-dimensional [local_vocab, hidden]."
        )
    if student_hidden.shape[0] != teacher_hidden.shape[0]:
        raise ValueError(
            f"Student/teacher token counts differ: {student_hidden.shape[0]} != {teacher_hidden.shape[0]}."
        )
    if student_hidden.shape[1] != student_weight.shape[1]:
        raise ValueError(
            f"Student hidden/head dimensions differ: {student_hidden.shape[1]} != {student_weight.shape[1]}."
        )
    if teacher_hidden.shape[1] != teacher_weight.shape[1]:
        raise ValueError(
            f"Teacher hidden/head dimensions differ: {teacher_hidden.shape[1]} != {teacher_weight.shape[1]}."
        )
    if student_weight.shape[0] != teacher_weight.shape[0]:
        raise ValueError(
            f"Student/teacher local vocab sizes differ: {student_weight.shape[0]} != {teacher_weight.shape[0]}."
        )
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError(f"temperature must be finite and positive, got {temperature}.")
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}.")
    if not 0 <= valid_local_vocab_size <= student_weight.shape[0]:
        raise ValueError(
            f"valid_local_vocab_size must be in [0, {student_weight.shape[0]}], got {valid_local_vocab_size}."
        )
    if tp_world_size <= 0:
        raise ValueError(f"tp_world_size must be positive, got {tp_world_size}.")
    if implementation not in ("torch", "triton"):
        raise ValueError(f"implementation must be torch or triton, got {implementation}.")
    if student_hidden.shape[0] == 0:
        if head_lease is not None:
            head_lease.complete()
        return student_hidden.sum(dim=-1) + student_weight[:0].sum()
    loss = _VocabParallelFusedLinearReverseKL.apply(
        student_hidden,
        teacher_hidden,
        student_weight,
        teacher_weight,
        temperature,
        valid_local_vocab_size,
        block_size,
        tp_group,
        tp_world_size,
        implementation,
        head_lease,
        kl_timing_events,
    )
    if head_lease is not None and not loss.requires_grad:
        head_lease.complete()
    return loss
