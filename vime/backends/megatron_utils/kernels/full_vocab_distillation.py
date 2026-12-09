"""Triton kernels for exact tensor-parallel full-vocabulary reverse KL."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _partial_reverse_kl_stats_kernel(
    student_logits,
    teacher_logits,
    partial_stats,
    student_stride_m,
    student_stride_v,
    teacher_stride_m,
    teacher_stride_v,
    num_tokens,
    valid_vocab_size,
    num_vocab_blocks: tl.constexpr,
    inverse_temperature,
    BLOCK_V: tl.constexpr,
):
    token_index = tl.program_id(0)
    vocab_block_index = tl.program_id(1)
    vocab_offsets = vocab_block_index * BLOCK_V + tl.arange(0, BLOCK_V)
    valid_mask = (token_index < num_tokens) & (vocab_offsets < valid_vocab_size)

    student = tl.load(
        student_logits + token_index * student_stride_m + vocab_offsets * student_stride_v,
        mask=valid_mask,
        other=-float("inf"),
    ).to(tl.float32)
    teacher = tl.load(
        teacher_logits + token_index * teacher_stride_m + vocab_offsets * teacher_stride_v,
        mask=valid_mask,
        other=-float("inf"),
    ).to(tl.float32)
    student *= inverse_temperature
    teacher *= inverse_temperature

    student_max = tl.max(student, axis=0)
    teacher_max = tl.max(teacher, axis=0)
    student_exp = tl.exp(student - student_max)
    teacher_exp = tl.exp(teacher - teacher_max)
    student_sum_exp = tl.sum(student_exp, axis=0)
    teacher_sum_exp = tl.sum(teacher_exp, axis=0)
    weighted_difference = tl.sum(
        tl.where(valid_mask, student_exp * (student - teacher), 0.0),
        axis=0,
    )

    output_offset = (token_index * num_vocab_blocks + vocab_block_index) * 5
    tl.store(partial_stats + output_offset, student_max)
    tl.store(partial_stats + output_offset + 1, student_sum_exp)
    tl.store(partial_stats + output_offset + 2, teacher_max)
    tl.store(partial_stats + output_offset + 3, teacher_sum_exp)
    tl.store(partial_stats + output_offset + 4, weighted_difference)


@triton.jit
def _merge_local_reverse_kl_stats_kernel(
    partial_stats,
    local_stats,
    num_tokens,
    num_vocab_blocks: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    token_index = tl.program_id(0)
    chunk_offsets = tl.arange(0, BLOCK_C)
    chunk_mask = chunk_offsets < num_vocab_blocks
    input_offsets = (token_index * num_vocab_blocks + chunk_offsets) * 5

    student_local_max = tl.load(partial_stats + input_offsets, mask=chunk_mask, other=-float("inf"))
    student_local_sum_exp = tl.load(partial_stats + input_offsets + 1, mask=chunk_mask, other=0.0)
    teacher_local_max = tl.load(partial_stats + input_offsets + 2, mask=chunk_mask, other=-float("inf"))
    teacher_local_sum_exp = tl.load(partial_stats + input_offsets + 3, mask=chunk_mask, other=0.0)
    local_weighted_difference = tl.load(partial_stats + input_offsets + 4, mask=chunk_mask, other=0.0)

    student_max = tl.max(student_local_max, axis=0)
    teacher_max = tl.max(teacher_local_max, axis=0)
    student_rescale = tl.exp(student_local_max - student_max)
    teacher_rescale = tl.exp(teacher_local_max - teacher_max)
    student_sum_exp = tl.sum(student_local_sum_exp * student_rescale, axis=0)
    teacher_sum_exp = tl.sum(teacher_local_sum_exp * teacher_rescale, axis=0)
    weighted_difference = tl.sum(local_weighted_difference * student_rescale, axis=0)

    output_offset = token_index * 5
    tl.store(local_stats + output_offset, student_max)
    tl.store(local_stats + output_offset + 1, student_sum_exp)
    tl.store(local_stats + output_offset + 2, teacher_max)
    tl.store(local_stats + output_offset + 3, teacher_sum_exp)
    tl.store(local_stats + output_offset + 4, weighted_difference)


@triton.jit
def _merge_global_reverse_kl_stats_kernel(
    gathered_stats,
    reverse_kl,
    student_max_output,
    student_sum_exp_output,
    student_expected_difference_output,
    num_tokens,
    tp_world_size: tl.constexpr,
    BLOCK_TP: tl.constexpr,
):
    token_index = tl.program_id(0)
    rank_offsets = tl.arange(0, BLOCK_TP)
    rank_mask = rank_offsets < tp_world_size
    input_offsets = (rank_offsets * num_tokens + token_index) * 5

    student_local_max = tl.load(gathered_stats + input_offsets, mask=rank_mask, other=-float("inf"))
    student_local_sum_exp = tl.load(gathered_stats + input_offsets + 1, mask=rank_mask, other=0.0)
    teacher_local_max = tl.load(gathered_stats + input_offsets + 2, mask=rank_mask, other=-float("inf"))
    teacher_local_sum_exp = tl.load(gathered_stats + input_offsets + 3, mask=rank_mask, other=0.0)
    local_weighted_difference = tl.load(gathered_stats + input_offsets + 4, mask=rank_mask, other=0.0)

    student_max = tl.max(student_local_max, axis=0)
    teacher_max = tl.max(teacher_local_max, axis=0)
    student_rescale = tl.exp(student_local_max - student_max)
    teacher_rescale = tl.exp(teacher_local_max - teacher_max)
    student_sum_exp = tl.sum(student_local_sum_exp * student_rescale, axis=0)
    teacher_sum_exp = tl.sum(teacher_local_sum_exp * teacher_rescale, axis=0)
    weighted_difference = tl.sum(local_weighted_difference * student_rescale, axis=0)
    student_expected_difference = weighted_difference / student_sum_exp
    token_reverse_kl = (
        student_expected_difference
        - student_max
        - tl.log(student_sum_exp)
        + teacher_max
        + tl.log(teacher_sum_exp)
    )

    tl.store(reverse_kl + token_index, token_reverse_kl)
    tl.store(student_max_output + token_index, student_max)
    tl.store(student_sum_exp_output + token_index, student_sum_exp)
    tl.store(student_expected_difference_output + token_index, student_expected_difference)


@triton.jit
def _reverse_kl_grad_kernel(
    student_logits,
    teacher_logits,
    student_max,
    student_sum_exp,
    student_expected_difference,
    grad_output,
    grad_logits,
    student_stride_m,
    student_stride_v,
    teacher_stride_m,
    teacher_stride_v,
    grad_stride_m,
    grad_stride_v,
    num_tokens,
    local_vocab_size,
    valid_vocab_size,
    temperature,
    inverse_temperature,
    BLOCK_V: tl.constexpr,
):
    token_index = tl.program_id(0)
    vocab_block_index = tl.program_id(1)
    vocab_offsets = vocab_block_index * BLOCK_V + tl.arange(0, BLOCK_V)
    output_mask = (token_index < num_tokens) & (vocab_offsets < local_vocab_size)
    valid_mask = output_mask & (vocab_offsets < valid_vocab_size)

    student = tl.load(
        student_logits + token_index * student_stride_m + vocab_offsets * student_stride_v,
        mask=valid_mask,
        other=0.0,
    ).to(tl.float32)
    teacher = tl.load(
        teacher_logits + token_index * teacher_stride_m + vocab_offsets * teacher_stride_v,
        mask=valid_mask,
        other=0.0,
    ).to(tl.float32)
    token_student_max = tl.load(student_max + token_index)
    token_student_sum_exp = tl.load(student_sum_exp + token_index)
    token_expected_difference = tl.load(student_expected_difference + token_index)
    token_grad_output = tl.load(grad_output + token_index).to(tl.float32)

    student_scaled = student * inverse_temperature
    teacher_scaled = teacher * inverse_temperature
    student_probability = tl.exp(student_scaled - token_student_max) / token_student_sum_exp
    gradient = (
        temperature
        * student_probability
        * (student_scaled - teacher_scaled - token_expected_difference)
        * token_grad_output
    )
    gradient = tl.where(valid_mask, gradient, 0.0)
    tl.store(
        grad_logits + token_index * grad_stride_m + vocab_offsets * grad_stride_v,
        gradient,
        mask=output_mask,
    )


def _validate_cuda_logits(student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> None:
    if not student_logits.is_cuda or not teacher_logits.is_cuda:
        raise ValueError("Triton reverse KL kernels require CUDA tensors.")
    if student_logits.ndim != 2 or teacher_logits.ndim != 2:
        raise ValueError("Student and teacher logits must be two-dimensional.")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"Student/teacher logit shapes differ: {student_logits.shape} != {teacher_logits.shape}."
        )
    if student_logits.device != teacher_logits.device:
        raise ValueError(
            f"Student/teacher logit devices differ: {student_logits.device} != {teacher_logits.device}."
        )
    supported_dtypes = (torch.float16, torch.bfloat16, torch.float32)
    if student_logits.dtype not in supported_dtypes or teacher_logits.dtype not in supported_dtypes:
        raise ValueError(
            "Triton reverse KL kernels support FP16, BF16, and FP32 logits, got "
            f"{student_logits.dtype} and {teacher_logits.dtype}."
        )


def local_reverse_kl_stats(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
    valid_vocab_size: int,
) -> torch.Tensor:
    """Compute stable local ``[m_s, S_s, m_t, S_t, B]`` statistics."""
    _validate_cuda_logits(student_logits, teacher_logits)
    num_tokens, local_vocab_size = student_logits.shape
    if not 0 <= valid_vocab_size <= local_vocab_size:
        raise ValueError(
            f"valid_vocab_size must be in [0, {local_vocab_size}], got {valid_vocab_size}."
        )
    if valid_vocab_size == 0:
        local_stats = torch.zeros((num_tokens, 5), dtype=torch.float32, device=student_logits.device)
        local_stats[:, 0] = -torch.inf
        local_stats[:, 2] = -torch.inf
        return local_stats

    block_v = 1024
    num_vocab_blocks = triton.cdiv(valid_vocab_size, block_v)
    partial_stats = torch.empty(
        (num_tokens, num_vocab_blocks, 5), dtype=torch.float32, device=student_logits.device
    )
    _partial_reverse_kl_stats_kernel[(num_tokens, num_vocab_blocks)](
        student_logits,
        teacher_logits,
        partial_stats,
        student_logits.stride(0),
        student_logits.stride(1),
        teacher_logits.stride(0),
        teacher_logits.stride(1),
        num_tokens,
        valid_vocab_size,
        num_vocab_blocks,
        1.0 / temperature,
        BLOCK_V=block_v,
        num_warps=8,
    )

    local_stats = torch.empty((num_tokens, 5), dtype=torch.float32, device=student_logits.device)
    block_c = triton.next_power_of_2(num_vocab_blocks)
    _merge_local_reverse_kl_stats_kernel[(num_tokens,)](
        partial_stats,
        local_stats,
        num_tokens,
        num_vocab_blocks,
        BLOCK_C=block_c,
        num_warps=min(8, max(1, block_c // 4)),
    )
    return local_stats


def merge_reverse_kl_stats(
    gathered_stats: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Merge contiguous ``[tp, tokens, 5]`` statistics on CUDA."""
    if not gathered_stats.is_cuda or gathered_stats.dtype != torch.float32:
        raise ValueError("Triton global reverse KL merge requires CUDA FP32 statistics.")
    if gathered_stats.ndim != 3 or gathered_stats.shape[-1] != 5:
        raise ValueError(
            f"Expected gathered stats with shape [tp, tokens, 5], got {gathered_stats.shape}."
        )
    if not gathered_stats.is_contiguous():
        gathered_stats = gathered_stats.contiguous()

    tp_world_size, num_tokens, _ = gathered_stats.shape
    reverse_kl = torch.empty(num_tokens, dtype=torch.float32, device=gathered_stats.device)
    student_max = torch.empty_like(reverse_kl)
    student_sum_exp = torch.empty_like(reverse_kl)
    student_expected_difference = torch.empty_like(reverse_kl)
    _merge_global_reverse_kl_stats_kernel[(num_tokens,)](
        gathered_stats,
        reverse_kl,
        student_max,
        student_sum_exp,
        student_expected_difference,
        num_tokens,
        tp_world_size,
        BLOCK_TP=triton.next_power_of_2(tp_world_size),
        num_warps=1,
    )
    return reverse_kl, student_max, student_sum_exp, student_expected_difference


def reverse_kl_grad(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    student_max: torch.Tensor,
    student_sum_exp: torch.Tensor,
    student_expected_difference: torch.Tensor,
    grad_output: torch.Tensor,
    temperature: float,
    valid_vocab_size: int,
) -> torch.Tensor:
    """Generate the local student-logit gradient in one fused kernel."""
    _validate_cuda_logits(student_logits, teacher_logits)
    num_tokens, local_vocab_size = student_logits.shape
    for name, tensor in (
        ("student_max", student_max),
        ("student_sum_exp", student_sum_exp),
        ("student_expected_difference", student_expected_difference),
        ("grad_output", grad_output),
    ):
        if tensor.shape != (num_tokens,) or tensor.device != student_logits.device:
            raise ValueError(
                f"{name} must have shape [{num_tokens}] on {student_logits.device}, "
                f"got {tensor.shape} on {tensor.device}."
            )
    if not 0 <= valid_vocab_size <= local_vocab_size:
        raise ValueError(
            f"valid_vocab_size must be in [0, {local_vocab_size}], got {valid_vocab_size}."
        )

    grad_logits = torch.empty_like(student_logits)
    block_v = 256
    _reverse_kl_grad_kernel[(num_tokens, triton.cdiv(local_vocab_size, block_v))](
        student_logits,
        teacher_logits,
        student_max,
        student_sum_exp,
        student_expected_difference,
        grad_output,
        grad_logits,
        student_logits.stride(0),
        student_logits.stride(1),
        teacher_logits.stride(0),
        teacher_logits.stride(1),
        grad_logits.stride(0),
        grad_logits.stride(1),
        num_tokens,
        local_vocab_size,
        valid_vocab_size,
        temperature,
        1.0 / temperature,
        BLOCK_V=block_v,
        num_warps=4,
    )
    return grad_logits
