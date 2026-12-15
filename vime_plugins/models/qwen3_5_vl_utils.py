from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.distributed as dist


def get_packed_cp_local_indices(
    cu_seqlens: Sequence[int] | torch.Tensor,
    cp_size: int,
    cp_rank: int,
    device: torch.device,
) -> torch.Tensor:
    """Map a THD CP rank's local tokens back to the full packed token stream."""

    boundaries = [int(value) for value in cu_seqlens]
    indices = []
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        sequence_length = end - start
        if sequence_length % (2 * cp_size) != 0:
            raise ValueError(f"Packed sequence length {sequence_length} must be divisible by 2 * CP size {cp_size}")
        chunk_size = sequence_length // (2 * cp_size)
        first = start + cp_rank * chunk_size
        second = start + (2 * cp_size - cp_rank - 1) * chunk_size
        indices.extend(
            (
                torch.arange(first, first + chunk_size, device=device),
                torch.arange(second, second + chunk_size, device=device),
            )
        )
    return torch.cat(indices) if indices else torch.empty(0, dtype=torch.long, device=device)


def gather_packed_input_ids(
    input_ids: torch.Tensor,
    cu_seqlens: Sequence[int] | torch.Tensor,
    cp_group,
) -> torch.Tensor:
    """Reconstruct the full THD token stream from Megatron's two-chunk CP layout."""

    if cp_group is None or cp_group.size() == 1:
        return input_ids

    local_tokens = input_ids.flatten()
    gathered_tokens = [torch.empty_like(local_tokens) for _ in range(cp_group.size())]
    dist.all_gather(gathered_tokens, local_tokens, group=cp_group)

    full_tokens = torch.empty(int(cu_seqlens[-1]), dtype=input_ids.dtype, device=input_ids.device)
    for rank, rank_tokens in enumerate(gathered_tokens):
        indices = get_packed_cp_local_indices(cu_seqlens, cp_group.size(), rank, input_ids.device)
        if indices.numel() != rank_tokens.numel():
            raise ValueError(
                f"CP rank {rank} has {rank_tokens.numel()} tokens, expected {indices.numel()} from cu_seqlens"
            )
        full_tokens[indices] = rank_tokens
    return full_tokens.unsqueeze(0)


def _vision_positions(
    start_position: int,
    grid_thw: torch.Tensor,
    spatial_merge_size: int,
    device: torch.device,
) -> torch.Tensor:
    grid_t, grid_h, grid_w = (int(value) for value in grid_thw.tolist())
    grid_h //= spatial_merge_size
    grid_w //= spatial_merge_size

    temporal = torch.arange(grid_t, device=device).repeat_interleave(grid_h * grid_w) + start_position
    height = torch.arange(grid_h, device=device).repeat_interleave(grid_w).repeat(grid_t) + start_position
    width = torch.arange(grid_w, device=device).repeat(grid_h * grid_t) + start_position
    return torch.stack((temporal, height, width))


def build_packed_mrope_position_ids(
    input_ids: torch.Tensor,
    cu_seqlens: Sequence[int] | torch.Tensor,
    image_grid_thw: torch.Tensor | None,
    video_grid_thw: torch.Tensor | None,
    *,
    image_token_id: int,
    video_token_id: int,
    vision_start_token_id: int,
    spatial_merge_size: int,
) -> torch.Tensor:
    """Build Qwen3.5 MRoPE positions while resetting every packed sequence."""

    if input_ids.shape[0] != 1:
        raise ValueError(f"Packed Qwen3.5-VL input_ids must have batch size 1, got {tuple(input_ids.shape)}")

    if (
        input_ids.is_cuda
        and torch.version.cuda is not None
        and input_ids.ndim == 2
        and input_ids.numel()
        and input_ids.dtype in (torch.int32, torch.int64)
        and spatial_merge_size > 0
        and len({image_token_id, video_token_id, vision_start_token_id}) == 3
    ):
        boundary_count = cu_seqlens.numel() if isinstance(cu_seqlens, torch.Tensor) else len(cu_seqlens)
        image_count = 0 if image_grid_thw is None else image_grid_thw.numel() // 3
        # For short packs with little vision work, the fixed CUDA launch cost
        # can exceed the cost of the reference path.
        short_pack = (
            input_ids.numel() <= 4096
            and (video_grid_thw is None or not video_grid_thw.numel())
            and ((image_count == 0 and boundary_count <= 3) or (0 < image_count <= 3 and boundary_count <= 4))
        )
        if not short_pack:
            positions = _build_packed_mrope_cuda(
                input_ids,
                cu_seqlens,
                image_grid_thw,
                video_grid_thw,
                image_token_id,
                video_token_id,
                vision_start_token_id,
                spatial_merge_size,
            )
            if positions is not None:
                return positions

    device = input_ids.device
    positions = torch.zeros((3, 1, input_ids.shape[1]), dtype=input_ids.dtype, device=device)
    boundaries = [int(value) for value in cu_seqlens]
    image_grids = iter(()) if image_grid_thw is None else iter(image_grid_thw)

    if video_grid_thw is None:
        video_grids = iter(())
    else:
        split_video_grids = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0], dim=0).clone()
        split_video_grids[:, 0] = 1
        video_grids = iter(split_video_grids)

    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        tokens = input_ids[0, start:end]
        token_list = tokens.tolist()
        pieces = []
        cursor = 0
        current_position = 0

        vision_starts = (tokens == vision_start_token_id).nonzero(as_tuple=False).flatten()
        modality_tokens = tokens[vision_starts + 1] if vision_starts.numel() else ()

        for modality_token in modality_tokens:
            modality_token = int(modality_token)
            if modality_token not in (image_token_id, video_token_id):
                continue
            try:
                vision_start = token_list.index(modality_token, cursor)
                grid = next(image_grids if modality_token == image_token_id else video_grids)
            except (StopIteration, ValueError) as exc:
                raise ValueError("Qwen3.5-VL tokens and vision grids do not match") from exc

            text_length = vision_start - cursor
            if text_length:
                pieces.append(torch.arange(text_length, device=device).view(1, -1).expand(3, -1) + current_position)
                current_position += text_length

            vision_position_ids = _vision_positions(current_position, grid, spatial_merge_size, device)
            pieces.append(vision_position_ids)
            current_position += max(int(grid[1]), int(grid[2])) // spatial_merge_size
            cursor = vision_start + vision_position_ids.shape[1]

        if cursor < len(token_list):
            text_length = len(token_list) - cursor
            pieces.append(torch.arange(text_length, device=device).view(1, -1).expand(3, -1) + current_position)

        if pieces:
            sequence_positions = torch.cat(pieces, dim=1)
            if sequence_positions.shape[1] != len(token_list):
                raise ValueError(
                    "Qwen3.5-VL vision token count does not match its grid: "
                    f"expected {len(token_list)} positions, built {sequence_positions.shape[1]}"
                )
            positions[:, 0, start:end] = sequence_positions

    try:
        next(image_grids)
        raise ValueError("Unused Qwen3.5-VL image grids")
    except StopIteration:
        pass
    try:
        next(video_grids)
        raise ValueError("Unused Qwen3.5-VL video grids")
    except StopIteration:
        pass
    return positions


def _build_packed_mrope_cuda(
    input_ids: torch.Tensor,
    cu_seqlens: Sequence[int] | torch.Tensor,
    image_grid_thw: torch.Tensor | None,
    video_grid_thw: torch.Tensor | None,
    image_token_id: int,
    video_token_id: int,
    vision_start_token_id: int,
    spatial_merge_size: int,
) -> torch.Tensor | None:
    """Construct positions for well-formed packs, deferring unusual inputs to the reference path."""
    device = input_ids.device
    boundaries = torch.as_tensor(cu_seqlens).to(device=device, dtype=torch.long, non_blocking=True)
    if boundaries.ndim != 1 or boundaries.numel() < 2:
        return None
    if any(
        grid is not None and (grid.ndim != 2 or grid.size(1) != 3 or grid.dtype not in (torch.int32, torch.int64))
        for grid in (image_grid_thw, video_grid_thw)
    ):
        return None

    tokens = input_ids[0]
    offsets = torch.arange(tokens.numel(), device=device)
    sample_ids = torch.searchsorted(boundaries[1:-1], offsets, right=True)
    sample_starts = boundaries[sample_ids]
    lengths = boundaries.diff()
    last_tokens = tokens[(boundaries[1:] - 1).clamp(0, tokens.numel() - 1)]
    valid = (
        (boundaries[0] == 0)
        & (boundaries[-1] == tokens.numel())
        & (lengths >= 0).all()
        & ((lengths == 0) | (last_tokens != vision_start_token_id)).all()
    )

    is_modality = (tokens == image_token_id) | (tokens == video_token_id)
    vision_anchors = (tokens[:-1] == vision_start_token_id) & is_modality[1:]
    text_positions = offsets - sample_starts
    if all(grid is None or not grid.numel() for grid in (image_grid_thw, video_grid_thw)):
        if (valid & ~vision_anchors.any()).item():
            return text_positions.to(input_ids.dtype).view(1, 1, -1).expand(3, 1, -1).contiguous()
        return None

    # Compact all images and video frames at once. CUDA nonzero synchronizes once per pack.
    starts = torch.nonzero(vision_anchors).flatten() + 1
    if not starts.numel():
        return None

    image_grids = tokens.new_empty((0, 3)) if image_grid_thw is None else image_grid_thw.to(device, non_blocking=True)
    video_grids = tokens.new_empty((0, 3)) if video_grid_thw is None else video_grid_thw.to(device, non_blocking=True)

    kinds = tokens[starts]
    is_image = kinds == image_token_id
    image_counts = is_image.cumsum(0)
    # Each video grid supplies one span per frame. Search cumulative frame counts
    # so the table does not need a dynamically sized repeat_interleave.
    video_frame_ends = video_grids[:, 0].cumsum(0)
    video_ordinals = torch.arange(1, starts.numel() + 1, device=device) - image_counts - 1
    video_rows = torch.searchsorted(video_frame_ends, video_ordinals, right=True)
    image_rows = (image_counts - 1).clamp(0, image_grids.size(0))
    image_grids = torch.cat((image_grids, image_grids.new_ones((1, 3))))
    video_grids = torch.cat((video_grids, video_grids.new_ones((1, 3))))
    image_t, image_h, image_w = image_grids[image_rows].to(torch.long).unbind(1)
    video_hw = video_grids[video_rows, 1:].to(torch.long)
    height = torch.where(is_image, image_h, video_hw[:, 0]) // spatial_merge_size
    width = torch.where(is_image, image_w, video_hw[:, 1]) // spatial_merge_size
    duration = torch.where(is_image, image_t, 1)
    area = height * width
    span_lengths = duration * area

    # Replacing a visual span of L tokens advances later text by max(H, W)
    # instead of L. Subtract the prefix shift at each sample's beginning.
    shift = torch.cat((offsets.new_zeros(1), (torch.maximum(height, width) - span_lengths).cumsum(0)))
    span_ids = torch.searchsorted(starts, offsets, right=True)
    sample_shift = shift[torch.searchsorted(starts, boundaries[:-1])][sample_ids]
    text_positions = text_positions + shift[span_ids] - sample_shift

    span_rows = (span_ids - 1).clamp_min(0)
    relative = offsets - starts[span_rows]
    in_span = (span_ids > 0) & (relative < span_lengths[span_rows])
    span_samples = sample_ids[starts]
    next_start = torch.cat((starts[1:], offsets.new_full((1,), tokens.numel())))
    valid = (
        valid
        & (image_counts[-1] == image_grids.size(0) - 1)
        & (starts.numel() - image_counts[-1] == video_grids[:-1, 0].sum())
        & (video_grids[:, 0] >= 0).all()
        & ((height > 0) & (width > 0) & (duration > 0)).all()
        & (starts > boundaries[span_samples]).all()
        & (starts + span_lengths <= torch.minimum(next_start, boundaries[span_samples + 1])).all()
        & torch.where(in_span, tokens == kinds[span_rows], ~is_modality).all()
    )
    if not valid.item():
        return None

    # The position at a span's first token uses the shift before that span.
    span_bases = starts - sample_starts[starts] + shift[:-1] - sample_shift[starts]
    temporal = relative // area[span_rows]
    row = (relative // width[span_rows]) % height[span_rows]
    column = relative % width[span_rows]
    vision_positions = torch.stack((temporal, row, column)) + span_bases[span_rows]
    return torch.where(in_span, vision_positions, text_positions).to(input_ids.dtype).unsqueeze(1)
