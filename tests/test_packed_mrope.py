import pytest
import torch

from vime_plugins.models.qwen3_5_vl_utils import _build_packed_mrope_cuda, build_packed_mrope_position_ids

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(torch.version.cuda is None or not torch.cuda.is_available(), reason="requires NVIDIA CUDA"),
]


@pytest.mark.parametrize("metadata_device", ["cpu", "cuda"])
def test_packed_mrope_cuda_matches_cpu_with_images_video_frames_and_padding(metadata_device):
    # One image with temporal extent 2, a two-frame video, a second image,
    # an empty sample, and a text-only padding sample.
    samples = [
        [7, 99, *([10] * 12), 98, 8, 99, *([20] * 6), 98, 11, 99, *([20] * 6), 98],
        [],
        [99, *([10] * 4), 98, 9],
        [0] * 7,
    ]
    boundaries = [0]
    for sample in samples:
        boundaries.append(boundaries[-1] + len(sample))
    tokens = torch.tensor([sum(samples, [])])
    images = torch.tensor([[2, 4, 6], [1, 4, 4]])
    videos = torch.tensor([[2, 6, 4]])
    kwargs = dict(image_token_id=10, video_token_id=20, vision_start_token_id=99, spatial_merge_size=2)
    expected = build_packed_mrope_position_ids(tokens, boundaries, images, videos, **kwargs)

    cuda_args = (
        tokens.cuda(),
        torch.tensor(boundaries, dtype=torch.int32, device=metadata_device),
        images.to(metadata_device),
        videos.to(metadata_device),
    )
    actual = _build_packed_mrope_cuda(*cuda_args, **kwargs)
    assert actual is not None
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(build_packed_mrope_position_ids(*cuda_args, **kwargs), actual, rtol=0, atol=0)


def test_packed_mrope_cuda_preserves_text_and_reference_errors():
    kwargs = dict(image_token_id=10, video_token_id=20, vision_start_token_id=99, spatial_merge_size=2)
    tokens = torch.tensor([[7, 8, 9, 11, 12]], dtype=torch.int32, device="cuda")
    expected = torch.tensor([[[0, 1, 2, 0, 1]]] * 3, dtype=torch.int32, device="cuda")
    actual = _build_packed_mrope_cuda(tokens, [0, 3, 5], None, None, **kwargs)
    assert actual is not None
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        build_packed_mrope_position_ids(tokens, [0, 3, 5], None, None, **kwargs), expected, rtol=0, atol=0
    )

    with pytest.raises(ValueError, match="Unused .* image grids"):
        build_packed_mrope_position_ids(tokens, [0, 3, 5], torch.tensor([[1, 4, 4]]), None, **kwargs)
    with pytest.raises(ValueError, match="tokens and vision grids do not match"):
        build_packed_mrope_position_ids(
            torch.tensor([[7, 99, 10, 98, 8, 9, 11]], device="cuda"),
            [0, 4, 5, 6, 7],
            None,
            None,
            **kwargs,
        )
