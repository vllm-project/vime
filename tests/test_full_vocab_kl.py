"""Dense-reference and real two-rank CPU checks for the numerical primitive."""

import socket
import sys
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from full_vocab_test_utils import distillation


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _init_group(rank, size, port):
    torch.set_num_threads(1)
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=size,
        timeout=timedelta(seconds=60),
    )
    return torch.distributed.group.WORLD


def _dense_reverse_kl(student_logits, teacher_logits, temperature):
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_log_probs = F.log_softmax(teacher_logits / temperature, dim=-1)
    return (
        student_log_probs.exp() * (student_log_probs - teacher_log_probs)
    ).sum(dim=-1) * temperature**2


def _dense_fused_linear_reverse_kl(
    student_hidden,
    teacher_hidden,
    student_weight,
    teacher_weight,
    temperature,
    valid_vocab_size,
):
    return _dense_reverse_kl(
        F.linear(student_hidden, student_weight[:valid_vocab_size]),
        F.linear(teacher_hidden, teacher_weight[:valid_vocab_size]),
        temperature,
    )


def test_sufficient_stats_merge_matches_dense_with_extreme_logits_and_empty_shard():
    student_logits = torch.tensor(
        [
            [1000.0, 999.0, -1000.0, 997.0, 996.0],
            [-1000.0, -999.0, 1000.0, 998.0, 997.0],
        ],
        dtype=torch.float64,
    )
    teacher_logits = torch.tensor(
        [
            [998.0, 1001.0, -999.0, 996.0, 995.0],
            [-998.0, -1001.0, 999.0, 1001.0, 996.0],
        ],
        dtype=torch.float64,
    )
    gathered = []
    for start, valid in ((0, 2), (2, 2), (4, 1)):
        gathered.append(
            distillation._local_reverse_kl_stats(
                F.pad(student_logits[:, start : start + valid], (0, 2 - valid), value=1e6),
                F.pad(teacher_logits[:, start : start + valid], (0, 2 - valid), value=-1e6),
                valid,
            )
        )
    gathered.append(
        distillation._local_reverse_kl_stats(
            torch.full((2, 2), 1e6, dtype=torch.float64),
            torch.full((2, 2), -1e6, dtype=torch.float64),
            valid_local_vocab_size=0,
        )
    )

    actual, _, _, _ = distillation._merge_reverse_kl_stats(torch.stack(gathered))
    expected = _dense_reverse_kl(student_logits, teacher_logits, temperature=1.0)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("block_size", [1, 3, 32])
@pytest.mark.parametrize(
    ("dtype", "rtol", "atol"),
    [
        (torch.float64, 1e-10, 1e-10),
        (torch.float32, 5e-5, 5e-5),
    ],
)
def test_torch_fused_linear_tp1_matches_dense_loss_and_weighted_gradients(
    block_size, dtype, rtol, atol
):
    generator = torch.Generator().manual_seed(1234)
    num_tokens, student_hidden_size, teacher_hidden_size = 7, 3, 5
    valid_vocab_size, padded_vocab_size = 7, 9
    temperature = 1.7
    token_weights = torch.tensor(
        [0.5, 0.0, 1.5, -0.25, 0.75, 2.0, 0.125], dtype=dtype
    )
    student_hidden = torch.randn(
        num_tokens, student_hidden_size, generator=generator, dtype=dtype
    )
    teacher_hidden = torch.randn(
        num_tokens, teacher_hidden_size, generator=generator, dtype=dtype
    )
    student_weight = torch.randn(
        padded_vocab_size, student_hidden_size, generator=generator, dtype=dtype
    )
    teacher_weight = torch.randn(
        padded_vocab_size, teacher_hidden_size, generator=generator, dtype=dtype
    )
    student_weight[valid_vocab_size:] = 1e4
    teacher_weight[valid_vocab_size:] = -1e4

    actual_hidden = student_hidden.clone().requires_grad_(True)
    actual_weight = student_weight.clone().requires_grad_(True)
    actual = distillation._vocab_parallel_fused_linear_reverse_kl(
        actual_hidden,
        teacher_hidden,
        actual_weight,
        teacher_weight,
        temperature,
        valid_vocab_size,
        block_size,
        tp_group=None,
        tp_world_size=1,
        implementation="torch",
    )
    (actual * token_weights).sum().backward()

    expected_hidden = student_hidden.clone().requires_grad_(True)
    expected_weight = student_weight.clone().requires_grad_(True)
    expected = _dense_fused_linear_reverse_kl(
        expected_hidden,
        teacher_hidden,
        expected_weight,
        teacher_weight,
        temperature,
        valid_vocab_size,
    )
    (expected * token_weights).sum().backward()

    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    torch.testing.assert_close(
        actual_hidden.grad, expected_hidden.grad, rtol=rtol, atol=atol
    )
    torch.testing.assert_close(
        actual_weight.grad, expected_weight.grad, rtol=rtol, atol=atol
    )
    torch.testing.assert_close(
        actual_weight.grad[valid_vocab_size:],
        torch.zeros_like(actual_weight.grad[valid_vocab_size:]),
    )


def test_torch_fused_linear_empty_batch_preserves_zero_gradients():
    student_hidden = torch.empty(0, 3, requires_grad=True)
    teacher_hidden = torch.empty(0, 4)
    student_weight = torch.randn(5, 3, requires_grad=True)
    teacher_weight = torch.randn(5, 4)

    actual = distillation._vocab_parallel_fused_linear_reverse_kl(
        student_hidden,
        teacher_hidden,
        student_weight,
        teacher_weight,
        temperature=1.0,
        valid_local_vocab_size=5,
        block_size=2,
        tp_group=None,
        tp_world_size=1,
        implementation="torch",
    )
    assert actual.shape == (0,)
    actual.sum().backward()

    torch.testing.assert_close(student_hidden.grad, torch.zeros_like(student_hidden))
    torch.testing.assert_close(student_weight.grad, torch.zeros_like(student_weight))


def test_default_triton_implementation_rejects_cpu_tensors():
    with pytest.raises(ValueError, match="requires CUDA"):
        distillation._vocab_parallel_fused_linear_reverse_kl(
            torch.zeros(2, 3),
            torch.zeros(2, 4),
            torch.zeros(5, 3),
            torch.zeros(5, 4),
            temperature=1.0,
            valid_local_vocab_size=5,
            block_size=2,
            tp_group=None,
            tp_world_size=1,
        )


def test_torch_fused_linear_tp1_passes_gradcheck():
    generator = torch.Generator().manual_seed(7)
    student_hidden = torch.randn(
        2, 2, generator=generator, dtype=torch.float64, requires_grad=True
    )
    teacher_hidden = torch.randn(2, 3, generator=generator, dtype=torch.float64)
    student_weight = torch.randn(
        4, 2, generator=generator, dtype=torch.float64, requires_grad=True
    )
    teacher_weight = torch.randn(4, 3, generator=generator, dtype=torch.float64)

    def func(hidden, weight):
        return distillation._vocab_parallel_fused_linear_reverse_kl(
            hidden,
            teacher_hidden,
            weight,
            teacher_weight,
            temperature=1.3,
            valid_local_vocab_size=4,
            block_size=2,
            tp_group=None,
            tp_world_size=1,
            implementation="torch",
        )

    assert torch.autograd.gradcheck(
        func, (student_hidden, student_weight), rtol=1e-5, atol=1e-6
    )


def _torch_fused_linear_tp_worker(rank: int, world_size: int, master_port: int) -> None:
    import torch.distributed as dist

    tp_group = _init_group(rank, world_size, master_port)
    try:
        generator = torch.Generator().manual_seed(2026)
        num_tokens, student_hidden_size, teacher_hidden_size = 5, 3, 4
        valid_vocab_size, local_vocab_size = 5, 3
        temperature = 1.4
        token_weights = torch.tensor([0.25, 1.0, 0.0, 1.5, -0.5], dtype=torch.float64)
        student_hidden_value = torch.randn(
            num_tokens, student_hidden_size, generator=generator, dtype=torch.float64
        )
        teacher_hidden = torch.randn(
            num_tokens, teacher_hidden_size, generator=generator, dtype=torch.float64
        )
        full_student_weight = torch.randn(
            valid_vocab_size,
            student_hidden_size,
            generator=generator,
            dtype=torch.float64,
        )
        full_teacher_weight = torch.randn(
            valid_vocab_size,
            teacher_hidden_size,
            generator=generator,
            dtype=torch.float64,
        )

        start = rank * local_vocab_size
        end = min(start + local_vocab_size, valid_vocab_size)
        valid_local_vocab_size = end - start
        local_student_weight = F.pad(
            full_student_weight[start:end],
            (0, 0, 0, local_vocab_size - valid_local_vocab_size),
            value=1e4,
        ).requires_grad_(True)
        local_teacher_weight = F.pad(
            full_teacher_weight[start:end],
            (0, 0, 0, local_vocab_size - valid_local_vocab_size),
            value=-1e4,
        )
        local_student_hidden = student_hidden_value.clone().requires_grad_(True)

        gather_calls = 0
        original_all_gather = dist.all_gather_into_tensor

        def counted_all_gather(*args, **kwargs):
            nonlocal gather_calls
            gather_calls += 1
            return original_all_gather(*args, **kwargs)

        dist.all_gather_into_tensor = counted_all_gather
        try:
            actual = distillation._vocab_parallel_fused_linear_reverse_kl(
                local_student_hidden,
                teacher_hidden,
                local_student_weight,
                local_teacher_weight,
                temperature,
                valid_local_vocab_size,
                block_size=2,
                tp_group=tp_group,
                tp_world_size=world_size,
                implementation="torch",
            )
            assert gather_calls == 1
            (actual * token_weights).sum().backward()
            assert gather_calls == 1, "KL backward must not launch another TP collective"
        finally:
            dist.all_gather_into_tensor = original_all_gather

        expected_hidden = student_hidden_value.clone().requires_grad_(True)
        expected_weight = full_student_weight.clone().requires_grad_(True)
        expected = _dense_fused_linear_reverse_kl(
            expected_hidden,
            teacher_hidden,
            expected_weight,
            full_teacher_weight,
            temperature,
            valid_vocab_size,
        )
        (expected * token_weights).sum().backward()

        summed_hidden_grad = local_student_hidden.grad.clone()
        dist.all_reduce(summed_hidden_grad)
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(
            summed_hidden_grad, expected_hidden.grad, rtol=1e-10, atol=1e-10
        )
        torch.testing.assert_close(
            local_student_weight.grad[:valid_local_vocab_size],
            expected_weight.grad[start:end],
            rtol=1e-10,
            atol=1e-10,
        )
        torch.testing.assert_close(
            local_student_weight.grad[valid_local_vocab_size:],
            torch.zeros_like(local_student_weight.grad[valid_local_vocab_size:]),
        )
    finally:
        dist.destroy_process_group()


def test_torch_fused_linear_tp2_real_gloo_matches_dense_and_uses_one_collective():
    import torch.multiprocessing as mp

    world_size = 2
    mp.spawn(
        _torch_fused_linear_tp_worker,
        args=(world_size, _free_port()),
        nprocs=world_size,
        join=True,
    )


@pytest.mark.parametrize(
    "override,match",
    [
        ({"temperature": 0.0}, "temperature"),
        ({"block_size": 0}, "block_size"),
        ({"valid_local_vocab_size": 5}, "valid_local_vocab_size"),
        ({"tp_world_size": 0}, "tp_world_size"),
        ({"implementation": "cuda"}, "implementation"),
    ],
)
def test_torch_fused_linear_rejects_invalid_configuration(override, match):
    kwargs = {
        "student_hidden": torch.zeros(2, 3),
        "teacher_hidden": torch.zeros(2, 4),
        "student_weight": torch.zeros(4, 3),
        "teacher_weight": torch.zeros(4, 4),
        "temperature": 1.0,
        "valid_local_vocab_size": 4,
        "block_size": 2,
        "tp_group": None,
        "tp_world_size": 1,
        "implementation": "torch",
    }
    kwargs.update(override)
    with pytest.raises(ValueError, match=match):
        distillation._vocab_parallel_fused_linear_reverse_kl(**kwargs)
