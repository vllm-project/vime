"""Whole-response exclusion and per-teacher microbatch concatenation checks."""

import ast
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vime.utils.dp_schedule import valid_rollouts_per_step


def test_valid_counts_follow_rollout_order_and_keep_siblings_together():
    assert valid_rollouts_per_step([9, 4, 9, 7, 2], [0, 0, 2, 0, 0], [2, 2]) == [1, 0]
    assert valid_rollouts_per_step([9, 4], [2, 2], [2]) == [2]


@pytest.mark.parametrize("valid_count", [0, 1, 2])
def test_real_step_keeps_scheduler_count_separate_from_loss_normalizer(
    monkeypatch, valid_count
):
    path = Path(__file__).resolve().parents[1] / "vime/backends/megatron_utils/model.py"
    tree = ast.parse(path.read_text())
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "train_one_step"
    )
    args = SimpleNamespace(
        custom_megatron_before_train_step_hook_path=None,
        seq_length=32,
        micro_batch_size=1,
        decoder_seq_length=None,
        check_for_nan_in_loss_and_grad=True,
        ci_test=False,
        calculate_per_token_loss=False,
    )
    reduce = Mock(return_value={"loss": 0.0})
    namespace = dict(
        __name__="vime.backends.megatron_utils.model",
        __package__="vime.backends.megatron_utils",
        torch=torch,
        get_args=lambda: args,
        get_forward_backward_func=lambda: (lambda **kw: []),
        _wrap_forward_step_with_microbatch_pbar=lambda fn, pbar: fn,
        train_metric_utils=SimpleNamespace(reduce_train_step_metrics=reduce),
        mpu=SimpleNamespace(
            is_pipeline_last_stage=lambda **kw: True,
            get_context_parallel_world_size=lambda: 8,
            get_data_parallel_group=lambda **kw: None,
        ),
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            fn,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    import vime.backends.megatron_utils.teacher_head_step as heads

    monkeypatch.setattr(
        heads, "teacher_prefetch_step", lambda *a: nullcontext((None, None))
    )
    optimizer = Mock()
    optimizer.step.return_value = (True, 1.0, 0)
    scheduler = Mock()
    iterator = SimpleNamespace(rollout_data={"loss_global_batch_sizes": [valid_count]})
    metrics, norm = namespace["train_one_step"](
        args, 0, 0, [iterator], [Mock()], optimizer, scheduler, 1, 2
    )
    assert reduce.call_args.kwargs["step_global_batch_size"] == max(1, valid_count)
    assert metrics["valid_rollouts"] == valid_count
    assert metrics["skipped_empty_batch"] == (valid_count == 0)
    if valid_count:
        optimizer.step.assert_called_once()
        scheduler.step.assert_called_once_with(increment=2)
    else:
        optimizer.step.assert_not_called()
        scheduler.step.assert_not_called()
        assert norm == 0


def test_excluded_microbatch_keeps_hidden_and_lm_head_in_backward(monkeypatch):
    from megatron.core import mpu

    from vime.backends.megatron_utils import distillation, loss, teacher_head_step

    monkeypatch.setattr(mpu, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(loss, "get_responses", lambda hidden, **kw: [(hidden[0], None)])
    monkeypatch.setattr(teacher_head_step, "get_teacher_head_manager", lambda *a: None)
    args = SimpleNamespace(distillation=SimpleNamespace(teachers={"a": {}}))
    hidden = torch.randn(1, 2, 3, requires_grad=True)
    head = torch.randn(7, 3, requires_grad=True)
    batch = dict(
        teacher_hidden_states=[None],
        teacher_names=["a"],
        total_lengths=[3],
        response_lengths=[2],
        unconcat_tokens=[torch.tensor([1, 2, 3])],
        loss_masks=[torch.zeros(2)],
    )
    value, metrics = distillation.full_vocab_loss(
        args, batch, hidden, lambda x: x.sum(), head
    )
    value.backward()
    assert value.item() == 0 and metrics["full_vocab_kl"].item() == 0
    assert hidden.grad is not None and not hidden.grad.any()
    assert head.grad is not None and not head.grad.any()
    batch["loss_masks"][0][0] = 1
    with pytest.raises(ValueError, match="Missing teacher"):
        distillation.full_vocab_loss(args, batch, hidden, lambda x: x.sum(), head)
