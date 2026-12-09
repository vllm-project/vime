"""CPU tests for teacher-aware FFD microbatch packing (K=1/2) and per-rank grouping."""

from types import SimpleNamespace

import pytest

from vime.utils.dp_schedule import build_dp_schedule


def _args(limit):
    return SimpleNamespace(
        use_dynamic_batch_size=True,
        max_tokens_per_gpu=10,
        micro_batch_size=1,
        balance_data=False,
        balance_by_flops=False,
        full_vocab_distillation=True,
        distill_max_teachers_per_microbatch=limit,
    )


@pytest.mark.parametrize("limit", [1, 2])
def test_teacher_aware_ffd_bounds_teachers_per_mb_and_groups_per_rank(limit):
    lengths = [6, 5, 4, 4, 3, 3, 2, 2]
    teachers = ["t0", "t1", "t0", "t2", "t1", "t2", "t0", "t3"]
    cfg = dict(dp_size=2, cp_size=1, vpp_size=1, microbatch_group_size_per_vp_stage=1)
    partitions, mb_indices, num_mbs, gbs = build_dp_schedule(
        _args(limit),
        cfg,
        lengths,
        global_batch_size=len(lengths),
        rollout_indices=list(range(len(lengths))),
        teacher_names=teachers,
    )
    assert gbs == [len(lengths)]
    assert sum(len(p) for p in partitions) == len(lengths)
    assert sorted(i for p in partitions for i in p) == list(range(len(lengths)))
    assert len(set(len(mbs) for mbs in mb_indices)) == 1
    assert num_mbs == [len(mb_indices[0])]
    for rank, (part, mbs) in enumerate(zip(partitions, mb_indices, strict=True)):
        keys = []
        for mb in mbs:
            mb_teachers = {teachers[part[i]] for i in mb}
            mb_tokens = sum(lengths[part[i]] for i in mb)
            assert (
                len(mb_teachers) <= limit
            ), f"rank {rank} exceeded limit {limit}: {mb_teachers}"
            if len(mb) > 1:
                assert mb_tokens <= 10
            keys.append(tuple(sorted(mb_teachers)))
        assert keys == sorted(
            keys
        ), f"rank {rank} microbatches not grouped by teacher set: {keys}"


def test_teacher_aware_packing_rejects_invalid_limit():
    cfg = dict(dp_size=1, cp_size=1, vpp_size=1, microbatch_group_size_per_vp_stage=1)
    with pytest.raises(ValueError, match="limit of 1 or 2"):
        build_dp_schedule(
            _args(3),
            cfg,
            [4, 4],
            global_batch_size=2,
            rollout_indices=[0, 1],
            teacher_names=["a", "b"],
        )
