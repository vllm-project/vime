from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from vime.backends.megatron_utils.teacher_head import TeacherHeadManager, TeacherHeadStore

NUM_GPUS = 0


def make_store(tmp_path, **kwargs):
    weights = {
        name: torch.arange(15, dtype=torch.float32).reshape(5, 3) + offset
        for name, offset in (("a", 0), ("b", 20), ("c", 40))
    }
    checkpoints = {}
    for name, weight in weights.items():
        path = tmp_path / name
        path.mkdir(exist_ok=True)
        (path / "config.json").write_text('{"tie_word_embeddings": false}')
        save_file({"lm_head.weight": weight}, str(path / "model.safetensors"))
        checkpoints[name] = str(path)
    return (
        TeacherHeadStore(checkpoints, tp_rank=1, tp_size=2, local_vocab_size=3, vocab_size=5, **kwargs),
        weights,
    )


def test_local_shard_padding_and_lru_budget(tmp_path):
    store, weights = make_store(tmp_path, host_cache_bytes=72)
    for name in ("a", "b", "a", "c"):
        tensor = store.get(name)
        torch.testing.assert_close(tensor[:2], weights[name][3:])
        assert torch.count_nonzero(tensor[2]) == 0
        assert store.bytes <= 72
    assert list(store.entries) == ["a", "c"]
    assert store.loads == 3
    assert store.specs["a"].valid_rows == 2


def test_eviction_waits_for_host_transfer(tmp_path):
    store, _ = make_store(tmp_path, host_cache_bytes=36)
    calls = []
    store.get("a")
    store.mark_transfer("a", SimpleNamespace(synchronize=lambda: calls.append("finished")))
    store.get("b")
    assert calls == ["finished"]
    assert store.bytes == 36
    store.clear()
    assert store.bytes == 0


def test_manager_does_not_overwrite_autograd_saved_head(tmp_path):
    store, weights = make_store(tmp_path, host_cache_bytes=36)
    manager = TeacherHeadManager(store, "cpu")
    hidden = torch.ones(1, 3, requires_grad=True)
    a, _ = manager.get("a")
    loss = torch.nn.functional.linear(hidden, a).sum()
    manager.get("b")
    manager.release_gpu()
    loss.backward()
    torch.testing.assert_close(hidden.grad, weights["a"][3:].sum(0, keepdim=True))
    assert manager.tensor is None


def test_budget_rejects_less_than_one_shard(tmp_path):
    with pytest.raises(ValueError, match="at least 36"):
        make_store(tmp_path, host_cache_bytes=35)


def test_unknown_teacher_fails(tmp_path):
    store, _ = make_store(tmp_path)
    with pytest.raises(ValueError, match="No frozen output head"):
        store.get("missing")


def test_bank_cannot_be_overwritten_before_all_backward_users_finish(tmp_path):
    store, weights = make_store(tmp_path)
    manager = TeacherHeadManager(store, "cpu")
    step = manager.start_step([["a"], ["b"], ["c"]], 1)
    first = step.begin(0)
    one, two = first.lease(), first.lease()
    first.seal()
    one.complete()
    with pytest.raises(RuntimeError, match="needed by backward"):
        step.begin(1)
    torch.testing.assert_close(first.step.banks[0]["tensors"][0][:2], weights["a"][3:])
    two.complete()
    step.close()
    assert manager.step is None


def test_double_buffer_reuses_labels_and_drains_host_cache(tmp_path):
    store, _ = make_store(tmp_path, host_cache_bytes=36)
    manager = TeacherHeadManager(store, "cpu")
    with manager.start_step([["a"], ["b"], ["a"], ["c"]], 1) as step:
        for i in range(4):
            batch = step.begin(i)
            lease = batch.lease()
            batch.seal()
            lease.complete()
        assert step.head_copies == 3
        assert store.bytes <= store.budget
    assert manager.step is None
    assert all(not bank["tensors"] for bank in step.banks)


@pytest.mark.parametrize(
    "override",
    [
        dict(virtual_pipeline_model_parallel_size=2),
        dict(recompute_loss_function=True),
        dict(full_vocab_distillation=False),
        dict(distill_max_teachers_per_microbatch=0),
    ],
)
def test_prefetch_rejects_unsupported_execution(override):
    from vime.utils.teacher_head_config import validate_teacher_head_options

    args = dict(
        distill_head_mode="prefetch",
        distill_max_teachers_per_microbatch=2,
        full_vocab_distillation=True,
        use_dynamic_batch_size=True,
    )
    with pytest.raises(ValueError):
        validate_teacher_head_options(SimpleNamespace(**(args | override)))


@pytest.mark.parametrize("pp_size", [1, 2, 4])
@pytest.mark.parametrize("cp_size", [1, 2, 4, 8])
@pytest.mark.parametrize("mode", ["cached", "prefetch"])
def test_teacher_packing_and_prefetch_allow_non_interleaved_pp(pp_size, cp_size, mode):
    from vime.utils.teacher_head_config import validate_teacher_head_options

    validate_teacher_head_options(
        SimpleNamespace(
            distill_head_mode=mode,
            distill_max_teachers_per_microbatch=2,
            full_vocab_distillation=True,
            use_dynamic_batch_size=True,
            pipeline_model_parallel_size=pp_size,
            context_parallel_size=cp_size,
            virtual_pipeline_model_parallel_size=None,
        )
    )


@pytest.mark.parametrize(
    "override",
    [
        dict(virtual_pipeline_model_parallel_size=2),
        dict(recompute_loss_function=True),
        dict(enable_mtp_training=True),
        dict(full_vocab_distillation=False),
    ],
)
def test_hidden_prefetch_validates_execution_even_without_head_prefetch(override):
    from vime.utils.teacher_head_config import validate_teacher_head_options

    args = dict(
        distill_head_mode="cached",
        distill_hidden_states_prefetch=True,
        full_vocab_distillation=True,
        context_parallel_size=4,
        pipeline_model_parallel_size=4,
    )
    validate_teacher_head_options(SimpleNamespace(**args))
    validate_teacher_head_options(SimpleNamespace(**(args | dict(allgather_cp=True))))
    with pytest.raises(ValueError):
        validate_teacher_head_options(SimpleNamespace(**(args | override)))


def test_find_lm_head_supports_head_weight(tmp_path):
    from vime.backends.megatron_utils.teacher_head import find_lm_head

    ckpt = tmp_path / "dsv41"
    ckpt.mkdir()
    (ckpt / "config.json").write_text('{"tie_word_embeddings": false}')
    save_file({"head.weight": torch.zeros(5, 3, dtype=torch.bfloat16)}, str(ckpt / "model.safetensors"))
    path, name = find_lm_head(ckpt)
    assert path == ckpt / "model.safetensors" and name == "head.weight"
