"""Step-scoped teacher head/state lookahead on Megatron's loss pipeline stage."""

from contextlib import ExitStack, contextmanager

import torch

from .teacher_head import TeacherHeadManager, TeacherHeadStore

_managers = {}


def get_teacher_head_manager(args, device, local_vocab_size):
    from megatron.core import mpu

    config = args.distillation
    tp_size, tp_rank = (
        mpu.get_tensor_model_parallel_world_size(),
        mpu.get_tensor_model_parallel_rank(),
    )
    budget = config.head.get("host_cache_bytes", 0)
    slots = max(1, config.head.get("max_teachers_per_microbatch", 0))
    key = (
        tuple(config.checkpoints.items()),
        str(device),
        tp_rank,
        tp_size,
        local_vocab_size,
        args.vocab_size,
        budget,
        slots,
    )
    if key not in _managers:
        for manager in _managers.values():
            manager.release_gpu()
            manager.store.clear()
        _managers.clear()
        store = TeacherHeadStore(
            config.checkpoints,
            tp_rank=tp_rank,
            tp_size=tp_size,
            local_vocab_size=local_vocab_size,
            vocab_size=args.vocab_size,
            host_cache_bytes=budget,
            minimum_slots=2 * slots,
            pin_memory=torch.device(device).type == "cuda",
        )
        _managers[key] = TeacherHeadManager(store, device)
    return _managers[key]


def offload_teacher_heads():
    for manager in _managers.values():
        manager.release_gpu()


@contextmanager
def teacher_prefetch_step(args, model, data_iterator, num_microbatches):
    from megatron.core import mpu

    config = getattr(args, "distillation", None)
    head_step = hidden_step = None
    with ExitStack() as resources:
        if (
            config
            and mpu.is_pipeline_last_stage(ignore_virtual=True)
            and (config.head.get("prefetch") or config.hidden_prefetch)
        ):
            from .cp_utils import response_ranges_for_microbatch_with_cp
            from .teacher_hidden import HiddenStateRequest, TeacherHiddenPrefetch

            module = model[0]
            while hasattr(module, "module"):
                module = module.module
            language = getattr(module, "language_model", module)
            weight = (
                language.shared_embedding_or_output_weight()
                if language.share_embeddings_and_output_weights
                else language.output_layer.weight
            )
            iterator = data_iterator[0]
            data = iterator.rollout_data
            indices = iterator.micro_batch_indices[
                iterator.offset : iterator.offset + num_microbatches
            ]
            if len(indices) != num_microbatches:
                raise ValueError(
                    "Teacher prefetch plan is shorter than the training step"
                )
            if config.head.get("prefetch"):
                manager = get_teacher_head_manager(
                    args, weight.device, weight.shape[0]
                )
                plans = [[data["teacher_names"][i] for i in mb] for mb in indices]
                head_step = resources.enter_context(
                    manager.start_step(plans, config.head["max_teachers_per_microbatch"])
                )
            if config.hidden_prefetch:
                allgather_cp = bool(getattr(args, "allgather_cp", False))
                pad_mult = int(getattr(args, "data_pad_size_multiplier", 128))
                plans = []
                for mb in indices:
                    mb_totals = [data["total_lengths"][i] for i in mb]
                    mb_resps = [data["response_lengths"][i] for i in mb]
                    mb_ranges = response_ranges_for_microbatch_with_cp(
                        mb_totals,
                        mb_resps,
                        allgather_cp=allgather_cp,
                        data_pad_size_multiplier=pad_mult,
                    )
                    plans.append(
                        [
                            HiddenStateRequest(
                                data["teacher_hidden_states"][i],
                                data["response_lengths"][i],
                                ranges,
                            )
                            for i, ranges in zip(mb, mb_ranges, strict=True)
                        ]
                    )
                hidden_step = resources.enter_context(
                    TeacherHiddenPrefetch(plans, weight.device)
                )
        yield head_step, hidden_step
