"""Configuration validation shared by argument parsing and learner entry."""


def validate_teacher_head_options(args):
    mode = getattr(args, "distill_head_mode", "legacy")
    hidden_prefetch = getattr(args, "distill_hidden_states_prefetch", False)
    limit = getattr(args, "distill_max_teachers_per_microbatch", 0)
    if mode not in ("legacy", "cached", "prefetch") or limit not in (0, 1, 2):
        raise ValueError("Invalid teacher head mode or per-microbatch teacher limit")
    if getattr(args, "distill_head_host_cache_bytes", 0) < 0:
        raise ValueError("--distill-head-host-cache-bytes must be nonnegative")
    if (mode != "legacy" or limit or hidden_prefetch) and not getattr(
        args, "full_vocab_distillation", False
    ):
        raise ValueError("Teacher head optimization requires --full-vocab-distillation")
    if limit or mode == "prefetch":
        if not getattr(args, "use_dynamic_batch_size", False):
            raise ValueError("Teacher-aware packing requires dynamic batching")
    if limit or mode == "prefetch" or hidden_prefetch:
        if (getattr(args, "virtual_pipeline_model_parallel_size", None) or 1) != 1:
            raise ValueError(
                "Teacher head packing/prefetch requires non-interleaved pipeline execution"
            )
    if mode == "prefetch" or hidden_prefetch:
        if mode == "prefetch" and not limit:
            raise ValueError(
                "Head prefetch requires --distill-max-teachers-per-microbatch 1 or 2"
            )
        if getattr(args, "recompute_loss_function", False):
            raise ValueError("Head prefetch does not support --recompute-loss-function")
        if getattr(args, "enable_mtp_training", False):
            raise ValueError("Head prefetch does not support MTP")
