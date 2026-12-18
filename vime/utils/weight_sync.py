"""Weight transport configuration and cache refresh policy."""

from argparse import Namespace


def normalize_weight_transport(transport: str) -> str:
    """Accept old launchers' backend names only on their matching platform."""
    if transport not in {"sparse_nccl", "sparse_hccl"}:
        return transport

    from vime.utils import accelerator

    backend = accelerator.weight_transfer_backend("sparse")
    if transport != backend:
        raise ValueError(f"Requested {transport!r}, but the selected accelerator uses {backend!r}")
    return "sparse"


def validate_weight_transport(args: Namespace) -> str:
    """Validate both driver arguments and trainer-side role overrides."""
    transport = normalize_weight_transport(args.update_weight_transport)
    if transport == "sparse":
        from vime.utils import accelerator

        if args.update_weight_mode != "delta":
            raise ValueError("Sparse transport requires --update-weight-mode=delta.")
        accelerator.weight_transfer_backend("sparse")
    if args.update_weight_mode == "delta":
        if transport not in {"disk", "sparse"}:
            raise ValueError(
                f"--update-weight-mode=delta requires --update-weight-transport=disk or sparse, got {transport!r}."
            )
        if args.colocate:
            raise ValueError("--update-weight-mode=delta is not supported with --colocate.")
    return transport


def should_flush_cache(flush_cache_interval: int, weight_version: int, initial_weight_version: int = 0) -> bool:
    """Refresh at startup and every N subsequent syncs; nonpositive preserves KV.

    The first publication flushes even when resuming with a nonzero version.
    The subsequent schedule keeps its phase relative to version 1.
    A full refresh aborts requests; other updates pause them in place.
    """
    return weight_version == initial_weight_version + 1 or (
        flush_cache_interval > 0 and (weight_version - 1) % flush_cache_interval == 0
    )


def weight_update_pause_mode(*, flush_cache: bool, resume_generation: bool) -> str:
    """Abort in-flight requests for a flush or deferred resume. Cache clearing is a separate RPC."""
    return "abort" if flush_cache or not resume_generation else "in_place"
