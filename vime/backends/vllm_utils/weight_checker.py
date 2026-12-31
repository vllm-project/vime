"""Validate rank coverage and responses from the vLLM weight checker."""

import re
from collections.abc import Sequence
from itertools import product

_KEY_PATTERN = re.compile(r"(dp\d+:pp\d+:pcp\d+:tp\d+):(.+)")
_DIGEST_PATTERN = re.compile(r"[0-9a-f]{64}")


def _parallel_int(config: dict, key: str, *, default: int = 1, minimum: int = 1, nullable: bool = False) -> int:
    value = config.get(key, default)
    if value is None and nullable:
        return default
    invalid = f"Invalid parallel configuration for weight checking: {key} must be an integer >= {minimum}"
    if isinstance(value, str):
        try:
            value = int(value)
        except ValueError as error:
            raise ValueError(invalid) from error
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(invalid)
    return value


def expected_rank_prefixes(config: dict) -> set[str]:
    if not isinstance(config, dict):
        raise ValueError("Invalid parallel configuration for weight checking: expected an object")
    # The worker uses the global DP index even when dense models remap the process-group rank.
    dp_start = _parallel_int(config, "data_parallel_index", default=0, minimum=0)
    dp_size = _parallel_int(config, "data_parallel_size")
    # External/hybrid load balancers expose only the DP ranks owned by this endpoint.
    local_only = config.get("data_parallel_external_lb") or config.get("data_parallel_hybrid_lb")
    if local_only:
        dp_size = _parallel_int(config, "data_parallel_size_local", nullable=True)
    # An explicitly addressed local worker owns a single DP rank.
    if config.get("data_parallel_rank_local") is not None:
        _parallel_int(config, "data_parallel_rank_local", minimum=0)
        dp_size = 1
    pp_size = _parallel_int(config, "pipeline_parallel_size")
    pcp_size = _parallel_int(config, "prefill_context_parallel_size")
    tp_size = _parallel_int(config, "tensor_parallel_size")
    return {
        f"dp{dp}:pp{pp}:pcp{pcp}:tp{tp}"
        for dp, pp, pcp, tp in product(
            range(dp_start, dp_start + dp_size), range(pp_size), range(pcp_size), range(tp_size)
        )
    }


def validate_checksums(response: dict, expected_ranks: Sequence[str]) -> dict[str, str]:
    checksums = response.get("checksums") if isinstance(response, dict) else None
    if not isinstance(checksums, dict) or not checksums:
        raise ValueError("Weight checker checksum response requires a nonempty checksums object")
    ranks = set()
    for key, digest in checksums.items():
        match = _KEY_PATTERN.fullmatch(key) if isinstance(key, str) else None
        if match is None or not isinstance(digest, str) or _DIGEST_PATTERN.fullmatch(digest) is None:
            raise ValueError(f"Invalid weight checksum entry {key!r}")
        ranks.add(match[1])
    if ranks != set(expected_ranks):
        raise ValueError(
            f"Weight checker rank coverage differs: missing={sorted(set(expected_ranks) - ranks)}, "
            f"unexpected={sorted(ranks - set(expected_ranks))}"
        )
    return dict(checksums)


def validate_compare_response(response: object) -> list[str]:
    """Return mismatched keys from a well-formed weight comparison response."""
    if not isinstance(response, dict):
        raise ValueError(f"Invalid weight checker compare response {response!r}")
    matched = response.get("match")
    mismatches = response.get("mismatches")
    if (
        not isinstance(matched, bool)
        or not isinstance(mismatches, list)
        or not all(isinstance(key, str) and key for key in mismatches)
        or matched == bool(mismatches)
    ):
        raise ValueError(f"Invalid weight checker compare response {response!r}")
    return mismatches
