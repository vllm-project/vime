"""Draft algorithms exposed to :class:`ExternalDraftTrainer`."""

from . import dspark, eagle3
from .base import DraftAlgorithm

ALGORITHMS: dict[str, DraftAlgorithm] = {
    dspark.ALGORITHM.name: dspark.ALGORITHM,
    eagle3.ALGORITHM.name: eagle3.ALGORITHM,
}


def get_algorithm(name: str) -> DraftAlgorithm:
    """Return the hook bundle for ``--draft-algorithm``."""

    key = str(name).lower()
    try:
        return ALGORITHMS[key]
    except KeyError as exc:
        raise ValueError(f"No draft algorithm registered for {name!r}; known: {sorted(ALGORITHMS)}") from exc


__all__ = ["ALGORITHMS", "DraftAlgorithm", "get_algorithm"]
