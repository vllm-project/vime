"""Compatibility import for the original Ascend sparse updater."""

from .update_weight_from_sparse import UpdateWeightFromSparse as UpdateWeightFromSparseHCCL

__all__ = ["UpdateWeightFromSparseHCCL"]
