"""Ascend NPU support for Vime.

Loaded through NPUAccelerator hooks or device-specific model dispatch.
Importing this package imports no vendor runtime: each integration loads
the Ascend stack when it needs it.
"""
