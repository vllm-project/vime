"""Shared CPU test helpers for speculative-training tests."""


class _FakeAccel:
    """Minimal stand-in for vime.utils.accelerator.Accelerator."""

    def __init__(self, device_type="cpu", backend="gloo", index=0):
        self.device_type = device_type
        self.communication_backend_name = backend
        self._index = index

    def device(self, index=None):
        import torch

        if self.device_type == "cpu":
            return torch.device("cpu")
        return torch.device(self.device_type, self._index if index is None else index)

    def current_device(self):
        return self._index


def _fake_accel(device_type="cpu", backend="gloo"):
    return lambda: _FakeAccel(device_type, backend)


def _manifest():
    return {
        "target_weight_version": "7",
        "draft_features_ref": "features",
        "draft_target_lm_head_ref": "head",
    }
