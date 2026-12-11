import argparse
import sys
import types
from argparse import Namespace

import pytest

from vime.backends.megatron_utils.update_weight import create_weight_updater
from vime.utils import accelerator


NUM_GPUS = 0


@pytest.fixture(autouse=True)
def isolate_accelerator_selection(monkeypatch):
    monkeypatch.setattr(accelerator, "_ACCELERATOR", None)


class _FakeUpdater:
    def __init__(self, args, model, weights_getter, *, model_name, quantization_config):
        self.args = args
        self.model = model
        self.weights_getter = weights_getter
        self.model_name = model_name
        self.quantization_config = quantization_config
        self.weight_version = 0


@pytest.mark.unit
@pytest.mark.parametrize(
    ("mode", "transport", "colocate", "module_name", "class_name"),
    [
        pytest.param("delta", "disk", False, "update_weight_from_disk_delta", "UpdateWeightFromDiskDelta", id="delta"),
        pytest.param(
            "delta",
            "sparse_hccl",
            False,
            "update_weight_from_sparse",
            "UpdateWeightFromSparse",
            id="sparse-hccl-delta",
        ),
        pytest.param("delta", "sparse", False, "update_weight_from_sparse", "UpdateWeightFromSparse", id="sparse-gpu"),
        pytest.param(
            "delta", "sparse_nccl", False, "update_weight_from_sparse", "UpdateWeightFromSparse", id="sparse-nccl"
        ),
        pytest.param("full", "disk", False, "update_weight_from_disk", "UpdateWeightFromDisk", id="disk"),
        pytest.param("full", "nccl", True, "update_weight_from_tensor", "UpdateWeightFromTensor", id="colocated"),
        pytest.param(
            "full",
            "nccl",
            False,
            "update_weight_from_distributed",
            "UpdateWeightFromDistributed",
            id="distributed",
        ),
    ],
)
def test_create_weight_updater_selects_implementation(monkeypatch, mode, transport, colocate, module_name, class_name):
    monkeypatch.setenv("VIME_ACCELERATOR", "npu" if transport == "sparse_hccl" else "cuda")
    full_module_name = f"vime.backends.megatron_utils.update_weight.{module_name}"
    fake_module = types.ModuleType(full_module_name)
    setattr(fake_module, class_name, _FakeUpdater)
    monkeypatch.setitem(sys.modules, full_module_name, fake_module)

    args = Namespace(
        update_weight_mode=mode,
        update_weight_transport=transport,
        update_weight_start_version=7,
        colocate=colocate,
    )
    model = [object()]

    def weights_getter():
        return {"weight": object()}

    updater = create_weight_updater(
        args,
        model,
        weights_getter,
        model_name="model",
        quantization_config=None if transport.startswith("sparse") else {"quant_method": "test"},
    )

    assert isinstance(updater, _FakeUpdater)
    assert updater.args is args
    assert updater.model is model
    assert updater.weights_getter is weights_getter
    assert updater.model_name == "model"
    assert updater.quantization_config == (None if transport.startswith("sparse") else {"quant_method": "test"})
    assert updater.weight_version == 7


@pytest.mark.unit
@pytest.mark.parametrize("transport", ["nccl", "disk", "sparse", "sparse_nccl", "sparse_hccl"])
def test_transport_options_are_registered_once(transport):
    from vime.utils.arguments import get_vime_extra_args_provider

    parser = get_vime_extra_args_provider()(argparse.ArgumentParser())
    args = parser.parse_args(
        [
            "--rollout-batch-size",
            "1",
            "--update-weight-transport",
            transport,
        ]
    )
    assert args.update_weight_transport == transport
    assert args.update_weight_delta_batch_diff == 32
    assert args.update_weight_delta_batch_gather == 32


@pytest.mark.unit
@pytest.mark.parametrize("quantization,error", [({"quant_method": "test"}, NotImplementedError)])
def test_sparse_options_rejected_before_import(monkeypatch, quantization, error):
    monkeypatch.setenv("VIME_ACCELERATOR", "npu")
    args = Namespace(
        update_weight_mode="delta",
        update_weight_transport="sparse_hccl",
        colocate=False,
    )
    with pytest.raises(error):
        create_weight_updater(args, [], lambda: {}, model_name="test", quantization_config=quantization)


@pytest.mark.unit
@pytest.mark.parametrize(
    "platform,mode,colocate",
    [
        ("cuda", "delta", False),
        ("npu", "full", False),
        ("npu", "full", True),
        ("npu", "delta", True),
    ],
)
def test_sparse_invalid_combinations_fail_before_import(monkeypatch, platform, mode, colocate):
    monkeypatch.setenv("VIME_ACCELERATOR", platform)
    args = Namespace(update_weight_mode=mode, update_weight_transport="sparse_hccl", colocate=colocate)
    with pytest.raises(ValueError, match="Sparse transport requires|Unknown weight transport"):
        create_weight_updater(args, [], lambda: {}, model_name="test", quantization_config=None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
