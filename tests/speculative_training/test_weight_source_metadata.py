"""HfWeightSource.metadata must support both call styles.

vLLM 0.34's weight-transfer engines read it as an attribute
(``nccl_engine.py``: ``cls._broadcast_plan(source.metadata)``); callers written
against the older method interface call ``source.metadata()``. A plain
@property breaks the second (``'list' object is not callable``) and a plain
method breaks the first (``'method' object is not iterable``).

``common.py`` lives under ``vime/backends/megatron_utils/``, whose package
``__init__`` pulls in Megatron. Loading the module by file path keeps this test
runnable without a Megatron install.
"""

import importlib.util
import pathlib

import pytest

_MODULE_PATH = (
    pathlib.Path(__file__).resolve().parents[2]
    / "vime"
    / "backends"
    / "megatron_utils"
    / "update_weight"
    / "common.py"
)


def _load_common():
    pytest.importorskip("torch")
    pytest.importorskip("vllm")
    spec = importlib.util.spec_from_file_location("vime_wu_common", _MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _source(common, torch):
    tensor = torch.zeros(4, 2, dtype=torch.float32)

    class _Iterator:
        def get_hf_weight_chunks(self, getter):
            yield [("weight", tensor)]

    return common.HfWeightSource(_Iterator(), lambda: {"weight": tensor})


@pytest.mark.unit
def test_metadata_reads_as_an_attribute():
    """vLLM 0.34 iterates `source.metadata` without calling it."""
    common = _load_common()
    torch = pytest.importorskip("torch")

    entries = list(_source(common, torch).metadata)
    assert [entry.name for entry in entries] == ["weight"]
    assert tuple(entries[0].shape) == (4, 2)


@pytest.mark.unit
def test_metadata_is_also_callable():
    """Older callers still write `source.metadata()`."""
    common = _load_common()
    torch = pytest.importorskip("torch")

    source = _source(common, torch)
    entries = source.metadata()
    assert entries is source.metadata
    assert [entry.name for entry in entries] == ["weight"]
