"""Load the real numerical module without initializing the training backend."""

import importlib.util
import socket
import sys
from pathlib import Path

_path = Path(__file__).resolve().parents[1] / "vime/backends/megatron_utils/full_vocab_kl.py"
_spec = importlib.util.spec_from_file_location(
    "full_vocab_numerics", _path, submodule_search_locations=[str(_path.parent)]
)
distillation = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = distillation
_spec.loader.exec_module(distillation)


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]
