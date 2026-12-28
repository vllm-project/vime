"""Unit tests for the rollout EOS handling option."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

_tests_root = Path(__file__).resolve().parent
if str(_tests_root) not in sys.path:
    sys.path.insert(0, str(_tests_root))

import _unit_stubs
import pytest

_unit_stubs.install_rollout_optional_stubs()

from vime.rollout import vllm_rollout

NUM_GPUS = 0


@pytest.mark.unit
@pytest.mark.parametrize("ignore_eos", [False, True, None])
def test_generate_state_passes_ignore_eos_to_sampling_params(monkeypatch, ignore_eos):
    args = SimpleNamespace(
        hf_checkpoint="test-model",
        vllm_server_concurrency=1,
        rollout_temperature=0.6,
        rollout_top_p=1.0,
        rollout_top_k=-1,
        rollout_max_response_len=128,
        rollout_stop=None,
        rollout_stop_token_ids=None,
        rollout_skip_special_tokens=False,
        vllm_enable_deterministic_inference=False,
        vllm_dp_size=1,
    )
    if ignore_eos is not None:
        args.rollout_ignore_eos = ignore_eos

    monkeypatch.setattr(vllm_rollout, "load_tokenizer", lambda *args, **kwargs: object())
    monkeypatch.setattr(vllm_rollout, "load_processor", lambda *args, **kwargs: None)
    monkeypatch.setattr(vllm_rollout, "get_rollout_num_engines", lambda args: 1)
    # Bypass SingletonMeta so this unit test stays isolated from other tests.
    state = object.__new__(vllm_rollout.GenerateState)
    vllm_rollout.GenerateState.__init__(state, args)
    expected = ignore_eos if ignore_eos is not None else False
    assert state.sampling_params["ignore_eos"] is expected

    inference_sp = vllm_rollout._build_inference_sampling_params(state.sampling_params)
    assert inference_sp["ignore_eos"] is expected
