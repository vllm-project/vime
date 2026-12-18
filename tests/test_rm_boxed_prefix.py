"""CPU unit tests for the ``boxed_`` rm_type prefix in ``async_rm``.

``boxed_<type>`` grades only the last ``\\boxed{}`` answer of a response.
For graders that do not look for ``\\boxed{}`` (f1, gpqa) ``async_rm``
extracts it first. ``math`` and ``deepscaler`` extract it themselves, so
they must receive the full response or every sample scores 0.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

pytest.importorskip("aiohttp")
pytest.importorskip("httpx")

from vime.rollout.rm_hub import async_rm
from vime.utils.types import Sample


NUM_GPUS = 0


def _reward(rm_type: str, response: str, label, metadata: dict | None = None):
    args = SimpleNamespace(custom_rm_path=None, rm_type=rm_type)
    sample = Sample(response=response, label=label, metadata=metadata or {})
    return asyncio.run(async_rm(args, sample))


@pytest.mark.unit
@pytest.mark.parametrize("rm_type", ["math", "boxed_math"])
@pytest.mark.parametrize(
    ("response", "label", "expected"),
    [
        (r"So the answer is \boxed{5}.", "5", 1),
        (r"So the answer is \boxed{5}.", 5, 1),
        (r"So the answer is \boxed{\frac{1}{2}}.", "0.5", 1),
        (r"So the answer is \boxed{5}.", "6", 0),
        ("So the answer is 5.", "5", 0),
    ],
)
def test_boxed_math_matches_math(rm_type, response, label, expected):
    assert _reward(rm_type, response, label) == expected


@pytest.mark.unit
@pytest.mark.parametrize("rm_type", ["deepscaler", "boxed_deepscaler"])
@pytest.mark.parametrize(
    ("response", "label", "expected"),
    [
        (r"Scratch \boxed{9}</think>Final: \boxed{42}", "42", 1),
        ("Answer: \\boxed{42}<|im_end|>", "42", 1),
        (r"Scratch \boxed{9}</think>Final: \boxed{42}", "9", 0),
        (r"\boxed{42}", "42", 0),
    ],
)
def test_boxed_deepscaler_matches_deepscaler(rm_type, response, label, expected):
    assert _reward(rm_type, response, label) == expected


@pytest.mark.unit
def test_boxed_prefix_still_extracts_for_graders_without_boxed_support():
    response = r"The capital is \boxed{Paris}, not Lyon or Nice."
    assert _reward("f1", response, "Paris") < 1.0
    assert _reward("boxed_f1", response, "Paris") == 1.0
    assert _reward("boxed_f1", "The capital is Paris.", "Paris") == 0.0


@pytest.mark.unit
@pytest.mark.parametrize(
    ("rm_type", "sent"),
    [
        ("remote_rm", r"The capital is \boxed{Paris}."),
        ("boxed_remote_rm", "Paris"),
    ],
)
def test_boxed_remote_rm_sends_the_boxed_answer(monkeypatch, rm_type, sent):
    from vime.rollout import rm_hub

    payloads = []

    class _Response:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def raise_for_status(self):
            pass

        async def json(self):
            return 1

    class _Session:
        def post(self, url, json):
            payloads.append(json)
            return _Response()

    monkeypatch.setattr(rm_hub, "_get_shared_session", lambda: _Session())
    args = SimpleNamespace(custom_rm_path=None, rm_type=rm_type, rm_url="http://rm")
    sample = Sample(prompt="q", response=r"The capital is \boxed{Paris}.", label="Paris", metadata={})
    assert asyncio.run(async_rm(args, sample)) == 1
    assert payloads == [{"prompt": "q", "response": sent, "label": "Paris"}]
