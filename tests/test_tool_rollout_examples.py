import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from vime.utils.types import Sample

NUM_GPUS = 0
pytestmark = pytest.mark.unit


class Tokenizer:
    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(char) for char in text]}

    def decode(self, tokens, **kwargs):
        # Generated token IDs deliberately differ from re-encoded text IDs.
        return "".join({900: "tool", 901: "done"}.get(token, chr(token)) for token in tokens)


@pytest.fixture(params=[("retool", "generate_with_retool"), ("search-r1", "generate_with_search")])
def example(request, monkeypatch):
    directory, filename = request.param
    path = Path(__file__).resolve().parents[1] / "examples" / directory
    monkeypatch.syspath_prepend(str(path))
    spec = importlib.util.spec_from_file_location(filename, path / f"{filename}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "GenerateState", lambda args: SimpleNamespace(tokenizer=Tokenizer()))
    config = module.TOOL_CONFIGS if directory == "retool" else module.SEARCH_R1_CONFIGS
    monkeypatch.setitem(config, "max_turns", 2)
    args = SimpleNamespace(
        partial_rollout=False,
        vllm_router_ip="localhost",
        vllm_router_port=8000,
        hf_checkpoint="unused",
        rollout_max_response_len=128,
        rollout_max_context_len=None,
    )
    return module, args


def run(module, args):
    return asyncio.run(
        module.generate(
            args,
            Sample(prompt="question"),
            {"max_new_tokens": 128, "temperature": 1.0, "top_p": 1.0},
        )
    )


def install_turns(module, monkeypatch, *, missing_logprobs=False):
    requests = []

    async def post(url, payload):
        requests.append(payload)
        turn = len(requests)
        choice = {"token_ids": [899 + turn], "finish_reason": "stop"}
        if not missing_logprobs:
            choice["logprobs"] = {"content": [{"logprob": -0.25 * turn}]}
        return {"choices": [choice], "weight_version": str(turn)}

    async def execute(response):
        return ("", True) if response == "done" else ("observation", False)

    monkeypatch.setattr(module, "post", post)
    monkeypatch.setattr(module, "execute_predictions", execute)
    return requests


def test_tool_turns_keep_exact_tokens_masks_logprobs_and_versions(example, monkeypatch):
    module, args = example
    requests = install_turns(module, monkeypatch)
    result = run(module, args)
    observation = [ord(char) for char in "observation"]
    assert requests[1]["token_ids"] == requests[0]["token_ids"] + [900] + observation
    assert requests[0]["sampling_params"]["include_stop_str_in_output"] is True
    assert result.tokens == requests[1]["token_ids"] + [901]
    assert result.loss_mask == [1] + [0] * len(observation) + [1]
    assert result.rollout_log_probs == [-0.25] + [0.0] * len(observation) + [-0.5]
    assert result.weight_versions == ["1", "2"]
    assert result.response == "toolobservationdone"
    assert result.response_length == len(result.loss_mask)
    assert result.status == Sample.Status.COMPLETED


def test_tool_observation_respects_total_response_budget(example, monkeypatch):
    module, args = example
    requests = install_turns(module, monkeypatch)
    args.rollout_max_response_len = 3
    result = run(module, args)
    assert len(requests) == 1
    assert requests[0]["sampling_params"]["max_tokens"] == 3
    assert result.response_length == 3
    assert result.loss_mask == [1, 0, 0]
    assert result.rollout_log_probs == [-0.25, 0.0, 0.0]
    assert result.response == "toolob"
    assert result.status == Sample.Status.TRUNCATED


def test_missing_model_logprobs_are_not_replaced_with_zeros(example, monkeypatch):
    module, args = example
    install_turns(module, monkeypatch, missing_logprobs=True)
    with pytest.raises(ValueError, match="logprob"):
        run(module, args)


@pytest.mark.parametrize("example", [("search-r1", "generate_with_search")], indirect=True)
@pytest.mark.parametrize("format_score", [0.0, 0.2])
def test_search_format_score_changes_structural_reward(example, monkeypatch, format_score):
    module, args = example
    monkeypatch.setitem(module.SEARCH_R1_CONFIGS, "format_score", format_score)
    sample = Sample(
        prompt="<|im_start|>assistant\n",
        response="<think>Reasoning.</think><answer>wrong</answer>",
        label={"ground_truth": {"target": ["correct"]}},
    )
    assert asyncio.run(module.reward_func(args, sample)) == pytest.approx(format_score)


@pytest.mark.parametrize("example", [("retool", "generate_with_retool")], indirect=True)
def test_retool_prompt_preserves_boxed_answer_marker(example):
    module, _ = example
    prompt = module.format_conversation_with_tools("question", tools=module.tool_registry.get_tool_specs())
    assert r"\boxed{your_answer}" in prompt
    assert "\b" not in prompt


@pytest.mark.parametrize("example", [("retool", "generate_with_retool")], indirect=True)
def test_retool_executes_with_one_tool_slot(example, monkeypatch):
    import tool_sandbox

    module, _ = example
    semaphore = asyncio.Semaphore(1)
    monkeypatch.setattr(tool_sandbox, "SEMAPHORE", semaphore)
    monkeypatch.setattr(module, "SEMAPHORE", semaphore, raising=False)

    async def execute():
        return await asyncio.wait_for(module.execute_predictions("<code>print(1 + 1)</code>"), timeout=5)

    observation, done = asyncio.run(execute())
    assert "2" in observation
    assert not done


@pytest.mark.parametrize("example", [("retool", "generate_with_retool")], indirect=True)
@pytest.mark.parametrize(
    "code, allowed",
    [
        ("# perpendicular from E to BC\nprint(100)", True),
        ("from math import sqrt\nprint(sqrt(4))", True),
        ("def can_split_to_desired_property():\n    return True\nprint(can_split_to_desired_property())", True),
        ("property(lambda self: 1)", False),
        ("import math, os", False),
    ],
)
def test_retool_checks_python_code(example, code, allowed):
    module, _ = example
    assert module.tool_registry.python_sandbox._check_code_safety(code)[0] is allowed
