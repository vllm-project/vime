import asyncio
import importlib.util
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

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


def run(module, args, *, prompt="question"):
    return asyncio.run(
        module.generate(
            args,
            Sample(prompt=prompt),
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
    if hasattr(module, "_STOP_TAGS"):
        assert "</tool_call>" in requests[0]["sampling_params"]["stop"]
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
        ("import math, os", False),
        ("from datetime import sys as other; print(other.modules)", False),
        ("import random; print(random._os.getcwd())", False),
        ("import fractions; print(fractions.sys.modules)", False),
    ],
)
def test_retool_checks_python_code(example, code, allowed):
    module, _ = example
    assert module.tool_registry.python_sandbox._check_code_safety(code)[0] is allowed


@pytest.mark.parametrize("example", [("retool", "generate_with_retool")], indirect=True)
@pytest.mark.parametrize(
    "code, expected",
    [
        ("file = 2\nprint(file + 1)", "Output:\n3"),
        ("input = [1, 2]\nprint(sum(input))", "Output:\n3"),
        ("def add(input):\n    return input + 1\nprint(add(2))", "Output:\n3"),
        ("from math import sqrt as input\nprint(input(4))", "Output:\n2.0"),
        ("def open(x):\n    return x * 2\nf = open\nprint(f(3))", "Output:\n6"),
        ('text = """first\nsecond"""\nprint(repr(text))', "Output:\n'first\\nsecond'"),
        (
            "class Box:\n    @staticmethod\n    def double(x):\n        return x * 2\nprint(Box.double(2))",
            "Output:\n4",
        ),
        ("class Box:\n    pass\nobj = Box()\nobj._value = 2\nprint(obj._value)", "Output:\n2"),
        ("print(isinstance(2, int), issubclass(int, int), type(2) is int)", "Output:\nTrue True True"),
        ("class Box:\n    @property\n    def value(self):\n        return 2\nprint(Box().value)", "Output:\n2"),
    ],
)
def test_retool_executes_source_without_reserving_variable_names(example, monkeypatch, code, expected):
    import tool_sandbox

    monkeypatch.setattr(tool_sandbox, "check_and_cleanup_memory", lambda: None)
    result = asyncio.run(tool_sandbox.PythonSandbox(timeout=5).execute_code(code))
    assert result == expected


@pytest.mark.parametrize("example", [("retool", "generate_with_retool")], indirect=True)
@pytest.mark.parametrize(
    "code",
    ["f = open; print(f)", "f = eval; print(f)", "print(sys.modules)", "f = compile; print(f)"],
)
def test_retool_does_not_expose_restricted_builtins_or_wrapper_imports(example, code):
    import tool_sandbox

    result = asyncio.run(tool_sandbox.PythonSandbox(timeout=5).execute_code(code))
    assert result.startswith("Error:")
    assert "Output:" not in result


@pytest.mark.parametrize("example", [("retool", "generate_with_retool")], indirect=True)
@pytest.mark.parametrize("structured", [False, True])
def test_retool_generation_preserves_prompt_roles(example, monkeypatch, structured):
    module, args = example
    requests = install_turns(module, monkeypatch)
    prompt = [
        {"role": "system", "content": "Keep this system instruction."},
        {"role": "user", "content": "Earlier question."},
        {"role": "assistant", "content": "Earlier answer."},
        {"role": "user", "content": "Current question."},
    ]
    run(module, args, prompt=prompt if structured else "Current question.")
    rendered = "".join(chr(token) for token in requests[0]["token_ids"])
    if structured:
        assert rendered.startswith("<|im_start|>systemKeep this system instruction.")
        assert "<|im_start|>userEarlier question.<|im_end|>" in rendered
        assert "<|im_start|>assistantEarlier answer.<|im_end|>" in rendered
        assert len(prompt) == 4 and prompt[0]["role"] == "system"
    else:
        assert rendered.count("<|im_start|>system") == 1
    assert "<|im_start|>userCurrent question.<|im_end|>" in rendered
    assert rendered.rstrip().endswith("<|im_start|>assistant")


@pytest.mark.parametrize("example", [("retool", "generate_with_retool")], indirect=True)
@pytest.mark.parametrize("global_apply_chat_template", [False, True])
def test_retool_rejects_double_chat_templating(example, monkeypatch, global_apply_chat_template):
    module, args = example
    install_turns(module, monkeypatch)
    args.apply_chat_template = global_apply_chat_template
    prompt = "<|im_start|>user\nQuestion<|im_end|>"
    with pytest.raises(ValueError, match="apply-chat-template"):
        run(module, args, prompt=prompt)


@pytest.mark.parametrize("example", [("retool", "generate_with_retool")], indirect=True)
def test_retool_honors_unformatted_eval_input_with_global_template_enabled(example, monkeypatch):
    from vime.utils.eval_config import build_eval_dataset_configs

    module, args = example
    args.apply_chat_template = True
    dataset = build_eval_dataset_configs(
        args, [{"name": "tools", "path": "unused", "apply_chat_template": False}], {}
    )[0]
    assert dataset.apply_chat_template is False
    requests = install_turns(module, monkeypatch)
    result = run(module, args, prompt=[{"role": "user", "content": "Question"}])
    assert result.status == Sample.Status.COMPLETED
    assert requests


@pytest.mark.parametrize("example", [("retool", "generate_with_retool")], indirect=True)
@pytest.mark.parametrize("role", ["tool", "system"])
def test_retool_rejects_unsupported_message_roles(example, role):
    module, _ = example
    with pytest.raises(ValueError, match="system message"):
        module.format_conversation_with_tools(
            [{"role": "user", "content": "Question"}, {"role": role, "content": "Followup"}]
        )


@pytest.fixture
def search_module(monkeypatch):
    def load(filename):
        path = Path(__file__).resolve().parents[1] / "examples" / "search-r1" / f"{filename}.py"
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        return module

    return load


@pytest.mark.parametrize(
    "answers, expected",
    [("cat", False), (["cat"], False), (["", "the", "!!!"], False), ("Earth", True), (["cat", "Earth"], True)],
)
def test_search_retrieval_matches_whole_nonempty_answers(search_module, answers, expected):
    module = search_module("qa_em_format")
    assert module.is_retrieval_correct("<information>The Moon orbits Earth.</information>", answers) is expected


@pytest.mark.parametrize("query_count", [1, 2, 3])
@pytest.mark.parametrize("return_scores", [False, True])
def test_retriever_endpoint_preserves_query_groups(search_module, monkeypatch, query_count, return_scores):
    from fastapi.testclient import TestClient

    module = search_module("local_dense_retriever/retrieval_server")
    docs = [[{"id": str(i), "contents": f"passage {i}"}] for i in range(query_count)]
    scores = [[0.5] for _ in docs]
    monkeypatch.setattr(
        module,
        "retriever",
        SimpleNamespace(batch_search=lambda **kwargs: (docs, scores) if kwargs["return_score"] else docs),
        raising=False,
    )
    with TestClient(module.app) as client:
        response = client.post(
            "/retrieve", json={"queries": ["question"] * query_count, "topk": 1, "return_scores": return_scores}
        )
    assert response.status_code == 200
    expected = [[{"document": group[0], "score": 0.5}] for group in docs] if return_scores else docs
    assert response.json() == {"result": expected}


def test_gpu_retriever_uses_its_initialization_thread(search_module, monkeypatch):
    module = search_module("local_dense_retriever/retrieval_server")
    threads = []

    def search(**kwargs):
        threads.append(threading.get_ident())
        return [[]]

    with ThreadPoolExecutor(max_workers=1) as gpu_thread, ThreadPoolExecutor(max_workers=4) as callers:
        initialized_on = gpu_thread.submit(threading.get_ident).result()
        monkeypatch.setattr(module, "retrieval_executor", gpu_thread, raising=False)
        monkeypatch.setattr(module, "retriever", SimpleNamespace(batch_search=search), raising=False)
        futures = [
            callers.submit(module.retrieve_endpoint, module.QueryRequest(queries=["q"], topk=1)) for _ in range(4)
        ]
        assert [future.result() for future in futures] == [{"result": [[]]}] * 4
    assert threads == [initialized_on] * 4


@pytest.mark.parametrize(
    "payload, status, expected, error",
    [
        (
            {"result": [[{"id": "1", "contents": "Title\nPassage"}]]},
            200,
            [{"document": {"contents": "Title\nPassage"}}],
            None,
        ),
        ({"result": [[]]}, 200, [], None),
        ({}, 503, None, aiohttp.ClientResponseError),
        ({}, 200, None, KeyError),
        ({"result": []}, 200, None, ValueError),
    ],
)
def test_local_search_distinguishes_results_from_backend_errors(search_module, payload, status, expected, error):
    module = search_module("local_search_server")

    async def check():
        async def retrieve(request):
            assert await request.json() == {"queries": ["question"], "topk": 3, "return_scores": False}
            return web.json_response(payload, status=status)

        app = web.Application()
        app.router.add_post("/retrieve", retrieve)
        async with TestServer(app) as server:
            url = str(server.make_url("/retrieve"))
            if error:
                with pytest.raises(error):
                    await module.local_search(url, "question", top_k=3)
            else:
                assert await module.local_search(url, "question", top_k=3) == expected
        with pytest.raises(aiohttp.ClientConnectionError):
            await module.local_search(url, "question", top_k=3)

    asyncio.run(check())


def test_google_encoding_detection_runs_off_event_loop(search_module, monkeypatch):
    pytest.importorskip("chardet", reason="Google search requires the optional chardet dependency")
    module = search_module("google_search_server")
    detection_threads = []
    text = "Café"

    def detect(raw):
        detection_threads.append(threading.get_ident())
        assert raw == text.encode("latin-1")
        return {"encoding": "latin-1"}

    monkeypatch.setattr(module.chardet, "detect", detect)

    async def check():
        async def page(request):
            return web.Response(body=text.encode("latin-1"))

        app = web.Application()
        app.router.add_get("/", page)
        loop_thread = threading.get_ident()
        async with TestServer(app) as server, aiohttp.ClientSession() as session:
            assert await module.fetch(session, str(server.make_url("/")), asyncio.Semaphore(1)) == text
        assert len(detection_threads) == 1
        assert detection_threads[0] != loop_thread

    asyncio.run(check())


@pytest.mark.parametrize("example", [("retool", "generate_with_retool")], indirect=True)
@pytest.mark.parametrize("raw_newline", [False, True])
def test_retool_parses_multiline_tool_json(example, raw_newline):
    module, _ = example
    code = "print(1)\nprint(2)"
    payload = json.dumps({"name": "code_interpreter", "arguments": {"code": code}}, indent=2)
    if raw_newline:
        payload = payload.replace("\\n", "\n")
    assert module.postprocess_predictions(f"<tool_call>{payload}</tool_call>") == ("code", code)


@pytest.mark.parametrize("example", [("retool", "generate_with_retool")], indirect=True)
@pytest.mark.parametrize("response, correct", [("I cannot solve it.", False), (r"Answer: \boxed{42}", True)])
def test_retool_reward_does_not_grade_the_prompt(example, response, correct):
    module, args = example
    sample = Sample(
        prompt=r"The question contains \boxed{42}.", response=response, label="42", status=Sample.Status.COMPLETED
    )
    assert asyncio.run(module.reward_func(args, sample))["acc"] is correct


@pytest.mark.parametrize("example", [("retool", "generate_with_retool")], indirect=True)
@pytest.mark.parametrize("cancel", [False, True])
def test_retool_reaps_subprocess_on_timeout_or_cancellation(example, monkeypatch, cancel):
    import tool_sandbox

    started = asyncio.Event()
    processes = []
    create_subprocess = asyncio.create_subprocess_exec

    async def create(*args, **kwargs):
        process = await create_subprocess(*args, **kwargs)
        processes.append(process)
        started.set()
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create)
    monkeypatch.setattr(tool_sandbox, "check_and_cleanup_memory", lambda: None)
    sandbox = tool_sandbox.PythonSandbox(timeout=0.2, memory_limit="100MB")

    async def check():
        task = asyncio.create_task(sandbox.execute_code("while True:\n    pass"))
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            await asyncio.sleep(0.01)
            assert not task.done(), "Code execution blocked the event loop"
            if cancel:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                assert "timed out" in await task
            assert len(processes) == 1
            assert processes[0].returncode is not None
            assert processes[0].stdout.at_eof() and processes[0].stderr.at_eof()
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(check())


@pytest.mark.parametrize("example", [("retool", "generate_with_retool")], indirect=True)
def test_retool_enforces_configured_memory_limit(example, monkeypatch):
    import tool_sandbox

    monkeypatch.setattr(tool_sandbox, "check_and_cleanup_memory", lambda: None)
    sandbox = tool_sandbox.PythonSandbox(timeout=5, memory_limit="64MB")
    result = asyncio.run(sandbox.execute_code("data = bytearray(128 * 1024 * 1024)\nprint(len(data))"))
    assert "MemoryError" in result


@pytest.mark.parametrize("example", [("retool", "generate_with_retool")], indirect=True)
def test_retool_cleanup_tolerates_libc_without_malloc_trim(example, monkeypatch):
    import ctypes
    import tool_sandbox

    monkeypatch.setattr(ctypes, "CDLL", lambda path: SimpleNamespace())
    monkeypatch.setattr(tool_sandbox.gc, "collect", lambda: None)
    tool_sandbox.aggressive_cleanup_memory()
