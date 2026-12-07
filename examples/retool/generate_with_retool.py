# Adapted from https://github.com/volcengine/verl/blob/cb809d66e46dfd3342d008628891a14a054fa424/recipe/retool/retool.py
# Adapted for vLLM /inference/v1/generate endpoint (disagg API)
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

try:
    from jinja2 import Template
except ImportError as e:
    raise ImportError("Jinja2 is required. Please install it with: pip install jinja2") from e

from vime.rollout.vllm_rollout import (
    GenerateState,
    _build_inference_sampling_params,
    _inference_generate_meta_info,
    _inference_generate_tokens_and_logprobs,
)
from vime.utils.http_utils import post
from vime.utils.types import Sample

# Import reward models
try:
    from vime.rollout.rm_hub.math_dapo_utils import compute_score as math_dapo_compute_score
except ImportError as e:
    raise ImportError("MathDapo is not installed") from e

# Import tool sandbox functionality
from tool_sandbox import SEMAPHORE, TOOL_CONFIGS, tool_registry

# Jinja2 template for tool-enabled conversations
TOOL_TEMPLATE = """<|im_start|>system
{%- if messages[0]['role'] == 'system' %}
{{- messages[0]['content'] }}
{%- else %}
You are a helpful assistant.
{%- endif %}
{%- if tools %}
# Tools

You can write Python code to solve problems. Put your code between <code> and </code> tags. The code will be executed and you will see the output.
When you have the final answer, write it as: Answer: \boxed{your_answer}
{%- endif %}
<|im_end|>
{%- for message in messages %}
{%- if message['role'] == 'user' %}
<|im_start|>user
{{- message['content'] }}<|im_end|>
{%- elif message['role'] == 'assistant' %}
<|im_start|>assistant
{{- message['content'] }}<|im_end|>
{%- endif %}
{%- endfor %}
<|im_start|>assistant
"""


def format_conversation_with_tools(
    prompt: str, tools: list[dict[str, Any]] = None, system_prompt: str = None, messages: list[dict[str, Any]] = None
) -> str:
    """Format conversation using Jinja2 template with tool support"""
    template = Template(TOOL_TEMPLATE)

    # Prepare messages
    messages_to_render = []

    # Always add system message - use provided one or default
    if system_prompt:
        system_content = system_prompt
    else:
        system_content = "You are a helpful assistant that solves " "mathematical problems step by step."

    messages_to_render.append({"role": "system", "content": system_content})

    # Add user message if provided
    if prompt:
        messages_to_render.append({"role": "user", "content": prompt})

    # Add assistant responses from previous turns if provided
    if messages:
        messages_to_render.extend(messages)

    # Render template
    formatted_text = template.render(messages=messages_to_render, tools=tools or [])

    return formatted_text


def postprocess_predictions(prediction: str):
    """Extract action and content from prediction string"""
    # Check for Answer: \boxed{...} format (only format we need for math_dapo)
    # Use a more robust regex that handles nested braces
    answer_pattern = r"Answer:\s*\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}"
    answer_match = re.search(answer_pattern, prediction, re.DOTALL)
    if answer_match:
        content = answer_match.group(1).strip()
        return "answer", content

    # Then check for <tool_call> tags (new format from Jinja2 template)
    tool_call_pattern = r"<tool_call>\s*(\{.*?\})\s*</tool_call>"
    tool_call_match = re.search(tool_call_pattern, prediction, re.DOTALL)
    if tool_call_match:
        try:
            import json

            # Clean up the JSON string by removing newlines and extra
            # whitespace
            json_str = tool_call_match.group(1)
            # Replace newlines in string values with \n
            json_str = json_str.replace("\n", "\\n")
            tool_call_data = json.loads(json_str)
            tool_name = tool_call_data.get("name")
            arguments = tool_call_data.get("arguments", {})

            if tool_name == "code_interpreter":
                code = arguments.get("code", "")
                if code.strip():
                    return "code", code
        except (json.JSONDecodeError, KeyError, AttributeError):
            pass

    # Then check for <code> tags
    code_pattern = r"<code>(.*?)</code>"
    code_match = re.search(code_pattern, prediction, re.DOTALL)
    if code_match:
        content = code_match.group(1).strip()
        return "code", content

    # Finally check for ```python code blocks (lowest priority)
    python_code_pattern = r"```python\s*(.*?)\s*```"
    python_code_match = re.search(python_code_pattern, prediction, re.DOTALL)
    if python_code_match:
        content = python_code_match.group(1).strip()
        return "code", content

    return None, ""


async def execute_predictions(prediction: str) -> tuple[str, bool]:
    """Execute predictions and return results"""
    action, content = postprocess_predictions(prediction)

    if action == "code":
        # Content is already the Python code (extracted by
        # postprocess_predictions)
        code = content.strip()
        if code:
            async with SEMAPHORE:
                result = await tool_registry.execute_tool("code_interpreter", {"code": code})
            next_obs = f"\n\n<interpreter>\n{result}\n</interpreter>\n\n"
            done = False
        else:
            next_obs = "\n\n<interpreter>\nError: No Python code found\n</interpreter>\n\n"
            done = False
    elif action == "answer":
        next_obs = ""
        done = True
    else:
        next_obs = (
            "\nMy previous action is invalid. "
            "If I want to execute code, I should put the code between "
            "<code> and </code>. "
            "If I want to give the final answer, I should write "
            "'Answer: ' followed by a boxed expression. Let me try again.\n"
        )
        done = False

    return next_obs, done


# Stop tags: make the inference engine STOP at the tool boundary.
# "Answer:" was previously included, but it caused the engine to stop
# immediately after "Answer:" before the model could generate "\boxed{...}",
# resulting in invalid actions and reward=-1 every time.  The model now
# completes its answer naturally; execute_predictions detects the
# Answer: \boxed{...} pattern and sets done=True, ending the turn cleanly.
_STOP_TAGS = ["</code>"]


async def generate(args, sample: Sample, sampling_params) -> Sample:
    """Generate tool turns while preserving vLLM token and training metadata."""
    assert not args.partial_rollout, "Partial rollout is not supported for this function."
    state = GenerateState(args)
    url = f"http://{args.vllm_router_ip}:{args.vllm_router_port}/inference/v1/generate"

    raw_prompt = sample.prompt
    if isinstance(raw_prompt, list):
        raw_prompt = "".join(message.get("content", "") for message in raw_prompt)
    if "<|im_start|>" in raw_prompt:
        raw_prompt = re.sub(r"<\|im_start\|>(?:system|user|assistant)\n?", "", raw_prompt)
        raw_prompt = raw_prompt.replace("<|im_end|>", "").strip()
    sample.prompt = format_conversation_with_tools(prompt=raw_prompt, tools=tool_registry.get_tool_specs())
    sample.tokens = state.tokenizer(sample.prompt, add_special_tokens=False)["input_ids"]
    sample.response = ""
    sample.response_length = 0
    sample.loss_mask = []
    sample.rollout_log_probs = []
    max_context_length = len(sample.tokens) + args.rollout_max_response_len
    if getattr(args, "rollout_max_context_len", None):
        max_context_length = min(max_context_length, args.rollout_max_context_len)

    stops = sampling_params.get("stop") or []
    if isinstance(stops, str):
        stops = [stops]
    inference_params = _build_inference_sampling_params(
        {**sampling_params, "stop": list(dict.fromkeys([*stops, *_STOP_TAGS])), "no_stop_trim": True}
    )
    sample.status = Sample.Status.TRUNCATED
    tool_call_count = 0
    consecutive_memory_errors = 0
    for turn in range(TOOL_CONFIGS["max_turns"]):
        remaining = max_context_length - len(sample.tokens)
        if remaining <= 0:
            break
        output = await post(
            url,
            {
                "model": args.hf_checkpoint,
                "token_ids": list(sample.tokens),
                "sampling_params": {**inference_params, "max_tokens": min(inference_params["max_tokens"], remaining)},
            },
        )
        choice = output["choices"][0]
        tokens, log_probs = _inference_generate_tokens_and_logprobs(choice)
        response = state.tokenizer.decode(tokens, skip_special_tokens=False) if tokens else ""
        sample.append_response_tokens(
            args,
            tokens=tokens,
            log_probs=log_probs,
            text=response,
            meta_info=_inference_generate_meta_info(output),
        )
        finish_reason = choice.get("finish_reason") or "stop"
        if finish_reason in {"abort", "cancelled"}:
            sample.status = Sample.Status.ABORTED
            break
        sample.status = Sample.Status.TRUNCATED
        if finish_reason == "length":
            break

        observation, done = await execute_predictions(response)
        if done:
            sample.status = Sample.Status.COMPLETED
            break
        if "Memory usage too high" in observation:
            consecutive_memory_errors += 1
            if consecutive_memory_errors >= TOOL_CONFIGS.get("max_consecutive_memory_errors", 3):
                break
        else:
            consecutive_memory_errors = 0
        if "<interpreter>" in observation:
            tool_call_count += 1
        assert observation, "Next observation should not be empty."
        tokens = state.tokenizer(observation, add_special_tokens=False)["input_ids"]
        remaining = max_context_length - len(sample.tokens)
        clipped = len(tokens) > remaining
        tokens = tokens[: max(remaining, 0)]
        if clipped:
            observation = state.tokenizer.decode(tokens, skip_special_tokens=False)
        sample.append_response_tokens(args, tokens=tokens, text=observation, trainable=False)
        logger.debug(
            "ReTool turn=%d tool_calls=%d response_tokens=%d", turn + 1, tool_call_count, sample.response_length
        )
        if clipped or tool_call_count >= TOOL_CONFIGS["max_tool_calls"]:
            break

    sample.tool_call_count = tool_call_count
    sample.payload_text = sample.prompt + sample.response
    sample.payload_has_system = "<|im_start|>system" in sample.payload_text
    sample.payload_has_tools = "# Tools" in sample.payload_text
    return sample


async def reward_func(args, sample, **kwargs):
    """Tool call reward function using math_dapo as primary reward model"""
    if not isinstance(sample, Sample):
        raise TypeError("Sample must be an instance of Sample class.")

    # Truncated samples: neutral reward — not right, not wrong, just incomplete.
    if sample.status == Sample.Status.TRUNCATED:
        return {"score": 0.0, "acc": False, "pred": ""}

    # Build complete solution string.
    # sample.prompt may be a list of message dicts; flatten to plain text.
    if isinstance(sample.prompt, list):
        prompt_str = "".join(m.get("content", "") for m in sample.prompt)
    else:
        prompt_str = sample.prompt
    solution_str = prompt_str + sample.response

    # Get ground truth answer - label is a string, not a dict
    ground_truth = sample.label if sample.label is not None else ""

    # Get tool call count as num_turns
    num_turns = getattr(sample, "tool_call_count", 0)

    # use \\boxed{...} answer
    result = math_dapo_compute_score(solution_str, ground_truth, strict_box_verify=True)

    # Reward shaping:
    #   Correct + no tools    → 1.0  (pure reasoning, best)
    #   Correct + tools       → 1.0 + bonus (tools helped, still good)
    #   Wrong + no tools      → 0.0  (neutral — model didn't even try tools)
    #   Wrong + tools         → small positive (encourages exploration,
    #                           but capped low to avoid reward hacking:
    #                           the model should not prefer tool-calling
    #                           over getting the right answer)
    if result["score"] > 0:
        result["score"] = 1.0 + min(0.2, num_turns * 0.05)
    else:
        result["score"] = min(0.1, num_turns * 0.02)

    if result["pred"] is None:
        result["pred"] = ""

    return result
