# Adapted from https://github.com/PeterGriffinJin/Search-R1/blob/ceee7b89655ed52f205b9beb98e1190c3eedcfb0/search_r1/llm_agent/generation.py
# Supports local and Google search with token-aligned rollout log probabilities.
# Adapted for vLLM /inference/v1/generate endpoint (disagg API)

import asyncio
import re

from qa_em_format import compute_score_em

from vime.rollout.vllm_rollout import (
    GenerateState,
    _build_inference_sampling_params,
    _inference_generate_meta_info,
    _inference_generate_tokens_and_logprobs,
)
from vime.utils.http_utils import post
from vime.utils.types import Sample

# Configuration for Search-R1
SEARCH_R1_CONFIGS = {
    # ============== General Configuration ==============
    "max_turns": 2,
    "topk": 3,
    "search_concurrency": 8,  # TODO: temporarily lowered for CPU-based Faiss retrieval; restore to 256 once NPU-accelerated Faiss is available
    # ============== Search Backend Selection ==============
    "search_backend": "local",  # Options: "local" or "google"
    # ============== Local Search Configuration ==============
    # (Only used when search_backend="local")
    "local": {
        "search_url": "http://127.0.0.1:8000/retrieve",  # URL of your local retrieval server
        "proxy": None,  # Set to your proxy if needed
    },
    # ============== Google Search Configuration ==============
    # (Only used when search_backend="google")
    "google": {
        "api_key": "your_api_key_here",  # Replace with your actual API key
        "snippet_only": True,  # Set to True to only return snippets
        "proxy": None,  # Set to your proxy if needed
    },
    # ============== Reward Model Configuration ==============
    "format_score": 0.2,
}


SEMAPHORE = asyncio.Semaphore(SEARCH_R1_CONFIGS["search_concurrency"])


def _passages2string(retrieval_result):
    """
    Convert retrieval results to a formatted string.
    This function works with both google_search and local_search results.
    """
    format_reference = ""
    for idx, doc_item in enumerate(retrieval_result):
        content = doc_item["document"]["contents"]
        title = content.split("\n")[0]
        text = "\n".join(content.split("\n")[1:])
        format_reference += f"Doc {idx+1}(Title: {title}) {text}\n"

    return format_reference


async def search(query: str) -> str:
    """
    Perform search using either local search engine or Google search.
    The search backend is determined by SEARCH_R1_CONFIGS["search_backend"].
    """
    backend = SEARCH_R1_CONFIGS["search_backend"]

    if backend == "local":
        from local_search_server import local_search

        local_config = SEARCH_R1_CONFIGS["local"]
        result = await local_search(
            local_config["search_url"],
            query,
            SEARCH_R1_CONFIGS["topk"],
            proxy=local_config["proxy"],
        )
    elif backend == "google":
        from google_search_server import google_search

        google_config = SEARCH_R1_CONFIGS["google"]
        result = await google_search(
            google_config["api_key"],
            query,
            SEARCH_R1_CONFIGS["topk"],
            snippet_only=google_config["snippet_only"],
            proxy=google_config["proxy"],
        )
    else:
        raise ValueError(f"Unknown search backend: {backend}. " f"Must be either 'local' or 'google'.")

    return _passages2string(result)


def postprocess_predictions(prediction: str):
    pattern = r"<(search|answer)>(.*?)</\1>"
    match = re.search(pattern, prediction, re.DOTALL)
    if match:
        content = match.group(2).strip()  # Return only the content inside the tags
        action = match.group(1)
    else:
        content = ""
        action = None

    return action, content


async def execute_predictions(prediction: str) -> tuple[str, bool]:
    action, content = postprocess_predictions(prediction)

    if action == "search":
        search_query = content
        async with SEMAPHORE:
            search_results = await search(search_query)
        next_obs = f"\n\n<information>{search_results.strip()}</information>\n\n"
        done = False
    elif action == "answer":
        next_obs = ""
        done = True
    else:
        next_obs = "\nMy previous action is invalid. \
If I want to search, I should put the query between <search> and </search>. \
If I want to give the final answer, I should put the answer between <answer> and </answer>. Let me try again.\n"
        done = False

    return next_obs, done


async def generate(args, sample: Sample, sampling_params) -> Sample:
    """Keep generated tokens and masked search observations in one trajectory."""
    assert not args.partial_rollout, "Partial rollout is not supported for this function."
    state = GenerateState(args)
    url = f"http://{args.vllm_router_ip}:{args.vllm_router_port}/inference/v1/generate"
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
        {**sampling_params, "stop": list(dict.fromkeys([*stops, "</search>", "</answer>"])), "no_stop_trim": True}
    )
    sample.status = Sample.Status.TRUNCATED
    for _ in range(SEARCH_R1_CONFIGS["max_turns"]):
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
        assert observation, "Next observation should not be empty."
        tokens = state.tokenizer(observation, add_special_tokens=False)["input_ids"]
        remaining = max_context_length - len(sample.tokens)
        clipped = len(tokens) > remaining
        tokens = tokens[: max(remaining, 0)]
        if clipped:
            observation = state.tokenizer.decode(tokens, skip_special_tokens=False)
        sample.append_response_tokens(args, tokens=tokens, text=observation, trainable=False)
        if clipped:
            break
    return sample


async def reward_func(args, sample, **kwargs):
    """The reward function for retrieval-based question answering.

    Args:
        args: the arguments
        sample: the sample to evaluate
    """
    if not isinstance(sample, Sample):
        raise TypeError("Sample must be an instance of Sample class.")

    score = compute_score_em(
        solution_str=sample.prompt + sample.response,
        ground_truth=sample.label["ground_truth"],
        structure_format_score=SEARCH_R1_CONFIGS["format_score"],
    )

    return score
