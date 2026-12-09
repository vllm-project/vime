"""Multi-teacher full-vocabulary scoring integrated with vLLM AuxOutput rollout."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

import aiohttp

from vime.utils.hidden_states import (
    decode_aux_hidden_states,
    decode_hidden_states,
    get_process_aux_object_store,
)
from vime.utils.processing_utils import load_tokenizer

logger = logging.getLogger(__name__)


def _sanitize_key_segment(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", name).strip("-")
    return cleaned or "teacher"


def _base_url(url: str) -> str:
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, "", "", ""))


@dataclass
class DistillationConfig:
    teachers: dict[str, dict[str, str]]
    parallelism: str = "auto"
    schedule: str = "batch"
    metadata_key: str = "teacher"
    transport: str = "mooncake"
    object_store: str = "mooncake"
    object_store_extra_config: dict[str, Any] = field(default_factory=dict)
    temperature: float = 1.0
    token_chunk_size: int = 256
    concurrency: int = 16
    kernel: str = "triton"
    head: dict = field(default_factory=dict)
    hidden_prefetch: bool = False
    explicit_fields: frozenset = field(default_factory=frozenset, init=False)
    checkpoints: dict[str, str] = field(default_factory=dict, init=False)
    key_prefixes: dict[str, str] = field(default_factory=dict, init=False)

    def __post_init__(self):
        if (
            not self.teachers
            or self.parallelism not in ("sequential", "auto")
            or self.schedule not in ("batch", "pipeline")
        ):
            raise ValueError(
                "distillation requires named teachers, parallelism sequential|auto, schedule batch|pipeline"
            )
        if self.transport not in ("base64", "mooncake", "aux_objects") or self.kernel not in ("torch", "triton"):
            raise ValueError("Unsupported distillation transport or kernel")
        if not isinstance(self.object_store, str) or not self.object_store:
            raise ValueError("distillation.object_store must be a nonempty string")
        if not isinstance(self.object_store_extra_config, dict):
            raise ValueError("distillation.object_store_extra_config must be a mapping")
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("distillation.temperature must be finite and positive")
        if self.token_chunk_size <= 0 or self.concurrency <= 0 or not self.metadata_key:
            raise ValueError("Distillation chunk size, concurrency and metadata key must be positive/nonempty")
        if set(self.head) - {"prefetch", "host_cache_bytes", "max_teachers_per_microbatch"}:
            raise ValueError("Unknown distillation.head option")
        if type(self.head.get("prefetch", False)) is not bool or type(self.hidden_prefetch) is not bool:
            raise ValueError("Distillation prefetch controls must be boolean")
        for name, spec in self.teachers.items():
            if not isinstance(name, str) or not name or not isinstance(spec, dict):
                raise ValueError("Each teacher must have a nonempty name and a mapping")
            if set(spec) not in ({"model"}, {"url", "checkpoint"}, {"url", "checkpoint", "key_prefix"}):
                raise ValueError(f"Teacher {name}: use model, or url and checkpoint")

    @property
    def uses_aux_objects(self) -> bool:
        return self.transport in ("mooncake", "aux_objects")

    def resolved_store_extra_config(self) -> dict[str, Any]:
        cfg = dict(self.object_store_extra_config)
        if self.object_store == "mooncake":
            cfg.setdefault("hard_pin", True)
            env_cfg = os.environ.get("MOONCAKE_AUX_CONFIG_PATH") or os.environ.get("MOONCAKE_CONFIG_PATH")
            if env_cfg and "config_path" not in cfg:
                cfg["config_path"] = env_cfg
        return cfg

    def resolve(self, models, args):
        by_name = {model.name: model for model in models}
        run_tag = uuid.uuid4().hex[:12]
        for name, spec in self.teachers.items():
            if "model" in spec:
                model_name = spec["model"]
                if model_name not in by_name:
                    raise ValueError(f"Teacher {name} references unknown vllm model {model_name!r}")
                model = by_name[model_name]
                model.resolve(args)
                if model.update_weights or not model.server_groups:
                    raise ValueError(f"Teacher {name} must be a frozen serving model")
                if any(g.worker_type == "encoder" for g in model.server_groups):
                    raise ValueError(f"Teacher {name} cannot use encoder-only disaggregation groups")
                self.checkpoints[name] = model.server_groups[0].overrides["model_path"]
                if model_name not in self.key_prefixes:
                    self.key_prefixes[model_name] = f"opd-{_sanitize_key_segment(model_name)}-{run_tag}"
            else:
                self.checkpoints[name] = spec["checkpoint"]
                if "key_prefix" in spec:
                    self.key_prefixes[f"@ext:{name}"] = spec["key_prefix"]
        return self


def configure_distillation(args):
    """Opt in through --vllm-config; leave existing RL and sampled OPD unchanged."""
    args.distillation = None
    if not getattr(args, "vllm_config", None):
        return
    from vime.backends.vllm_utils.vllm_config import VllmConfig

    config = VllmConfig.from_yaml(args.vllm_config)
    if config.distillation is None:
        return
    for key, option in (("parallelism", "opd_teacher_parallelism"), ("schedule", "opd_rollout_schedule")):
        value = getattr(args, option, None)
        if value is not None:
            if key in config.distillation.explicit_fields and getattr(config.distillation, key) != value:
                raise ValueError(f"distillation.{key} conflicts with --{option.replace('_', '-')}")
            setattr(config.distillation, key, value)
    args.distillation = config.distillation.resolve(config.models, args)
    if args.distillation.schedule == "pipeline":
        for model in config.models:
            model.resolve(args)
        if not config.models or not config.models[0].update_weights:
            raise ValueError("pipeline requires the student as the first serving model")
        if (
            getattr(args, "rollout_function_path", "vime.rollout.vllm_rollout.generate_rollout")
            != "vime.rollout.vllm_rollout.generate_rollout"
        ):
            import inspect

            from vime.utils.misc import load_function

            from .vllm_rollout import generate_rollout

            if inspect.unwrap(load_function(args.rollout_function_path)) is not generate_rollout:
                raise ValueError("pipeline requires the accepted-sample events of the standard vLLM rollout")
        for name in ("rollout_sample_filter_path", "rollout_all_samples_process_path", "load_debug_rollout_data"):
            if getattr(args, name, None):
                raise ValueError(f"pipeline does not support post-acceptance mutation through {name}")
        if not getattr(args, "rollout_max_context_len", None):
            raise ValueError("pipeline requires rollout-max-context-len to bound queued input tokens")

    args.opd_teacher_model_names = list(
        dict.fromkeys(spec["model"] for spec in args.distillation.teachers.values() if "model" in spec)
    )
    args.opd_rollout_schedule = args.distillation.schedule
    for name in (
        "use_opd",
        "use_critic",
        "enable_mtp_training",
        "recompute_loss_function",
        "use_score_centering",
        "use_tis",
    ):
        if getattr(args, name, False):
            raise ValueError(f"Full-vocabulary distillation does not support {name}")
    if getattr(args, "rollout_data_transport", "object-store") == "straw":
        raise ValueError(
            "Full-vocabulary distillation currently requires in-memory rollout_data_transport (object-store or nixl)"
        )
    if args.advantage_estimator == "ppo":
        raise ValueError("Full-vocabulary distillation does not use a critic")
    if getattr(args, "virtual_pipeline_model_parallel_size", None):
        raise ValueError("Full-vocabulary distillation does not yet support VPP")
    if args.kl_coef or args.use_kl_loss or args.entropy_coef:
        raise ValueError("Full-vocabulary distillation is a separate loss; disable policy KL/entropy terms")
    if args.custom_convert_samples_to_train_data_path:
        raise ValueError("Custom train-data conversion must explicitly support teacher payloads")
    args.full_vocab_distillation = True
    args.distill_head_mode = "prefetch" if args.distillation.head.get("prefetch", False) else "cached"
    args.distill_max_teachers_per_microbatch = args.distillation.head.get("max_teachers_per_microbatch", 0)
    args.distill_head_host_cache_bytes = args.distillation.head.get("host_cache_bytes", 0)
    args.distill_hidden_states_prefetch = args.distillation.hidden_prefetch
    from vime.utils.teacher_head_config import validate_teacher_head_options

    validate_teacher_head_options(args)
    args.loss_type = "full_vocab_distillation"
    args.compute_advantages_and_returns = False
    if not args.custom_rm_path and not args.rm_type:
        args.custom_rm_path = "vime.rollout.distillation.zero_training_reward"


async def zero_training_reward(args, sample, **kwargs):
    if kwargs.get("evaluation", False):
        from vime.rollout.rm_hub import builtin_async_rm

        return await builtin_async_rm(args, sample)
    return 0.0


def select_teacher(sample, config):
    name = (sample.metadata or {}).get(config.metadata_key)
    if name is None and len(config.teachers) == 1:
        name = next(iter(config.teachers))
    if name not in config.teachers:
        raise ValueError(f"Sample {sample.index} has unknown teacher {name!r}")
    return name


def _load_teacher_shape_and_dtype(checkpoint: str, *, force_fp16: bool = False) -> tuple[int, str]:
    cfg = json.loads((Path(checkpoint) / "config.json").read_text())
    text_cfg = cfg.get("text_config") or cfg
    hidden_size = int(text_cfg["hidden_size"])
    if force_fp16:
        return hidden_size, "float16"
    raw_dtype = str(text_cfg.get("torch_dtype") or cfg.get("torch_dtype") or "bfloat16").replace("torch.", "")
    return hidden_size, raw_dtype if raw_dtype in ("float16", "bfloat16", "float32") else "bfloat16"


async def _build_multimodal_teacher_body(
    session: aiohttp.ClientSession,
    target_url: str,
    model_path: str,
    sample: Any,
    input_tokens: list[int],
    sampling_params: dict[str, Any],
    cache_salt: str,
) -> dict[str, Any]:
    """Render VLM multimodal inputs via ``/v1/chat/completions/render`` and align
    placeholders to ``input_tokens`` for teacher AuxOutput scoring."""
    mm_inputs = getattr(sample, "multimodal_inputs", None)
    if not mm_inputs:
        return {"token_ids": input_tokens, "cache_salt": cache_salt, "sampling_params": sampling_params}

    from vime.utils.processing_utils import build_multimodal_messages

    messages = build_multimodal_messages(getattr(sample, "prompt", ""), mm_inputs)
    if not messages:
        return {"token_ids": input_tokens, "cache_salt": cache_salt, "sampling_params": sampling_params}

    from vime.rollout.vllm_rollout import (
        _align_mm_feature_placeholders_to_tokens,
        _coerce_flat_int_token_ids,
        _mm_render_response_to_generate_body,
    )

    async with session.post(
        f"{_base_url(target_url)}/v1/chat/completions/render",
        json={"model": model_path, "messages": messages},
    ) as resp:
        resp.raise_for_status()
        render_data = await resp.json()

    body = _mm_render_response_to_generate_body(render_data, model_path)
    canonical = _coerce_flat_int_token_ids(input_tokens)
    _align_mm_feature_placeholders_to_tokens(body, canonical)
    body["token_ids"] = canonical
    body["cache_salt"] = cache_salt
    body["sampling_params"] = sampling_params
    body.pop("model", None)
    return body


class TeacherScorer:
    """Own each batch's immutable AuxOutput teacher hidden states until learner ranks finish."""

    def __init__(self, args):
        self.args = args
        self.config: DistillationConfig = args.distillation
        self.pending: dict[int, dict[str, Any]] = {}
        self.pipeline = None
        self.teacher_meta: dict[str, tuple[int, str]] = {}
        student_vocab = load_tokenizer(args.hf_checkpoint, trust_remote_code=True).get_vocab()
        force_fp16 = bool(getattr(args, "fp16", False))
        for name, path in self.config.checkpoints.items():
            teacher_vocab = load_tokenizer(path, trust_remote_code=True).get_vocab()
            if teacher_vocab != student_vocab:
                raise ValueError(f"Teacher {name}: token-to-ID mapping differs from student")
            self.teacher_meta[name] = _load_teacher_shape_and_dtype(path, force_fp16=force_fp16)

    def _url(self, name: str) -> str:
        spec = self.config.teachers[name]
        if "url" in spec:
            base = spec["url"].rstrip("/")
            return base if base.endswith(("/inference/v1/generate", "/generate")) else f"{base}/inference/v1/generate"
        host, port = self.args.vllm_model_routers[spec["model"]]
        return f"http://{host}:{port}/inference/v1/generate"

    def _key_prefix_for(self, name: str) -> str | None:
        spec = self.config.teachers[name]
        return (
            self.config.key_prefixes.get(spec["model"])
            if "model" in spec
            else self.config.key_prefixes.get(f"@ext:{name}")
        )

    def _init_rollout_state(self, rollout_id: int) -> dict[str, Any]:
        return {
            "prefixes": set(),
            "salts": set(),
            "started_at": time.perf_counter(),
            "samples": 0,
            "prompt_tokens": 0,
            "cached_tokens": 0,
        }

    def start_pipeline(self, rollout_id):
        from .teacher_pipeline import TeacherPipeline

        if self.pipeline is not None or rollout_id in self.pending:
            raise RuntimeError("Previous teacher pipeline is still active")
        self.pending[rollout_id] = self._init_rollout_state(rollout_id)
        self.pipeline = TeacherPipeline(
            lambda samples: self._score(rollout_id, samples),
            concurrency=self.config.concurrency,
            max_context=self.args.rollout_max_context_len,
            streaming=(self.config.parallelism == "auto"),
        )
        return self.pipeline.submit

    def finish_pipeline(self, rollout_id, samples):
        pipeline, self.pipeline = self.pipeline, None
        t0 = time.perf_counter()
        try:
            pipeline.finish(samples)
        except BaseException:
            self.release(rollout_id)
            raise
        exposed = time.perf_counter() - t0
        info = self.pending.get(rollout_id, {})
        logger.info(
            "TEACHER_PIPELINE_DONE rollout=%s samples=%s exposed_s=%.3f scopes=%s cached_tokens=%s/%s",
            rollout_id,
            info.get("samples", len(samples)),
            exposed,
            len(info.get("salts", ())),
            info.get("cached_tokens", 0),
            info.get("prompt_tokens", 0),
        )

    def abort_pipeline(self, rollout_id):
        if self.pipeline is not None:
            self.pipeline.abort()
            self.pipeline = None
        self.release(rollout_id)

    def score(self, rollout_id, samples):
        if rollout_id in self.pending:
            raise RuntimeError(f"Teacher output batch {rollout_id} is already active")
        t0 = time.perf_counter()
        self.pending[rollout_id] = self._init_rollout_state(rollout_id)
        try:
            asyncio.run(self._score(rollout_id, samples))
        except BaseException:
            self.release(rollout_id)
            raise
        elapsed = time.perf_counter() - t0
        info = self.pending[rollout_id]
        logger.info(
            "TEACHER_BATCH_DONE rollout=%s samples=%s elapsed_s=%.3f scopes=%s cached_tokens=%s/%s",
            rollout_id,
            len(samples),
            elapsed,
            len(info["salts"]),
            info["cached_tokens"],
            info["prompt_tokens"],
        )

    @staticmethod
    def _sample_cache_salt(rollout_id: int, sample: Any) -> str:
        if os.environ.get("AUX_MONOLITHIC_BASELINE") == "1":
            return f"r{rollout_id}-req-{uuid.uuid4().hex}"
        group_key = sample.group_index if getattr(sample, "group_index", None) is not None else sample.index
        return f"r{rollout_id}-g{group_key}"

    async def _score(self, rollout_id, samples):
        config = self.config
        limit = asyncio.Semaphore(config.concurrency)
        timeout_secs = getattr(self.args, "vllm_router_request_timeout_secs", 600)
        timeout = aiohttp.ClientTimeout(total=timeout_secs)
        store_extra = config.resolved_store_extra_config()
        rollout_state = self.pending[rollout_id]
        monolithic = os.environ.get("AUX_MONOLITHIC_BASELINE") == "1"
        mm_tensor_cache: dict[str, Any] = {}
        mm_concat_cache: dict[Any, Any] = {}

        async with aiohttp.ClientSession(timeout=timeout) as session:

            async def score_one(sample, url=None):
                name = select_teacher(sample, config)
                sample.teacher_name = name
                if sample.remove_sample:
                    if sample.loss_mask is None or any(sample.loss_mask):
                        raise ValueError("Excluded teacher sample must have an all-zero response mask")
                    sample.teacher_hidden_states = None
                    return
                prompt_len = len(sample.tokens) - sample.response_length
                if prompt_len < 1 or sample.response_length < 0:
                    raise ValueError("Teacher scoring requires a nonempty prompt")

                hidden_size, dtype_name = self.teacher_meta[name]
                target_url = url or self._url(name)
                if config.uses_aux_objects:
                    cache_salt = self._sample_cache_salt(rollout_id, sample)
                    if sample.response_length == 0:
                        sample.teacher_hidden_states = decode_aux_hidden_states(
                            [],
                            tokens=sample.tokens,
                            prompt_len=prompt_len,
                            response_length=0,
                            hidden_size=hidden_size,
                            dtype=dtype_name,
                            object_store=config.object_store,
                            object_store_extra_config=store_extra,
                            timeout_s=float(timeout_secs or 600.0),
                        )
                        rollout_state["samples"] += 1
                        return

                    input_tokens = list(sample.tokens) if monolithic else list(sample.tokens[:-1])
                    sampling_params = {
                        "temperature": 0.0,
                        "max_tokens": 1,
                        "ignore_eos": True,
                        "detokenize": False,
                        "routed_experts_prompt_start": prompt_len - 1,
                    }
                    payload = await _build_multimodal_teacher_body(
                        session,
                        target_url,
                        config.checkpoints[name],
                        sample,
                        input_tokens,
                        sampling_params,
                        cache_salt,
                    )
                    headers = {} if monolithic else {"x-session-id": cache_salt}
                    async with limit, session.post(target_url, json=payload, headers=headers) as response:
                        response.raise_for_status()
                        result = await response.json()
                    choice = result["choices"][0]
                    aux_objects = choice.get("aux_objects")
                    key_prefix = self._key_prefix_for(name)
                    if key_prefix is None and aux_objects:
                        key_prefix = str(aux_objects[0][0]).split("/", 1)[0]
                    if key_prefix is not None:
                        rollout_state["prefixes"].add(key_prefix)
                    rollout_state["salts"].add((key_prefix, cache_salt))
                    if monolithic and aux_objects:
                        rollout_state.setdefault("raw_keys", []).extend(str(entry[0]) for entry in aux_objects)
                    usage = result.get("usage") or {}
                    rollout_state["prompt_tokens"] += int(usage.get("prompt_tokens", 0))
                    rollout_state["cached_tokens"] += int(
                        (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                    )
                    rollout_state["samples"] += 1
                    sample.teacher_hidden_states = decode_aux_hidden_states(
                        aux_objects,
                        tokens=sample.tokens,
                        prompt_len=prompt_len,
                        response_length=sample.response_length,
                        hidden_size=hidden_size,
                        dtype=dtype_name,
                        object_store=config.object_store,
                        object_store_extra_config=store_extra,
                        timeout_s=float(timeout_secs or 600.0),
                    )
                    # If VLM teacher also published mm-* embeddings and the sample does not
                    # yet have precomputed mm_embeds attached from the student, share them.
                    if (
                        getattr(self.args, "use_aux_mm_embeds", False)
                        and getattr(sample, "multimodal_inputs", None)
                        and aux_objects
                    ):
                        train_inputs = getattr(sample, "multimodal_train_inputs", None)
                        if not (isinstance(train_inputs, dict) and "mm_embeds" in train_inputs):
                            from vime.utils.mm_embeds import attach_aux_mm_embeds

                            attach_aux_mm_embeds(
                                sample,
                                aux_objects,
                                object_store=config.object_store,
                                object_store_extra_config=store_extra,
                                timeout_s=float(timeout_secs or 600.0),
                                tensor_cache=mm_tensor_cache,
                                concat_cache=mm_concat_cache,
                            )
                    return

                payload = {
                    "input_ids": list(sample.tokens),
                    "sampling_params": {"temperature": 0, "max_new_tokens": 0},
                    "return_hidden_states": True,
                    "hidden_states_start_len": prompt_len - 1,
                    "hidden_states_format": "base64",
                }
                async with limit, session.post(target_url, json=payload) as response:
                    response.raise_for_status()
                    result = await response.json()
                rollout_state["samples"] += 1
                sample.teacher_hidden_states = decode_hidden_states(
                    result["meta_info"]["hidden_states"], sample.response_length
                )

            async def finish(group, url=None):
                by_salt: dict[str, list[Any]] = {}
                for sample in group:
                    salt = (
                        self._sample_cache_salt(rollout_id, sample)
                        if (config.uses_aux_objects and not monolithic)
                        else f"s-{id(sample)}"
                    )
                    by_salt.setdefault(salt, []).append(sample)

                ready_queue: asyncio.Queue[tuple[Any, list[Any]] | None] = asyncio.Queue()
                for siblings in by_salt.values():
                    ready_queue.put_nowait((siblings[0], siblings[1:]))

                num_workers = min(len(group), config.concurrency)
                remaining = len(group)
                failed = False

                async def worker():
                    nonlocal remaining, failed
                    while True:
                        item = await ready_queue.get()
                        if item is None:
                            return
                        sample, rest = item
                        if failed:
                            continue
                        try:
                            await score_one(sample, url)
                        except BaseException:
                            failed = True
                            for _ in range(num_workers):
                                ready_queue.put_nowait(None)
                            raise
                        for sibling in rest:
                            ready_queue.put_nowait((sibling, []))
                        remaining -= 1
                        if remaining == 0:
                            for _ in range(num_workers):
                                ready_queue.put_nowait(None)

                tasks = asyncio.gather(*(worker() for _ in range(num_workers)), return_exceptions=True)
                try:
                    results = await asyncio.shield(tasks)
                except BaseException:
                    failed = True
                    for _ in range(num_workers):
                        ready_queue.put_nowait(None)
                    await tasks
                    raise
                for result in results:
                    if isinstance(result, BaseException):
                        raise result

            groups: dict[Any, list[Any]] = {}
            for name, spec in config.teachers.items():
                selected = [sample for sample in samples if select_teacher(sample, config) == name]
                if selected:
                    key = spec.get("model", ("external", name))
                    groups.setdefault(key, []).extend(selected)

            if config.parallelism == "sequential" or len(groups) <= 1:
                for group in groups.values():
                    await finish(group)
                return

            tasks = asyncio.gather(*(finish(group) for group in groups.values()), return_exceptions=True)
            try:
                results = await asyncio.shield(tasks)
            except BaseException:
                await tasks
                raise
            for result in results:
                if isinstance(result, BaseException):
                    raise result

    def release(self, rollout_id):
        info = self.pending.get(rollout_id)
        if not info:
            self.pending.pop(rollout_id, None)
            return 0
        prefixes = set(info.get("prefixes", ()))
        scope_count = len(info.get("salts", ()))
        if prefixes and self.config.uses_aux_objects:
            store = get_process_aux_object_store(self.config.object_store, self.config.resolved_store_extra_config())
            if os.environ.get("AUX_MONOLITHIC_BASELINE") == "1" and info.get("raw_keys"):
                store.remove(list(dict.fromkeys(info["raw_keys"])))
            rollout_tag = quote(f"r{rollout_id}-", safe="")
            for key_prefix in sorted(prefixes):
                store.remove_prefix(f"{key_prefix}/{rollout_tag}")
        self.pending.pop(rollout_id, None)
        logger.info(
            "Released %s teacher AuxOutput scopes across %s prefixes for rollout %s",
            scope_count,
            len(prefixes),
            rollout_id,
        )
        return scope_count

    def release_all(self):
        return sum(self.release(rollout_id) for rollout_id in list(self.pending))
