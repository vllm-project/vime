import inspect
import re
from argparse import Namespace
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import torch
import torch.distributed as dist
from megatron.core import mpu
from megatron.core.transformer.transformer_layer import get_transformer_layer_offset

from vime.utils.types import ParamInfo


def _effective_partition_dim(name: str, partition_dim: int, partition_sections=None) -> int:
    """Partition dimension that the merge actually concatenates along.

    Megatron grouped MoE exposes its FC2 partition dimension as zero even
    though the shard is split along dim 1. Both the real all-gather and the
    metadata-only manifest must apply the same correction.
    """
    if partition_sections is not None:
        return partition_dim
    if "linear_fc2.weight" in name and partition_dim == 0:
        return 1
    return partition_dim


def _merge_param_partitions(name, partitions, partition_dim, partition_sections=None):
    if partition_sections is not None:
        tp_size = len(partitions)
        if any(size % tp_size for size in partition_sections):
            raise ValueError("Projection sections must be divisible by TP")
        local_sections = tuple(size // tp_size for size in partition_sections)
        split = [part.split(local_sections, dim=partition_dim) for part in partitions]
        result = torch.cat(
            [part for section in zip(*split, strict=True) for part in section],
            dim=partition_dim,
        )
        result.partition_sections = partition_sections
        return result
    if "linear_fc1.weight" in name or "linear_fc1.bias" in name:
        split = [part.chunk(2, dim=0) for part in partitions]
        partitions = [part[0] for part in split] + [part[1] for part in split]
    partition_dim = _effective_partition_dim(name, partition_dim)
    return torch.cat(partitions, dim=partition_dim)


def all_gather_param(name: str, param: torch.nn.Parameter) -> torch.Tensor:
    """
    All-gather TP-sharded param to full tensor. expert_bias→param,
    non-TP/duplicated/TP-size-1→param.data.
    Uses expert-TP for ".experts.", else regular-TP. linear_fc1 rechunked (GLU), linear_fc2 dim fix.
    """
    if "expert_bias" in name:
        return param

    assert hasattr(param, "tensor_model_parallel"), f"{name} does not have tensor_model_parallel attribute"
    data = param.data
    if (sections := getattr(param, "partition_sections", None)) is not None:
        data.partition_sections = sections
    if not param.tensor_model_parallel or getattr(param, "parallel_mode", None) == "duplicated":
        return data

    if ".experts." in name:
        tp_size = mpu.get_expert_tensor_parallel_world_size()
    else:
        tp_size = mpu.get_tensor_model_parallel_world_size()

    if tp_size == 1:
        return data

    if ".experts." in name:
        tp_group = mpu.get_expert_tensor_parallel_group()
    else:
        tp_group = mpu.get_tensor_model_parallel_group()

    param_partitions = [torch.empty_like(param.data) for _ in range(tp_size)]
    dist.all_gather(param_partitions, param.data, group=tp_group)
    partition_dim = param.partition_dim
    assert param.partition_stride == 1 or (
        param.partition_stride == 2 and "linear_fc1" in name
    ), "partition_stride != 1 is not supported"
    return _merge_param_partitions(
        name,
        param_partitions,
        partition_dim,
        getattr(param, "partition_sections", None),
    )


def all_gather_params_async(
    param_infos_and_params: list[tuple[ParamInfo, torch.Tensor]],
) -> list[torch.Tensor]:
    """
    Parallel TP all-gather for multiple params. Loop 1: for each TP param, allocate buffers +
    dist.all_gather(async_op=True) on expert-TP/regular-TP group
    (skip expert_bias/non-TP/duplicated/TP-size-1).
    Loop 2: wait all NCCL handles (enables overlap). Loop 3: concat partitions + apply GLU rechunk/MoE dim fix.
    """
    # Phase 1: Start all async all_gather operations
    gather_tasks = []
    handles = []

    for info, param in param_infos_and_params:
        # Prepare async all_gather
        if "expert_bias" in info.name:
            gather_tasks.append((info, param, None, None, None))
        elif not param.tensor_model_parallel or getattr(param, "parallel_mode", None) == "duplicated":
            gather_tasks.append((info, param.data, None, None, None))
        else:
            # Start async all_gather
            if ".experts." in info.name:
                tp_size = mpu.get_expert_tensor_parallel_world_size()
            else:
                tp_size = mpu.get_tensor_model_parallel_world_size()

            if tp_size == 1:
                gather_tasks.append((info, param.data, None, None, None))
                continue

            if ".experts." in info.name:
                tp_group = mpu.get_expert_tensor_parallel_group()
            else:
                tp_group = mpu.get_tensor_model_parallel_group()

            param_partitions = [torch.empty_like(param.data) for _ in range(tp_size)]
            handle = dist.all_gather(param_partitions, param.data, group=tp_group, async_op=True)
            gather_tasks.append((info, None, handle, param_partitions, param.partition_dim))
            handles.append(handle)

    # Phase 2: Wait for ALL async operations to complete at once
    # This ensures maximum parallelism by not blocking on individual operations
    for handle in handles:
        handle.wait()

    # Phase 3: Process all results after all communications are done
    gathered_params = []
    for info, direct_param, handle, param_partitions, partition_dim in gather_tasks:
        if handle is None:
            # No all_gather needed
            param = direct_param
        else:
            assert partition_dim is not None, "partition_stride != 1 is not supported"
            param = _merge_param_partitions(
                info.name,
                param_partitions,
                partition_dim,
                info.attrs.get("partition_sections"),
            )

        if (sections := info.attrs.get("partition_sections")) is not None:
            param.partition_sections = sections

        gathered_params.append(param)

    return gathered_params


def named_params_and_buffers(args: Namespace, model: Sequence[torch.nn.Module]) -> Iterator[tuple[str, torch.Tensor]]:
    """
    Yield (global_name, param/buffer) with consistent names across PP/EP. Adjusts indices for
    virtual PP + EP offsets. Handles decoder.layers, mtp.layers (Multi-Token Prediction), expert_bias.
    """
    ep_size = mpu.get_expert_model_parallel_world_size()
    ep_rank = mpu.get_expert_model_parallel_rank()
    if args.num_experts:
        expert_offset = ep_rank * args.num_experts // ep_size

    sig = inspect.signature(get_transformer_layer_offset)
    need_vp_stage = "vp_stage" in sig.parameters

    for vp_stage, model_module in enumerate(model):
        if need_vp_stage:
            layer_offset = get_transformer_layer_offset(model_module.config, vp_stage)
        else:
            layer_offset = get_transformer_layer_offset(model_module.config)
        for name, param in model_module.named_parameters():
            # for model without ddp wrap
            if not name.startswith("module.module."):
                name = "module." + name
            prefix = "module.module.language_model." if ".language_model." in name else "module.module."

            decoder_layers_pattern = r"module\.module\.(?:language_model\.)?decoder\.layers\.(\d+)\.(.+)"
            match = re.match(decoder_layers_pattern, name)
            if not match:
                # MTP (Multi-Token Prediction) layers for speculative decoding
                mtp_layers_pattern = r"module\.module\.(?:language_model\.)?mtp\.layers\.(\d+)\.(.+)"
                match = re.match(mtp_layers_pattern, name)
                if not match:
                    yield name, param
                    continue

                # MTP layer indices start from 0
                layer_idx, rest = match.groups()
                # GPT MTP: `transformer_layer.mlp.experts.*`. Hybrid (Nemotron-H) MTP nests a
                # HybridStack: `mtp_model_layer.layers.{k}.mlp.experts.*`. Both need the EP-local
                # expert index turned into the global one, or every EP rank publishes the same
                # names and the weight sync silently overwrites itself.
                expert_pattern = r"(.*?)mlp\.experts\.(.+)\.(weight|bias)(\d+)"
                match = re.fullmatch(expert_pattern, rest)
                if not match:
                    yield name, param
                    continue

                layer_path, rest, param_type, expert_idx = match.groups()
                expert_idx = int(expert_idx) + expert_offset
                yield f"{prefix}mtp.layers.{layer_idx}.{layer_path}mlp.experts.{rest}.{param_type}{expert_idx}", param
                continue

            layer_idx, rest = match.groups()
            layer_idx = int(layer_idx) + layer_offset

            # this is hardcoded for te grouped matmul
            expert_pattern = r"mlp\.experts\.(.+)\.(weight|bias)(\d+)"
            match = re.match(expert_pattern, rest)
            if match:
                rest, param_type, expert_idx = match.groups()
                expert_idx = int(expert_idx) + expert_offset
                yield f"{prefix}decoder.layers.{layer_idx}.mlp.experts.{rest}.{param_type}{expert_idx}", param
            else:
                yield f"{prefix}decoder.layers.{layer_idx}.{rest}", param

        # treat expert bias as normal parameters
        for name, buffer in model_module.named_buffers():
            # TODO shall we handle (almost) all buffers
            if "expert_bias" not in name:
                continue
            # for model without ddp wrap
            if not name.startswith("module.module."):
                name = "module." + name
            prefix = "module.module.language_model." if ".language_model." in name else "module.module."

            decoder_layers_pattern = r"module\.module\.(?:language_model\.)?decoder\.layers\.(\d+)\.(.+)"
            match = re.match(decoder_layers_pattern, name)
            if not match:
                yield name, buffer
            else:
                layer_idx, rest = match.groups()
                layer_idx = int(layer_idx) + layer_offset
                yield f"{prefix}decoder.layers.{layer_idx}.{rest}", buffer


class _CallableList(list):
    """A list that can also be called, returning itself.

    vLLM's weight-transfer engines read a weight source's metadata as an
    attribute; callers written against the older method interface call it.
    Iterating works either way.
    """

    def __call__(self):
        return self


class HfWeightSource:
    def __init__(
        self,
        iterator,
        weights_getter: Callable[[], Mapping[str, torch.Tensor]],
        draft_weights_getter: Callable[[], Sequence[tuple[str, torch.Tensor]]] | None = None,
        *,
        meta_manifest: bool = False,
    ) -> None:
        self.iterator = iterator
        self.weights_getter = weights_getter
        self.draft_weights_getter = draft_weights_getter
        self.meta_manifest = meta_manifest
        self.draft = False
        self._metadata = {}

    @property
    def metadata(self):
        # vLLM's weight-transfer engines read this as an attribute
        # (`meta = source.metadata`, e.g. nccl_engine.py). Older callers wrote
        # `source.metadata()`, and a plain @property breaks them with
        # "'list' object is not callable", while a plain method breaks the
        # attribute readers with "'method' object is not iterable". Returning a
        # list subclass that is also callable satisfies both.
        if self.draft not in self._metadata:
            from vllm.distributed.weight_transfer.base import ParamMeta

            if self._meta_manifest_available():
                # Describe the export stream without materialising it. The HF
                # name/shape mapping depends only on ParamInfo (name, shape,
                # dtype), so a meta tensor is enough; exporting real weights here
                # would allocate the whole model during IPC trainer_init.
                self._metadata[self.draft] = _CallableList(
                    ParamMeta(name, dtype, shape) for name, dtype, shape in self.iterator.iter_hf_manifest()
                )
            else:
                self._metadata[self.draft] = _CallableList(
                    ParamMeta(name, tensor.dtype, tuple(tensor.shape)) for name, tensor in self
                )
        return self._metadata[self.draft]

    def _meta_manifest_available(self) -> bool:
        """Whether the manifest can be described without exporting weights.

        The meta path is scoped to external Draft publication and only for
        weights that need no quantization: ``convert_to_hf`` may run real
        quantization kernels for block-FP8/compressed-tensors, and those cannot
        describe a meta tensor. Everything else keeps the materialising path.
        """

        return (
            not self.draft
            and self.meta_manifest
            and getattr(self.iterator, "quantization_config", None) is None
            and hasattr(self.iterator, "iter_hf_manifest")
        )

    def __iter__(self):
        if self.draft:
            if self.draft_weights_getter is None:
                raise RuntimeError("Draft weight update requested without a draft weight source")
            yield from self.draft_weights_getter()
            return
        for chunk in self.iterator.get_hf_weight_chunks(self.weights_getter()):
            yield from chunk

    def owned_names(self, rank: int) -> list[str]:
        # vLLM's transfer engines ask the source which names a rank owns.
        return [m.name for m in self.metadata if getattr(m, "owners", None) is None or rank in m.owners]

    def implements_iter_full(self) -> bool:
        # vLLM's weight-transfer engines probe this before driving the source
        # through iter_full(); this source does implement it.
        return True

    def iter_full(self):
        # Some transfer paths drive the source through `iter_full()` instead of
        # plain iteration; the full stream is what __iter__ already yields here.
        return iter(self)


class VimeRayWeightSyncClient:
    def __init__(
        self,
        engines: Sequence[Any],
        version_getter: Callable[[], int],
        engine_gpu_counts: Sequence[int] | None = None,
    ) -> None:
        self.engines = list(engines)
        self.version_getter = version_getter
        self.engine_gpu_counts = engine_gpu_counts
        self.draft = False

    def init_weight_transfer_engine(self, init_info: dict[str, Any]) -> None:
        import ray

        refs = []
        rank_offset = 1
        for index, engine in enumerate(self.engines):
            engine_info = dict(init_info)
            if self.engine_gpu_counts is not None:
                engine_info["rank_offset"] = rank_offset
                rank_offset += self.engine_gpu_counts[index]
            refs.append(engine.init_weight_transfer_engine.remote({"init_info": engine_info}))
        ray.get(refs)

    def start_weight_update(self) -> None:
        import ray

        method = "start_draft_weight_update" if self.draft else "start_weight_update"
        ray.get([getattr(engine, method).remote() for engine in self.engines])

    def update_weights(self, update_info: dict[str, Any] | list[dict[str, Any]]) -> None:
        import ray

        ray.get([engine.update_weights.remote(update_info) for engine in self.engines])

    def finish_weight_update(self, weight_version: str | None = None) -> None:
        import ray

        version = str(self.version_getter()) if weight_version is None else str(weight_version)
        ray.get([engine.finish_weight_update.remote(weight_version=version) for engine in self.engines])
