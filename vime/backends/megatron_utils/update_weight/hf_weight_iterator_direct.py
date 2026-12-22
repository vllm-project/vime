import dataclasses
from argparse import Namespace
from collections.abc import Callable, Sequence

import torch
import torch.distributed as dist
from megatron.core import mpu
from tqdm import tqdm

from vime.utils import accelerator
from vime.utils.distributed_utils import get_gloo_group
from vime.utils.types import ParamInfo

from ..megatron_to_hf import convert_to_hf
from .common import _effective_partition_dim, all_gather_params_async, named_params_and_buffers


def _full_param_shape(info: ParamInfo) -> list[int]:
    """Shape of the tensor the send path feeds to convert_to_hf().

    ``ParamInfo.shape`` is the Megatron-local shard; the published tensor is
    the TP all-gather of that shard.  Scale the partitioned dimension back up
    so the manifest describes the same tensor the real path emits.
    """
    shape = list(info.shape)
    attrs = info.attrs
    if not attrs.get("tensor_model_parallel") or attrs.get("parallel_mode") == "duplicated":
        return shape
    if ".experts." in info.name:
        tp_size = mpu.get_expert_tensor_parallel_world_size()
    else:
        tp_size = mpu.get_tensor_model_parallel_world_size()
    partition_dim = _effective_partition_dim(
        info.name,
        attrs.get("partition_dim", -1),
        attrs.get("partition_sections"),
    )
    if tp_size == 1 or partition_dim < 0:
        return shape
    shape[partition_dim] *= tp_size
    return shape


class HfWeightIteratorDirect:
    def __init__(self, args, model, model_name, quantization_config, transform_ue8m0=False):
        self.args = args
        self.model = model
        self.model_name = model_name
        self.quantization_config = quantization_config
        self.transform_ue8m0 = transform_ue8m0
        self.megatron_local_param_info_buckets = _get_megatron_local_param_info_buckets(self.args, self.model)
        self.ep_broadcast_src_rank_map = _get_ep_broadcast_src_rank_map()

    def get_hf_weight_chunks(
        self,
        megatron_local_weights,
        progress_desc: str = "Update weights",
        should_convert_chunk: Callable[[int], bool] | None = None,
        param_info_buckets: Sequence[Sequence[ParamInfo]] | None = None,
    ):
        rank = dist.get_rank()
        param_info_buckets = (
            self.megatron_local_param_info_buckets if param_info_buckets is None else param_info_buckets
        )

        for chunk_idx, megatron_local_param_infos in enumerate(
            tqdm(param_info_buckets, disable=rank != 0, desc=progress_desc)
        ):
            megatron_full_params = _get_megatron_full_params(
                megatron_local_param_infos,
                megatron_local_weights,
                self.args.update_weight_buffer_size,
                self.ep_broadcast_src_rank_map,
            )
            if should_convert_chunk is None or should_convert_chunk(chunk_idx):
                hf_named_tensors = self._convert_to_hf_named_tensors(
                    megatron_full_params,
                    megatron_local_param_infos,
                )
            else:
                hf_named_tensors = []
            try:
                yield hf_named_tensors
            finally:
                del hf_named_tensors, megatron_full_params

    def iter_hf_manifest(self):
        """Yield (name, dtype, shape) for the stream get_hf_weight_chunks() emits.

        Computed on the meta device: the HF name/shape mapping depends only on
        ParamInfo (name/shape/dtype), so no weight is materialised and no CUDA
        allocation happens.
        """
        for bucket in self.megatron_local_param_info_buckets:
            for info in bucket:
                fake = torch.empty(_full_param_shape(info), dtype=info.dtype, device="meta")
                # convert_to_hf() reads the Megatron parallel attributes off the
                # tensor (e.g. partition_sections for the QKV split), and the
                # send path sets them from the same ParamInfo.
                for key, value in info.attrs.items():
                    setattr(fake, key, value)
                converted = convert_to_hf(
                    self.args,
                    self.model_name,
                    info.name,
                    fake,
                    self.quantization_config,
                    transform_ue8m0=self.transform_ue8m0,
                )
                for name, tensor in converted:
                    yield name, tensor.dtype, tuple(tensor.shape)

    def _convert_to_hf_named_tensors(
        self,
        megatron_full_params: Sequence[torch.Tensor],
        param_infos: Sequence[ParamInfo],
    ):
        hf_named_tensors = []
        for info, param in zip(param_infos, megatron_full_params, strict=False):
            hf_named_tensors.extend(
                convert_to_hf(
                    self.args,
                    self.model_name,
                    info.name,
                    param,
                    self.quantization_config,
                    transform_ue8m0=self.transform_ue8m0,
                )
            )
        return hf_named_tensors


def _get_megatron_full_params(
    megatron_local_param_infos: Sequence[ParamInfo],
    megatron_local_weights,
    broadcast_buffer_size: int,
    ep_broadcast_src_rank_map: dict[int, int],
) -> Sequence[torch.Tensor]:
    pp_size = mpu.get_pipeline_model_parallel_world_size()
    ep_size = mpu.get_expert_model_parallel_world_size()
    # init params:
    params = []
    for info in megatron_local_param_infos:
        if dist.get_rank() == info.src_rank:
            params.append(
                torch.nn.Parameter(
                    megatron_local_weights[info.name].to(device=accelerator.current_device(), non_blocking=True),
                    requires_grad=False,
                )
            )
        else:
            params.append(torch.empty(info.shape, dtype=info.dtype, device=accelerator.current_device()))
    accelerator.synchronize()
    # broadcast params across pp ranks
    if pp_size > 1:
        handles = []
        for info, param in zip(megatron_local_param_infos, params, strict=False):
            if info.src_rank in dist.get_process_group_ranks(mpu.get_pipeline_model_parallel_group()):
                handles.append(
                    torch.distributed.broadcast(
                        param,
                        src=info.src_rank,
                        group=mpu.get_pipeline_model_parallel_group(),
                        async_op=True,
                    )
                )
        for handle in handles:
            handle.wait()

    # broadcast params across ep ranks
    if ep_size > 1:
        _broadcast_expert_params(
            megatron_local_param_infos,
            params,
            broadcast_buffer_size,
            ep_broadcast_src_rank_map,
        )

    # Set tp attrs for all params
    for info, param in zip(megatron_local_param_infos, params, strict=False):
        for key, value in info.attrs.items():
            setattr(param, key, value)

    # Batch async all_gather for all parameters
    gathered_params = all_gather_params_async(list(zip(megatron_local_param_infos, params, strict=False)))

    return gathered_params


def _broadcast_expert_params(
    param_infos: Sequence[ParamInfo],
    params: Sequence[torch.Tensor],
    buffer_size: int,
    src_rank_map: dict[int, int],
) -> None:
    ep_group = mpu.get_expert_model_parallel_group()
    params_by_src: dict[int, list[torch.Tensor]] = {}
    for info, param in zip(param_infos, params, strict=False):
        if ".experts." not in info.name:
            continue
        params_by_src.setdefault(src_rank_map[info.src_rank], []).append(param)

    for src_rank, expert_params in params_by_src.items():
        dist._broadcast_coalesced(ep_group, expert_params, buffer_size, src=src_rank)


def _get_ep_broadcast_src_rank_map() -> dict[int, int]:
    ep_group = mpu.get_expert_model_parallel_group()
    ep_size = mpu.get_expert_model_parallel_world_size()
    if ep_size == 1:
        return {dist.get_rank(): 0}

    pp_group_ranks = dist.get_process_group_ranks(mpu.get_pipeline_model_parallel_group())
    pp_groups: list[list[int] | None] = [None] * ep_size
    dist.all_gather_object(pp_groups, pp_group_ranks, group=ep_group)

    src_rank_map = {}
    for ep_rank, pp_group in enumerate(pp_groups):
        assert pp_group is not None
        for global_rank in pp_group:
            src_rank_map[global_rank] = ep_rank
    return src_rank_map


def _get_megatron_local_param_info_buckets(args: Namespace, model: Sequence[torch.nn.Module]) -> list[list[ParamInfo]]:
    """
    Partition params into buckets ≤ update_weight_buffer_size (with TP replication).
    """
    param_infos = _get_megatron_local_param_infos(args, model)
    return pack_param_info_buckets(param_infos, args.update_weight_buffer_size)


def pack_param_info_buckets(
    param_infos: Sequence[ParamInfo],
    update_weight_buffer_size: int,
) -> list[list[ParamInfo]]:
    param_info_buckets = [[]]  # Start with one empty bucket
    buffer_size = 0  # Track current bucket size in bytes

    for info in param_infos:
        # Expert params use expert-TP size, others use regular-TP size
        if ".experts." in info.name:
            tp_size = mpu.get_expert_tensor_parallel_world_size()
        else:
            tp_size = mpu.get_tensor_model_parallel_world_size()

        # Full param size = shard size × TP replicas (all-gather will reconstruct full param)
        param_size = info.size * tp_size

        # If adding this param exceeds limit AND current bucket has params: start new bucket
        if buffer_size + param_size > update_weight_buffer_size and len(param_info_buckets[-1]) > 0:
            param_info_buckets.append([])
            buffer_size = 0

        # Add param to current bucket and update size
        param_info_buckets[-1].append(info)
        buffer_size += param_size

    return param_info_buckets


def _get_megatron_local_param_infos(args: Namespace, model: Sequence[torch.nn.Module]) -> list[ParamInfo]:
    """
    Build global param metadata: collect → exchange PP/EP → resolve duplicates (MTP virtual PP)
    by min src_rank → validate. Returns sorted ParamInfo identical across all ranks.
    """
    pp_size = mpu.get_pipeline_model_parallel_world_size()
    ep_size = mpu.get_expert_model_parallel_world_size()

    param_infos = {}
    rank = dist.get_rank()
    for name, param in named_params_and_buffers(args, model):
        # DSpark draft params are sent through the draft weight source.
        if ".draft_model." in name:
            continue
        param_infos[name] = ParamInfo(
            name=name,
            dtype=param.dtype,
            shape=param.shape,
            attrs={
                "tensor_model_parallel": getattr(param, "tensor_model_parallel", False),
                "partition_dim": getattr(param, "partition_dim", -1),
                "partition_stride": getattr(param, "partition_stride", 1),
                "partition_sections": getattr(param, "partition_sections", None),
                "parallel_mode": getattr(param, "parallel_mode", None),
            },
            size=param.numel() * param.element_size(),
            src_rank=rank,
        )

    if pp_size > 1:
        param_infos_list = [None] * pp_size
        dist.all_gather_object(
            obj=(rank, param_infos),
            object_list=param_infos_list,
            group=mpu.get_pipeline_model_parallel_group(),
        )
        for src_rank, infos in param_infos_list:
            if src_rank == rank:
                continue
            for name, info in infos.items():
                if name in param_infos:
                    old_info = param_infos[name]
                    if old_info.src_rank > src_rank:
                        param_infos[name] = info
                else:
                    param_infos[name] = info

    if ep_size > 1:
        param_infos_list = [None] * ep_size
        dist.all_gather_object(
            obj=(rank, param_infos),
            object_list=param_infos_list,
            group=mpu.get_expert_model_parallel_group(),
        )
        for src_rank, infos in param_infos_list:
            for name, info in infos.items():
                if name not in param_infos:
                    # here we need to set the src_rank to the rank within the expert model parallel group
                    info = dataclasses.replace(info, src_rank=src_rank)
                    param_infos[name] = info

    param_infos = list(param_infos.values())
    param_infos = sorted(param_infos, key=lambda info: info.name)

    # Check all ranks has the same parameter info
    all_param_info_list = [None] * dist.get_world_size()
    dist.all_gather_object(
        obj=param_infos,
        object_list=all_param_info_list,
        group=get_gloo_group(),
    )
    for i, param_info in enumerate(param_infos):
        for infos in all_param_info_list:
            assert infos[i].name == param_info.name, f"Parameter name mismatch: {infos[i].name} != {param_info.name}"
            assert (
                infos[i].shape == param_info.shape
            ), f"Parameter shape mismatch: {infos[i].shape} != {param_info.shape}"
            assert (
                infos[i].dtype == param_info.dtype
            ), f"Parameter dtype mismatch: {infos[i].dtype} != {param_info.dtype}"

    return param_infos
