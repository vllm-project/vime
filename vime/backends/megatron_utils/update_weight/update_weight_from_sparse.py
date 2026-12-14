"""Megatron weight synchronization through accelerator-selected sparse patches."""

from __future__ import annotations

import logging
import socket
from argparse import Namespace
from collections.abc import Callable, Mapping, Sequence
from math import prod

import ray
import torch
import torch.distributed as dist
from ray.actor import ActorHandle
from vllm.distributed.weight_transfer.factory import WeightTransferTrainerFactory
from vllm.distributed.weight_transfer.sparse_nccl_engine import SparseWeightPatch

from vime.utils import accelerator
from vime.utils.distributed_utils import get_gloo_group

from ..delta_sync.megatron_delta_export import (
    build_export_index,
    iter_delta_entries,
    prime_delta_snapshots,
    validate_export_weights,
)
from ..delta_sync.sparse_gather import _GatherQueue
from ..delta_sync.sparse_hf_export import SparseHFExporter
from .common import VimeRayWeightSyncClient

logger = logging.getLogger(__name__)


def prepare_sparse_patches(patches: Sequence[SparseWeightPatch], device) -> list[SparseWeightPatch]:
    """Place payloads on the communication device and reject unsafe values.

    The sender checks patch structure. This adds numeric checks before its RPC.
    Ordered indices need only a linear scan; unordered indices retain a full
    duplicate check without changing the association between indices and values.
    """
    prepared = []
    checks = []
    order_checks = []
    unordered_candidates = []
    for patch in patches:
        if not isinstance(patch.name, str) or not patch.name:
            raise ValueError("Sparse checkpoint name must be non-empty")
        if patch.full_shape is None or any(type(dim) is not int or dim < 0 for dim in patch.full_shape):
            raise ValueError(f"Invalid sparse checkpoint shape: {patch.name}")
        numel = prod(patch.full_shape)
        if numel >= 2**31:
            raise ValueError(f"Sparse loader requires checkpoint tensors smaller than 2**31 elements: {patch.name}")
        if patch.values.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise ValueError(f"Sparse values must have floating dtype: {patch.name}")
        indices = patch.indices.to(device=device).contiguous()
        values = patch.values.to(device=device).contiguous()
        if indices.numel():
            flat = indices.view(-1)
            # The supported shape bound fits int32, so no int64 copy is needed.
            checks.extend([((flat < 0) | (flat >= numel)).any(), torch.isnan(values).any()])
            order_checks.append((flat[1:] <= flat[:-1]).any())
            unordered_candidates.append(flat)
        prepared.append(SparseWeightPatch(patch.name, indices, values, tuple(patch.full_shape)))
    if not checks:
        return prepared
    flags = torch.stack([torch.stack(checks).any(), *order_checks]).cpu().tolist()
    if flags[0]:
        raise ValueError("Sparse payload contains out-of-range or duplicate indices, or NaN values")
    duplicate_checks = []
    for indices, unordered in zip(unordered_candidates, flags[1:], strict=True):
        if unordered:
            ordered = torch.sort(indices).values
            duplicate_checks.append((ordered[1:] == ordered[:-1]).any())
    if duplicate_checks and torch.stack(duplicate_checks).any().item():
        raise ValueError("Sparse payload contains duplicate indices")
    return prepared


class _SparseFlushBucket:
    """Sparse patches, potentially of mixed dtype, with bounded wire size."""

    def __init__(self, capacity: int, publish):
        self.capacity = int(capacity)
        self.publish = publish
        self.patches: list[SparseWeightPatch] = []
        self.nbytes = 0

    def add(self, name, shape, indices, values) -> None:
        if not indices.numel():
            return
        max_elements = max(self.capacity // (4 + values.element_size()), 1)
        for start in range(0, indices.numel(), max_elements):
            end = min(start + max_elements, indices.numel())
            piece_bytes = (end - start) * (4 + values.element_size())
            if self.patches and self.nbytes + piece_bytes > self.capacity:
                self.flush()
            self.patches.append(
                SparseWeightPatch(
                    name=name,
                    indices=indices[start:end].contiguous(),
                    values=values[start:end].contiguous(),
                    full_shape=tuple(shape),
                )
            )
            self.nbytes += piece_bytes
            if self.nbytes >= self.capacity:
                self.flush()

    def flush(self) -> None:
        if not self.patches:
            return
        self.publish(self.patches)
        self.patches, self.nbytes = [], 0


class UpdateWeightFromSparse:
    """Full-coordinate seed and sparse deltas using the same public engine API."""

    requires_live_weights = True

    def __init__(
        self,
        args: Namespace,
        model: Sequence[torch.nn.Module],
        weights_getter: Callable[[], Mapping[str, torch.Tensor]],
        *,
        model_name: str,
        quantization_config: dict[str, int | str | list[str]] | None,
    ) -> None:
        self.args = args
        self.model = model
        self.weight_version = 0
        self._iterator = SparseHFExporter(
            args,
            model,
            model_name=model_name,
            quantization_config=quantization_config,
        )
        self._index = None
        self._snapshots: dict[str, torch.Tensor] = {}
        self._seeded = False
        self._payload_started = False
        self._failed = False
        # Receiver integrity outlives a transport session and reconnects.
        self._requires_full_seed = False
        self._trainer = None
        self._needs_reconnect = False
        self._engine_gpu_counts = None
        self._gather_workspaces = {}
        self._client = None
        self._suspended_baseline = None
        self.rollout_engines: list[ActorHandle] = []

    def connect_rollout_engines(
        self,
        rollout_engines: Sequence[ActorHandle],
        rollout_engine_lock: ActorHandle,
        engine_gpu_counts: Sequence[int] | None = None,
        engine_gpu_offsets: Sequence[int] | None = None,
        engine_parallel_configs: Sequence[Mapping[str, object]] | None = None,
    ) -> None:
        del rollout_engine_lock, engine_gpu_offsets
        for config in engine_parallel_configs or [
            {
                "pipeline_parallel_size": getattr(self.args, "vllm_pipeline_parallel_size", 1) or 1,
                "prefill_context_parallel_size": getattr(self.args, "vllm_prefill_context_parallel_size", 1) or 1,
            }
        ]:
            if int(config.get("pipeline_parallel_size", config.get("pp_size", 1)) or 1) != 1:
                raise ValueError("Sparse weight sync requires inference pipeline_parallel_size=1")
            if int(config.get("prefill_context_parallel_size", config.get("pcp_size", 1)) or 1) != 1:
                raise ValueError("Sparse weight sync requires inference prefill_context_parallel_size=1")
        resume = self._can_resume_baseline(rollout_engines)
        self.disconnect_rollout_engines()
        self._gather_workspaces.clear()
        self._seeded = resume
        # Reconnect resets session failure, not potentially partial receiver weights.
        self._failed = False
        if not resume:
            self._snapshots.clear()
            self._index = None
        self.rollout_engines = list(rollout_engines)
        gpu_counts = list(engine_gpu_counts or [self.args.rollout_num_gpus_per_engine] * len(self.rollout_engines))
        self._engine_gpu_counts = gpu_counts
        self._needs_reconnect = False
        self._client = VimeRayWeightSyncClient(
            self.rollout_engines,
            lambda: self.weight_version,
            gpu_counts,
        )
        rendezvous = [None]
        if dist.get_rank() == 0:
            with socket.socket() as sock:
                sock.bind(("", 0))
                rendezvous[0] = (
                    ray._private.services.get_node_ip_address(),
                    sock.getsockname()[1],
                )
        dist.broadcast_object_list(rendezvous, src=0, group=get_gloo_group())
        master_address, master_port = rendezvous[0]
        if dist.get_rank() == 0:
            init_info = accelerator.weight_transfer_init_info(
                "sparse",
                master_address=master_address,
                master_port=master_port,
                world_size=sum(gpu_counts) + 1,
                rank=0,
            )
            self._trainer = WeightTransferTrainerFactory.trainer_init(
                init_info,
                client=self._client,
            )
        dist.barrier(group=get_gloo_group())

    def disconnect_rollout_engines(self) -> None:
        self._suspended_baseline = None
        if self._trainer is not None:
            self._trainer.shutdown()
            self._trainer = None
        self._client = None

    def suspend_rollout_engines(self) -> None:
        """Release communication while retaining a verified baseline candidate."""
        baseline = None
        if self._seeded and not self._failed and not self._needs_reconnect and not self._requires_full_seed:
            baseline = (tuple(engine._actor_id for engine in self.rollout_engines), self.weight_version)
        self.disconnect_rollout_engines()
        self._suspended_baseline = baseline

    def _can_resume_baseline(self, engines) -> bool:
        decision = [False]
        baseline = getattr(self, "_suspended_baseline", None)
        if dist.get_rank() == 0 and baseline is not None and not self._failed and not self._requires_full_seed:
            try:
                identities, version = baseline
                if tuple(engine._actor_id for engine in engines) == identities and version == self.weight_version:
                    versions = ray.get([engine.get_weight_version.remote() for engine in engines])
                    decision[0] = bool(versions) and all(value == str(version) for value in versions)
            except Exception:
                logger.warning("Cannot verify suspended sparse baseline; sending a fresh seed", exc_info=True)
        dist.broadcast_object_list(decision, src=0, group=get_gloo_group())
        return decision[0]

    def pop_metrics(self) -> dict[str, float]:
        return {}

    def _ensure_export_index(self) -> None:
        if self._index is not None:
            if self.args.offload_train:
                # Layout is static across sleep; reacquire live parameter objects
                # without repeating conversion probes or the slot-table exchange.
                error = None
                try:
                    local_weights = self._iterator.local_weights()
                    for record in self._index:
                        param = local_weights.get(record.megatron_name)
                        if (param is None) != (record.param is None) or (
                            param is not None
                            and (param.shape != record.param.shape or param.dtype != record.param.dtype)
                        ):
                            raise ValueError(f"Sparse export layout changed after offload: {record.megatron_name}")
                except BaseException as exc:
                    error = exc
                failed, _ = self._sync_update_state(error)
                if failed:
                    self._raise_synchronized_error(error, "export-index refresh")
                if any(record.gather_group is not dist.group.WORLD for record in self._index):
                    self._gather_workspaces.clear()
                for record in self._index:
                    record.param = local_weights.get(record.megatron_name)
                    # None means local-only to _GatherQueue, so retain an
                    # explicit group and refresh it after wake_up recreates WORLD.
                    record.gather_group = dist.group.WORLD
            return
        self._index = build_export_index(self._iterator, self.model)

    def _begin_update(self) -> None:
        if dist.get_rank() != 0:
            return
        assert self._client is not None
        ray.get([engine.pause_generation.remote() for engine in self.rollout_engines])
        ray.get([engine.flush_cache.remote() for engine in self.rollout_engines])
        self._client.start_weight_update()

    def _finish_update(self) -> None:
        if dist.get_rank() != 0:
            return
        assert self._client is not None
        self._client.finish_weight_update(str(self.weight_version))
        if self._requires_full_seed or getattr(self.args, "ci_test", False):
            versions = ray.get([engine.get_weight_version.remote() for engine in self.rollout_engines])
            if not versions or any(version != str(self.weight_version) for version in versions):
                raise RuntimeError(
                    f"Sparse weight sync expected receiver version {self.weight_version}, got {versions}"
                )
        accelerator.synchronize()
        ray.get([engine.continue_generation.remote() for engine in self.rollout_engines])

    def _sync_update_state(self, error: BaseException | None) -> tuple[bool, bool]:
        """Replace the existing phase barrier with synchronized failure state."""
        state = torch.tensor(
            [int(error is not None), int(self._payload_started)],
            dtype=torch.int32,
        )
        dist.all_reduce(state, op=dist.ReduceOp.MAX, group=get_gloo_group())
        return bool(state[0].item()), bool(state[1].item())

    def _recover_before_payload(self) -> None:
        """Restore a no-payload session; reconnect before a new dense baseline."""
        cleanup_error = None
        if dist.get_rank() == 0:
            assert self._client is not None
            try:
                self._client.finish_weight_update(str(self.weight_version - 1))
            except Exception as error:
                cleanup_error = error
                logger.warning(
                    "Sparse weight sync failure cleanup could not finish the worker update session",
                    exc_info=True,
                )
            try:
                if cleanup_error is None and not self._requires_full_seed:
                    ray.get([engine.continue_generation.remote() for engine in self.rollout_engines])
            except Exception as error:
                cleanup_error = error
                logger.warning(
                    "Sparse weight sync failure cleanup could not resume every rollout engine",
                    exc_info=True,
                )
        cleanup_failed, _ = self._sync_update_state(cleanup_error)
        self._failed = cleanup_failed
        # A previous partial update stays paused even if this attempt sent nothing.
        self._needs_reconnect = not cleanup_failed
        # Diff preparation may already have advanced snapshots. Force the next
        # successful attempt through a dense seed instead of reusing them.
        self.weight_version -= 1
        self._seeded = False
        self._snapshots.clear()

    @staticmethod
    def _raise_synchronized_error(error: BaseException | None, stage: str) -> None:
        if error is not None:
            raise error
        raise RuntimeError(f"Sparse weight sync weight update failed on another trainer rank during {stage}")

    def _publish_flush(self, patches: list[SparseWeightPatch]) -> None:
        if dist.get_rank() != 0 or not patches:
            return
        assert self._trainer is not None
        patches = prepare_sparse_patches(patches, self._trainer.model_update_group.device)
        self._payload_started = True
        self._trainer.send_weight_chunk(patches)

    def _sync_publish_error(self, error: BaseException | None) -> None:
        failed, _ = self._sync_update_state(error)
        if failed:
            self._raise_synchronized_error(error, "gather/publish")

    def _send_seed(self) -> None:
        """Seed new or reconnected workers from the complete training weights."""
        bucket = _SparseFlushBucket(self.args.update_weight_buffer_size, self._publish_flush)
        for chunk in self._iterator.get_hf_weight_chunks():
            error = None
            try:
                if dist.get_rank() == 0 and chunk:
                    for name, tensor in chunk:
                        flat = tensor.reshape(-1)
                        if flat.numel() >= 2**31:
                            raise ValueError(
                                f"Sparse loader requires checkpoint tensors smaller than 2**31 elements: {name}"
                            )
                        max_elements = max(self.args.update_weight_buffer_size // (4 + flat.element_size()), 1)
                        for start in range(0, flat.numel(), max_elements):
                            end = min(start + max_elements, flat.numel())
                            indices = torch.arange(start, end, dtype=torch.int32, device=flat.device)
                            bucket.add(name, tensor.shape, indices, flat[start:end])
                    # The native converter may return views into temporary export buffers.
                    bucket.flush()
            except BaseException as exc:
                error = exc
            # Every rank must learn the publication result before the generator
            # enters the next HF export collective, including ranks with no output.
            self._sync_publish_error(error)

    def _send_sparse_delta(self) -> None:
        assert self._index is not None
        buckets: dict[str, _SparseFlushBucket] = {}

        def consume(name, dtype_name, shape, indices, values):
            if dtype_name not in buckets:
                buckets[dtype_name] = _SparseFlushBucket(self.args.update_weight_buffer_size, self._publish_flush)
            buckets[dtype_name].add(name, shape, indices, values)

        queue = _GatherQueue(
            self.args.update_weight_delta_batch_gather,
            self.args.update_weight_buffer_size,
            dist.get_rank() == 0,
            consume,
            workspaces=self._gather_workspaces,
            sync_error=self._sync_publish_error,
        )
        for slots, dtype_name, counts, indices, values, group in iter_delta_entries(
            self._index,
            self._snapshots,
            batch_size=self.args.update_weight_delta_batch_diff,
        ):
            queue.put(group, slots, dtype_name, counts, indices, values)
        queue.flush_all()
        if dist.get_rank() == 0:
            for bucket in buckets.values():
                bucket.flush()

    @torch.no_grad()
    def update_weights(self) -> None:
        if self._client is None:
            raise RuntimeError("Sparse weight sync updater is not connected")
        if self._failed:
            raise RuntimeError(
                "Sparse weight sync updater cannot be reused after a potentially partial update; reconnect it to force a full seed"
            )
        if self._needs_reconnect:
            self.connect_rollout_engines(self.rollout_engines, None, engine_gpu_counts=self._engine_gpu_counts)
        self.weight_version += 1
        self._payload_started = False
        begin_error: BaseException | None = None
        try:
            self._begin_update()
        except BaseException as error:
            begin_error = error
        failed, _ = self._sync_update_state(begin_error)
        if failed:
            self._recover_before_payload()
            dist.barrier(group=get_gloo_group())
            self._raise_synchronized_error(begin_error, "begin")

        phase_error: BaseException | None = None
        try:
            self._ensure_export_index()
            validate_export_weights(self._index)
            if self._requires_full_seed:
                self._seeded = False
            is_seed = not self._seeded
            if is_seed:
                self._send_seed()
                prime_delta_snapshots(self._index, self._snapshots, pin=True)
                accelerator.synchronize()
                self._seeded = True
            else:
                self._send_sparse_delta()
        except BaseException as error:
            phase_error = error
        failed, payload_started = self._sync_update_state(phase_error)
        if failed:
            if payload_started:
                self._failed = True
                self._requires_full_seed = True
                self._seeded = False
                if dist.get_rank() == 0:
                    logger.error(
                        "Sparse weight sync update failed after payload transmission began; generation remains paused"
                    )
            else:
                self._recover_before_payload()
            dist.barrier(group=get_gloo_group())
            self._raise_synchronized_error(phase_error, "prepare/publish")

        finish_error: BaseException | None = None
        try:
            self._finish_update()
        except BaseException as error:
            finish_error = error
        failed, _ = self._sync_update_state(finish_error)
        if failed:
            self._failed = True
            self._requires_full_seed = True
            self._seeded = False
            if dist.get_rank() == 0:
                logger.error("Sparse weight sync finish failed; reconnect the updater before reusing it")
            self._raise_synchronized_error(finish_error, "finish")
        if (
            getattr(self.args, "ci_test", False)
            and self.args.use_critic
            and self.args.num_critic_only_steps > 0
            and not self.args.start_rollout_id
            and not self.args.use_fault_tolerance
            and not self._requires_full_seed
        ):
            # train.py seeds once before rollout 0, then publishes after each rollout.
            step = self.weight_version - getattr(self.args, "update_weight_start_version", 0) - 1
            if is_seed != (step == 0):
                raise AssertionError(f"Sparse PPO step {step} unexpectedly used seed={is_seed}")
            # Only the seed and Critic-only steps have predictable traffic.
            # A joint step can leave every exported Actor value unchanged.
            if step <= self.args.num_critic_only_steps and payload_started != is_seed:
                raise AssertionError(f"Sparse PPO step {step} unexpectedly used payload={payload_started}")
        # Only a fully published and successfully finished update restores integrity.
        self._requires_full_seed = False
