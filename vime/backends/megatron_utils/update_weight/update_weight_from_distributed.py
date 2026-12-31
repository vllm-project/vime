import socket
from argparse import Namespace
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any

import ray
import torch
import torch.distributed as dist
from ray.actor import ActorHandle

from vime.utils import accelerator
from vime.utils.distributed_utils import get_gloo_group
from vime.utils.weight_sync import should_flush_cache, weight_update_pause_mode

from ..dspark.export import export_dspark_model_weights
from .common import HfWeightSource, VimeRayWeightSyncClient
from .hf_weight_iterator_direct import HfWeightIteratorDirect


class UpdateWeightFromDistributed:
    """Update distributed vLLM engines through its stateful NCCL trainer API."""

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
        self.quantization_config = quantization_config
        self.weight_version = 0
        # Version stamped on a publication that is still in flight, so the
        # client's version getter sees the version being published rather than
        # the last committed one (see _update_weights_impl).
        self._publishing_version: int | None = None
        self.update_weight_metrics: dict[str, float] = {}
        self._external_draft_named_tensors = None
        self._external_draft_version = None
        iterator = HfWeightIteratorDirect(
            args=args,
            model=model,
            model_name=model_name,
            quantization_config=quantization_config,
        )
        if self.args.dspark_enabled:
            draft_weights_getter = partial(
                export_dspark_model_weights,
                model,
                use_policy_embedding=not self.args.dspark_pretrained_model,
            )
        elif bool(getattr(self.args, "enable_external_draft_training", False)):
            draft_weights_getter = self._get_external_draft_named_tensors
        else:
            draft_weights_getter = None
        self._source = HfWeightSource(
            iterator,
            weights_getter,
            draft_weights_getter,
            # Target metadata from meta tensors is only for the external Draft
            # publication path; regular training keeps the materialising path.
            meta_manifest=bool(getattr(self.args, "enable_external_draft_training", False)),
        )
        self._trainer = None

    def connect_rollout_engines(
        self,
        rollout_engines: Sequence[ActorHandle],
        rollout_engine_lock: ActorHandle,
        engine_gpu_counts: Sequence[int] | None = None,
        engine_gpu_offsets: Sequence[int] | None = None,
        engine_parallel_configs: Sequence[Mapping[str, object]] | None = None,
    ) -> None:
        del rollout_engine_lock, engine_gpu_offsets, engine_parallel_configs
        self.rollout_engines = list(rollout_engines)
        self.disconnect_rollout_engines()
        engine_gpu_counts = list(
            engine_gpu_counts or [self.args.rollout_num_gpus_per_engine] * len(self.rollout_engines)
        )
        client = VimeRayWeightSyncClient(
            self.rollout_engines,
            self._weight_version_for_client,
            engine_gpu_counts,
        )
        self._trainer = connect_rollout_engines_from_distributed(
            client,
            self._source,
            engine_gpu_counts,
        )

    def disconnect_rollout_engines(self) -> None:
        if self._trainer is not None:
            disconnect_rollout_engines_from_distributed(self._trainer, self.rollout_engines)
            self._trainer = None

    def pop_metrics(self) -> dict[str, float]:
        metrics, self.update_weight_metrics = self.update_weight_metrics, {}
        return metrics

    def _weight_version_for_client(self) -> int:
        """Version the engines record for the weights in flight.

        ``finish_weight_update`` is called from inside ``send_weights``, i.e.
        before ``weight_version`` is bumped at the end of the publication, so
        the getter must report the pending version while one is in flight.
        """
        pending = getattr(self, "_publishing_version", None)
        return self.weight_version if pending is None else pending

    def set_external_draft_weights(self, payload: dict[str, Any] | None, draft_version: str | None) -> None:
        """Stage a CPU or device-local Draft state for publication in the next Target update pause."""
        self._external_draft_named_tensors = payload
        self._external_draft_version = None if draft_version is None else str(draft_version)

    def _get_external_draft_named_tensors(self):
        """Yield the staged external Draft snapshot for the draft publication round.

        Only the sender rank carries a staged payload; other ranks replay an
        empty iteration (reading the staged snapshot involves no collectives).
        """
        payload = self._external_draft_named_tensors
        if not isinstance(payload, dict) or not payload.get("named_tensors"):
            return []
        device = accelerator.device(accelerator.current_device())
        tensors = []
        for name, value in payload["named_tensors"]:
            if value.device == device:
                # Allocated on the Draft stream, consumed on the sender stream.
                value.record_stream(accelerator.current_stream(value.device))
            tensors.append((str(name), value.detach().to(device=device, non_blocking=False).contiguous()))
        return tensors

    @torch.no_grad()
    def update_weights(self, *, resume_generation: bool = True, job=None) -> None:
        assert self._trainer is not None
        # Bump only once every engine has the new weights; a failure halfway
        # through must leave the version untouched so the next attempt publishes
        # the same version instead of skipping one.
        next_version = self.weight_version + 1
        flush_cache = should_flush_cache(
            self.args.flush_cache_interval, next_version, getattr(self.args, "update_weight_start_version", 0)
        )
        external_draft_pending = self._external_draft_version is not None

        if dist.get_rank() == 0:
            ray.get(
                [
                    engine.pause_generation.remote(
                        mode=weight_update_pause_mode(flush_cache=flush_cache, resume_generation=resume_generation)
                    )
                    for engine in self.rollout_engines
                ]
            )
            if flush_cache:
                ray.get([engine.flush_cache.remote() for engine in self.rollout_engines])
            if self.quantization_config and self.quantization_config["quant_method"] in ["compressed-tensors"]:
                post_process_weights(
                    restore_weights_before_load=True,
                    post_process_quantization=False,
                    rollout_engines=self.rollout_engines,
                )
        dist.barrier(group=get_gloo_group())

        # The engines are told the version while the weights are in flight, so
        # the client's version getter has to see the pending version.
        self._publishing_version = next_version
        try:
            client = self._trainer.client
            client.draft = False
            if job is None:
                self._trainer.send_weights()
            else:
                payload, version = job.run(self._trainer.send_weights, get_gloo_group(), self.weight_version)
                self.set_external_draft_weights(payload, version)
                del payload
                external_draft_pending = version is not None

            if external_draft_pending:
                # One full draft round through the trainer: client.draft routes
                # start_weight_update to the engine's start_draft_weight_update,
                # and source.draft yields the staged external snapshot.
                try:
                    self._source.draft = True
                    client.draft = True
                    self._trainer.send_weights()
                finally:
                    self._source.draft = False
                    client.draft = False
                    self._external_draft_named_tensors = None
                    self._external_draft_version = None
            else:
                update_draft = self.args.dspark_enabled or (
                    self.args.enable_mtp_training and (self.args.vllm_speculative_config or {}).get("method") == "mtp"
                )
                if update_draft:
                    self._source.draft = self.args.dspark_enabled
                    client.draft = True
                    self._trainer.send_weights()
                    self._source.draft = False
                    client.draft = False

            if dist.get_rank() == 0:
                if self.quantization_config and self.quantization_config["quant_method"] in ["compressed-tensors"]:
                    post_process_weights(
                        restore_weights_before_load=False,
                        post_process_quantization=True,
                        rollout_engines=self.rollout_engines,
                    )
                if resume_generation:
                    ray.get([engine.continue_generation.remote() for engine in self.rollout_engines])
            dist.barrier(group=get_gloo_group())
            # All engines accepted the weights: commit the version.
            self.weight_version = next_version
        finally:
            self._publishing_version = None


def connect_rollout_engines_from_distributed(
    client: VimeRayWeightSyncClient,
    source: HfWeightSource,
    engine_gpu_counts: Sequence[int],
):
    from vllm.distributed.weight_transfer.factory import WeightTransferTrainerFactory

    rendezvous = [None]
    if dist.get_rank() == 0:
        with socket.socket() as sock:
            sock.bind(("", 0))
            rendezvous[0] = (ray._private.services.get_node_ip_address(), sock.getsockname()[1])
    dist.broadcast_object_list(rendezvous, src=0, group=get_gloo_group())
    master_address, master_port = rendezvous[0]
    return WeightTransferTrainerFactory.trainer_init(
        accelerator.weight_transfer_init_info(
            # Logical transport name: the accelerator maps it to nccl on CUDA
            # and hccl on Ascend, so this call stays backend-neutral.
            "distributed",
            # The trainer/engine init-info classes take these kwargs directly;
            # there is no `colocate` flag (colocation is decided by the weight
            # sync client, not by the transport).
            master_address=master_address,
            master_port=master_port,
            world_size=sum(engine_gpu_counts) + 1,
            rank=dist.get_rank(),
            packed_num_buffers=1,
        ),
        client=client,
        source=source,
    )


def disconnect_rollout_engines_from_distributed(trainer, rollout_engines):
    refs = [engine.destroy_weights_update_group.remote(None) for engine in rollout_engines if trainer.is_sender]
    trainer.shutdown()
    ray.get(refs)


def post_process_weights(
    restore_weights_before_load: bool,
    post_process_quantization: bool,
    rollout_engines: Sequence[ActorHandle],
) -> None:
    ray.get(
        [
            engine.post_process_weights.remote(
                restore_weights_before_load=restore_weights_before_load,
                post_process_quantization=post_process_quantization,
            )
            for engine in rollout_engines
        ]
    )
