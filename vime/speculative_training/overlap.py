"""One synchronous rollout, two independent lanes, one publication barrier."""

import time
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.distributed as dist

from vime.utils import accelerator


class DraftJob:
    def __init__(self, actor, rollout_id, inputs):
        self.actor = actor
        self.rollout_id = rollout_id
        self.inputs = inputs
        self.report = {"seconds": {}}

    def _measure(self, name, fn):
        start = time.perf_counter()
        value = fn()
        self.report["seconds"][name] = time.perf_counter() - start
        return value

    def _produce(self, current_version, device, ready):
        # All Ray dependencies are from completed Actor calls. Never wait for
        # another method on this same Actor, or issue TP collectives here.
        from .actor import LocalDraftBatch

        receipt = self.inputs[1]
        if not isinstance(receipt, LocalDraftBatch) or receipt.rollout_id != self.rollout_id:
            raise RuntimeError("Missing or stale rank-zero Draft batch")
        trainer = self.actor.external_draft_trainer
        if trainer.world_size != 1 or trainer.device != accelerator.device(device):
            raise RuntimeError("Draft overlap requires a single local trainer")
        if str(current_version) != self.inputs[2]:
            raise RuntimeError("Stale Draft features")
        accelerator.set_device(device)
        with torch.inference_mode(False), torch.enable_grad():
            stream = getattr(self.actor, "_draft_stream", None)
            if stream is None:
                stream = self.actor._draft_stream = accelerator.new_stream(device=device)
            with accelerator.stream(stream):
                stream.wait_event(ready)
                try:
                    return self._work(trainer)
                finally:
                    stream.synchronize()

    def _work(self, trainer):
        collected = self._measure("collect", lambda: self.actor.collect_external_draft_features(*self.inputs))
        self.report["collect"] = collected
        self.report["train"] = {}
        if collected["accepted"]:
            self.report["train"] = self._measure("train", lambda: trainer.train(self.rollout_id))
        if trainer.draft_version <= max(0, trainer.published_draft_version):
            return None
        snapshot = self._measure("prepare", lambda: trainer.prepare_publish_snapshot(device=trainer.device))
        if not snapshot or not snapshot["named_tensors"] or int(snapshot["draft_version"]) != trainer.draft_version:
            raise RuntimeError("Missing or mismatched Draft snapshot")
        if snapshot["trained_against_target_version"] != self.inputs[2]:
            raise RuntimeError("Draft snapshot does not match the Actor version")
        return snapshot

    def _start(self, pool, version):
        device = accelerator.current_device()
        ready = accelerator.current_stream().record_event()
        return pool.submit(self._produce, version, device, ready)

    def run(self, send_target, group, version):
        rank = dist.get_rank()
        packet = [None, None]
        snapshot = None
        # Even when local setup fails all ranks must finish Target collectives
        # before reporting failure. Never resume generation on a failed job.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="draft") as pool:
            if rank == 0:
                try:
                    future = self._start(pool, version)
                except Exception as exc:
                    packet[1] = repr(exc)
            send_target()
            if rank == 0 and packet[1] is None:
                try:
                    snapshot = self._measure("join_wait", future.result)
                    packet[0] = snapshot["draft_version"] if snapshot is not None else None
                except Exception as exc:
                    packet[1] = repr(exc)
        dist.broadcast_object_list(packet, src=0, group=group)
        if packet[1] is not None:
            raise RuntimeError(f"Draft overlap failed at rollout {self.rollout_id}: {packet[1]}")
        self.report["version"] = packet[0]
        return snapshot, packet[0]
