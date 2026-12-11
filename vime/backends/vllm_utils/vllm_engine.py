import argparse
import base64
import dataclasses
import json
import logging
import multiprocessing
import os
import sys
import time
from collections.abc import Sequence
from threading import Thread
from typing import Any, Literal

import cloudpickle
import requests
from urllib3.exceptions import NewConnectionError
from vllm.utils.system_utils import kill_process_tree

from vime.backends.vllm_utils.external import get_disaggregation_bootstrap_port, get_server_info
from vime.backends.vllm_utils.runtime import (
    launch_server_subprocess,
    prepare_server_environment,
    terminate_server_process,
)
from vime.backends.vllm_utils.server_control import register_worker, unregister_worker
from vime.backends.vllm_utils.weight_checker import (
    WeightCheckBaseline,
    expected_rank_prefixes,
    unpack_native_checksums,
    validate_checksums,
    validate_worker_ids,
)
from vime.ray.ray_actor import RayActor
from vime.utils import accelerator, device_env
from vime.utils.http_utils import _wrap_ipv6, get_host_info
from vime.utils.model_config import vllm_model_config_overrides
from vime.utils.weight_sync import normalize_weight_transport

logger = logging.getLogger(__name__)

_VLLM_WAKE_TAGS = frozenset({"weights", "kv_cache"})
_LEGACY_VLLM_PARALLEL_FIELDS = frozenset({"tp_size", "pp_size", "pcp_size", "dp_size"})
_INVALID_VLLM_PARALLEL_FIELDS = frozenset({"ep_size", "expert_parallel_size", "moe_dp_size", "moe_data_parallel_size"})


def get_base_gpu_id(args, rank):
    num_gpus = min(args.num_gpus_per_node, args.rollout_num_gpus_per_engine)
    if args.colocate:
        start_index = (rank * num_gpus) % args.num_gpus_per_node
    else:
        num_actor_gpus = 0 if args.debug_rollout_only else args.actor_num_gpus_per_node * args.actor_num_nodes
        start_index = (num_actor_gpus + rank * num_gpus) % args.num_gpus_per_node
        if args.use_critic:
            num_critic_gpus = args.critic_num_gpus_per_node * args.critic_num_nodes
            start_index = (num_actor_gpus + num_critic_gpus + rank * num_gpus) % args.num_gpus_per_node
    return start_index


def launch_server_process(server_args_dict: dict):
    prepare_server_environment(os.environ)
    env = _build_subprocess_env(server_args_dict)
    kwargs = {k: v for k, v in server_args_dict.items() if not k.startswith("_")}
    host = _wrap_ipv6(kwargs.get("host") or "127.0.0.1")
    kwargs["host"] = host.strip("[]")
    logger.info("Launching vLLM server: %s", kwargs)

    executable = getattr(server_args_dict["_args"], "vllm_python_executable", None)
    if executable:
        p = launch_server_subprocess(executable, kwargs, environ=env)
    else:
        multiprocessing.set_start_method("spawn", force=True)
        p = multiprocessing.Process(target=_run_vllm_server, args=(kwargs, env))
        p.start()

    if server_args_dict.get("node_rank", 0) != 0:
        return p

    _wait_server_healthy(
        base_url=f"http://{host}:{server_args_dict['port']}",
        is_process_alive=lambda: p.poll() is None if executable else p.is_alive(),
    )

    return p


def _build_subprocess_env(server_args_dict: dict[str, Any]) -> dict[str, str]:
    args = server_args_dict["_args"]
    env = os.environ.copy()
    env.setdefault("NCCL_CUMEM_ENABLE", "0")
    env["CUDA_VISIBLE_DEVICES"] = server_args_dict["_visible_devices"]
    # ROCm: keep HIP visibility in sync with CUDA (no-op on CUDA).
    env["HIP_VISIBLE_DEVICES"] = server_args_dict["_visible_devices"]
    env = device_env.current().serving_subprocess_env(
        env,
        visible_devices=server_args_dict["_visible_devices"],
        colocate=getattr(args, "colocate", False),
    )
    env.setdefault("VLLM_SERVER_DEV_MODE", "1")
    env["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    if getattr(args, "vllm_enable_deterministic_inference", False):
        env["VLLM_BATCH_INVARIANT"] = "1"
    if getattr(args, "colocate", False):
        import vime

        vime_root = os.path.dirname(os.path.dirname(os.path.abspath(vime.__file__)))
        existing_pp = env.get("PYTHONPATH", "")
        if vime_root not in {p for p in existing_pp.split(os.pathsep) if p}:
            env["PYTHONPATH"] = os.pathsep.join(filter(None, [vime_root, existing_pp]))
        env.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

    worker_type = server_args_dict.get("_worker_type", "regular")
    if worker_type in ("prefill", "decode"):
        env["VLLM_MOONCAKE_BOOTSTRAP_PORT"] = str(server_args_dict["_disaggregation_bootstrap_port"])
    if worker_type in ("prefill", "decode") and server_args_dict.get("node_rank", 0) == 0:
        host_for_subprocess = (server_args_dict.get("host") or "127.0.0.1").strip("[]")
        env["VLLM_NIXL_SIDE_CHANNEL_HOST"] = host_for_subprocess
        env["VLLM_NIXL_SIDE_CHANNEL_PORT"] = str(server_args_dict["_disaggregation_bootstrap_port"])

    if worker_type == "encoder" and server_args_dict.get("node_rank", 0) == 0:
        env["VLLM_EC_SIDE_CHANNEL_HOST"] = (server_args_dict.get("host") or "127.0.0.1").strip("[]")
        env["VLLM_EC_SIDE_CHANNEL_PORT"] = str(server_args_dict["_disaggregation_bootstrap_port"])

    return env


def _run_vllm_server(kwargs: dict, env: dict, *, config_keys=()) -> None:
    os.environ.update(env)
    _prepare_server_stdin()

    parent = multiprocessing.parent_process()
    if parent is not None:

        def stop_when_parent_exits():
            parent.join()
            kill_process_tree(os.getpid())

        Thread(target=stop_when_parent_exits, daemon=True).start()
        if not parent.is_alive():
            return

    from vllm.entrypoints.cli.serve import ServeSubcommand
    from vllm.entrypoints.common.cli_args import make_arg_parser, validate_parsed_serve_args
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    ns = argparse.Namespace(**kwargs)
    parser = make_arg_parser(FlexibleArgumentParser())
    config_args = [
        argument for key in config_keys for argument in (f"--{key.replace('_', '-')}", json.dumps(kwargs[key]))
    ]
    args = parser.parse_args(args=config_args, namespace=ns)
    validate_parsed_serve_args(args)
    ServeSubcommand.cmd(args)


def _prepare_server_stdin():
    # Uvicorn passes stdin's fd to spawn workers. Ray's nested spawn can leave
    # sys.stdin on a nonstandard fd that is absent in those workers.
    try:
        if sys.stdin.fileno() == 0:
            os.fstat(0)
            return
    except (AttributeError, OSError, ValueError):
        pass
    try:
        sys.stdin.close()
    except (AttributeError, OSError):
        pass
    descriptor = os.open(os.devnull, os.O_RDONLY)
    if descriptor != 0:
        os.dup2(descriptor, 0)
        os.close(descriptor)
    sys.stdin = os.fdopen(0, "r", closefd=False)


def _wait_server_healthy(base_url, is_process_alive):
    while True:
        try:
            # Recent vLLM serves /health and may no longer register
            # /health_generate; probing only the old path loops forever on 404.
            response = requests.get(f"{base_url}/health_generate", timeout=5)
            if response.status_code == 404:
                response = requests.get(f"{base_url}/health", timeout=5)
            if response.status_code == 200:
                break
        except requests.RequestException:
            pass

        if not is_process_alive():
            raise Exception("Server process terminated unexpectedly.")

        time.sleep(2)


class VLLMEngine(RayActor):
    def __init__(
        self,
        args,
        rank: int,
        worker_type: str = "regular",
        base_gpu_id: int | None = None,
        vllm_overrides: dict | None = None,
        num_gpus_per_engine: int | None = None,
    ):
        self.args = args
        self.rank = rank
        self.worker_type = worker_type
        self.base_gpu_id = base_gpu_id
        self.vllm_overrides = vllm_overrides or {}
        self.num_gpus_per_engine = num_gpus_per_engine
        self._server_generation = 0

    def init(
        self,
        dist_init_addr,
        port,
        nccl_port,
        host=None,
        disaggregation_bootstrap_port=None,
        router_ip=None,
        router_port=None,
    ):
        del nccl_port

        router_ip = router_ip if router_ip is not None else self.args.vllm_router_ip
        self.router_ip = _wrap_ipv6(router_ip) if router_ip is not None else None
        self.router_port = router_port if router_port is not None else self.args.vllm_router_port

        host = host or get_host_info()[1]

        host = _wrap_ipv6(host)
        ip_part, port_part = dist_init_addr.rsplit(":", 1)
        dist_init_addr = f"{_wrap_ipv6(ip_part)}:{port_part}"

        server_args_dict, external_engine_need_check_fields = _compute_server_args(
            self.args,
            self.rank,
            dist_init_addr,
            host,
            port,
            self.worker_type,
            disaggregation_bootstrap_port,
            base_gpu_id=self.base_gpu_id,
            vllm_overrides=self.vllm_overrides,
            num_gpus_per_engine=self.num_gpus_per_engine,
        )

        self.node_rank = server_args_dict["node_rank"]
        self.server_host = server_args_dict["host"]  # with [] if ipv6
        self.server_port = server_args_dict["port"]

        if self.args.rollout_external:
            self._init_external(server_args_dict, external_engine_need_check_fields=external_engine_need_check_fields)
        else:
            self._init_normal(server_args_dict)
        self._server_generation += 1

    def _init_external(self, expect_server_args, external_engine_need_check_fields):
        logger.info(f"Use external vLLM engine (rank={self.rank}, expect_server_args={expect_server_args})")

        def _matches_expected(actual, expected):
            if isinstance(actual, dict) and isinstance(expected, dict):
                return all(key in actual and _matches_expected(actual[key], value) for key, value in expected.items())
            return actual == expected

        def _sanity_check_server_args(actual_server_args, expect_server_args):
            for name in external_engine_need_check_fields:
                expect_value = expect_server_args.get(name)
                actual_value = actual_server_args.get(name)
                assert _matches_expected(
                    actual_value, expect_value
                ), f"{name=} {expect_value=} {actual_value=} {expect_server_args=} {actual_server_args=}"

        actual_server_args = get_server_info(f"http://{self.server_host}:{self.server_port}")
        _sanity_check_server_args(actual_server_args, expect_server_args)
        if (
            self.worker_type in ("prefill", "decode")
            and actual_server_args.get("disaggregation_mode") != self.worker_type
        ):
            raise ValueError(f"External {self.worker_type} worker requires a matching disaggregation_mode")
        self._register_to_router(actual_server_args)

    def _init_normal(self, server_args_dict):
        server_args_dict["hf_overrides"] = vllm_model_config_overrides(
            server_args_dict["model"], server_args_dict.get("hf_overrides", {})
        )
        logger.info(f"Launch vLLM api_server at: {self.server_host}:{self.server_port}")
        self.process = launch_server_process(server_args_dict)
        self._register_to_router(server_args_dict)

    def _register_to_router(self, server_args_dict):
        if self.worker_type == "encoder":
            return

        if self.node_rank == 0 and self.router_ip and self.router_port:
            worker_url = f"http://{self.server_host}:{self.server_port}"
            payload = {
                "url": worker_url,
                "worker_type": self.worker_type,
            }
            if self.worker_type == "prefill":
                bootstrap_port = server_args_dict.get("_disaggregation_bootstrap_port")
                if bootstrap_port is None:
                    bootstrap_port = server_args_dict.get("disaggregation_bootstrap_port")
                bootstrap_port = get_disaggregation_bootstrap_port(
                    server_args_dict.get("kv_transfer_config"),
                    nixl_port=bootstrap_port,
                    mooncake_port=bootstrap_port,
                )
                if bootstrap_port is None:
                    raise RuntimeError(
                        f"Prefill worker {worker_url} does not have disaggregation_bootstrap_port; cannot register it to the PD router."
                    )
                payload["bootstrap_port"] = bootstrap_port
            register_worker(f"http://{self.router_ip}:{self.router_port}", payload)

    def _make_request(self, endpoint: str, payload: dict | None = None, *, timeout=None):
        """Make a POST request to the specified endpoint with the given payload.

        Args:
            endpoint: The API endpoint to call
            payload: The JSON payload to send (default: empty dict)

        Returns:
            The JSON response from the server
        """
        if self.node_rank != 0:
            return

        url = f"http://{self.server_host}:{self.server_port}/{endpoint}"
        response = requests.post(url, json=payload or {}, timeout=timeout)
        try:
            response.raise_for_status()
        except requests.exceptions.HTTPError as e:
            e.add_note(f"{response.text=}")
            raise
        if not response.content or not response.content.strip():
            return {"ok": True}
        return response.json()

    def health_generate(self, timeout: float = 5.0) -> bool:
        """Run /health_generate on the underlying vLLM HTTP server.

        Args:
            timeout: Timeout for the health request in seconds.

        Returns:
            True if the server responds with HTTP 200.

        Raises:
            requests.RequestException: If the request fails for any reason, including timeout.
        """
        if self.node_rank != 0:
            return True

        # Recent vLLM serves /health; /health_generate may be absent.
        response = requests.get(
            f"http://{self.server_host}:{self.server_port}/health_generate",
            timeout=timeout,
        )
        if response.status_code == 404:
            response = requests.get(
                f"http://{self.server_host}:{self.server_port}/health",
                timeout=timeout,
            )
        response.raise_for_status()
        return True

    def update_weights(self, update_info: dict | list[dict | None]):
        infos = update_info if isinstance(update_info, list) else [update_info]
        payload = []
        for info in infos:
            if info is None:
                payload.append(None)
                continue
            worker_payload = dict(info)
            ipc_handles = worker_payload.pop("ipc_handles", None)
            if ipc_handles is not None:
                worker_payload["ipc_handles_pickled"] = base64.b64encode(cloudpickle.dumps(ipc_handles)).decode(
                    "utf-8"
                )
            payload.append(worker_payload)
        if not isinstance(update_info, list):
            payload = payload[0]
        return self._make_request("update_weights", {"update_info": payload})

    def flush_cache(self):
        """Flush the cache of the server."""
        if self.node_rank != 0:
            return
        params = {"reset_running_requests": "true", "reset_external": "true"}
        for _ in range(60):
            try:
                response = requests.post(
                    f"http://{self.server_host}:{self.server_port}/reset_prefix_cache", params=params
                )
                if response.status_code == 200 and response.json()["success"]:
                    break
                logger.info(f"Error flushing cache: HTTP {response.status_code} {response.text!r}")
                time.sleep(1)
            except NewConnectionError as e:
                raise e
            except Exception as e:
                logger.info(f"Error flushing cache: {e}")
                time.sleep(1)
                continue
        else:
            raise TimeoutError("Timeout while flushing cache.")

    def get_url(self):
        if self.node_rank != 0:
            return None
        return f"http://{self.server_host}:{self.server_port}"

    def shutdown(self):
        if self.args.rollout_external:
            # The external cluster owns its processes; vime must not kill them.
            return

        logger.info(f"Shutdown engine {self.server_host}:{self.server_port}...")
        if self.worker_type != "encoder" and self.node_rank == 0:
            worker_url = f"http://{self.server_host}:{self.server_port}"
            try:
                unregister_worker(
                    f"http://{self.router_ip}:{self.router_port}",
                    worker_url,
                    timeout=self.args.rollout_health_check_timeout,
                )
            except Exception as e:
                # Even if router cleanup fails, terminate the local process.
                # Owner-side cleanup keeps the URL outside this actor for retry.
                logger.warning(f"Failed to fetch workers list or remove worker: {e}")

        terminate_server_process(self.process)

    def get_weight_version(self):
        if self.node_rank != 0:
            return
        response = requests.get(
            f"http://{self.server_host}:{self.server_port}/weight_info", timeout=self.args.rollout_health_check_timeout
        )
        try:
            response.raise_for_status()
        except requests.exceptions.HTTPError as error:
            error.add_note(f"{response.text=}")
            raise
        weight_version = response.json()["weight_version"]
        return None if weight_version is None else str(weight_version)

    def set_weight_version(self, new_version: str):
        return self._make_request("update_weight_version", {"new_version": str(new_version)})

    def release_memory_occupation(self, level: int = 2):
        if self.node_rank != 0:
            return
        response = requests.post(
            f"http://{self.server_host}:{self.server_port}/sleep", params={"level": level, "mode": "keep"}
        )
        response.raise_for_status()
        if not response.content or not response.content.strip():
            return {"ok": True}
        return response.json()

    def resume_memory_occupation(self, tags: list[str] = None):
        if self.node_rank != 0:
            return
        tags = _normalize_vllm_wake_tags(tags)
        wake_params: list[tuple[str, str]] | None = [("tags", t) for t in tags] if tags else None
        response = requests.post(f"http://{self.server_host}:{self.server_port}/wake_up", params=wake_params)
        response.raise_for_status()
        if not response.content or not response.content.strip():
            return {"ok": True}
        return response.json()

    def check_weights(
        self,
        action: Literal["checksum", "reset", "compare"],
        *,
        expected_ranks: Sequence[str] | None = None,
        baseline: WeightCheckBaseline | None = None,
    ) -> WeightCheckBaseline | None:
        """Return a validated baseline, or raise if the requested check fails."""
        if self.node_rank != 0:
            return None
        if action not in ("checksum", "reset", "compare"):
            raise ValueError(f"Unsupported weight checker action {action!r}")
        timeout = getattr(self.args, "weight_checker_timeout", 300.0)
        if action == "reset":
            response = self._make_request("weight_checker", {"action": "reset"}, timeout=timeout)
            if not isinstance(response, dict) or response.get("status") != "reset":
                raise ValueError(f"invalid weight checker reset response {response!r}")
            return None
        if action == "checksum":
            if expected_ranks is None:
                raise ValueError("Weight checker checksum requires the expected ranks")
            return self._weight_check_snapshot(expected_ranks, timeout)

        if baseline is None:
            raise ValueError("Weight checker compare requires a baseline")
        current = self._weight_check_snapshot(baseline.rank_prefixes, timeout)
        if current.worker_ids != baseline.worker_ids:
            raise ValueError("weight checker worker instances changed after taking the baseline")
        mismatches = sorted(
            key
            for key in current.checksums.keys() | baseline.checksums.keys()
            if current.checksums.get(key) != baseline.checksums.get(key)
        )
        if mismatches:
            raise ValueError(f"mismatches={mismatches}")
        return None

    def _weight_check_snapshot(self, expected_ranks: Sequence[str], timeout: float) -> WeightCheckBaseline:
        response = self._make_request("weight_checker", {"action": "checksum"}, timeout=timeout)
        state = unpack_native_checksums(response)
        return WeightCheckBaseline(
            rank_prefixes=tuple(expected_ranks),
            checksums=validate_checksums(state, expected_ranks),
            worker_ids=validate_worker_ids(state, expected_ranks),
        )

    def get_weight_check_info(self) -> dict | None:
        if self.node_rank != 0:
            return None
        timeout = getattr(self.args, "weight_checker_timeout", 300.0)
        url = self.get_url()
        response = requests.get(f"{url}/is_paused", timeout=timeout)
        response.raise_for_status()
        try:
            status = response.json()
        except ValueError:
            status = None
        if not isinstance(status, dict) or status.get("is_paused") is not True:
            # Serving survives a failed attachment. Keep the endpoint paused for recovery.
            message = f'Weight checker requires paused generation at {url}: expected /is_paused to return {{"is_paused": true}}'
            try:
                self.pause_generation()
            except Exception as error:
                raise RuntimeError(f"{message}; re-pause request failed") from error
            raise RuntimeError(message)
        config = get_server_info(url, timeout=timeout)
        return {
            "url": url,
            "generation": self._server_generation,
            "rank_prefixes": sorted(expected_rank_prefixes(config)),
        }

    def init_weight_transfer_engine(self, payload: dict) -> dict:
        return self._make_request("init_weight_transfer_engine", payload)

    def start_weight_update(self) -> dict:
        return self._make_request("start_weight_update", {})

    def start_draft_weight_update(self) -> dict:
        return self._make_request("start_draft_weight_update", {})

    def finish_weight_update(self, weight_version: str | None = None) -> dict:
        payload = {} if weight_version is None else {"weight_version": str(weight_version)}
        return self._make_request("finish_weight_update", payload)

    def pull_weights(self, target_version: int):
        """Have the engine sync every host it spans to target_version: each host pulls the
        published weights (a full checkpoint copied as-is, or deltas verified per-tensor and
        applied onto the local checkpoint) into its local checkpoint dir. The engine reloads
        it afterwards via update_weights_from_disk."""
        return self._make_request(
            "collective_rpc",
            {
                "method": "pull_weights",
                "kwargs": {
                    "local_checkpoint_dir": self.args.update_weight_local_checkpoint_dir,
                    "source_dir": self.args.update_weight_disk_dir,
                    "target_version": target_version,
                },
            },
        )

    def update_weights_from_disk(
        self,
        model_path: str,
        load_format: str | None = None,
        weight_version: str | None = None,
        flush_cache: bool = True,
    ):
        """Reload weights from the checkpoint at *model_path* without restarting the engine."""
        del load_format, flush_cache
        if self.node_rank != 0:
            return
        result = self._make_request(
            "collective_rpc",
            {"method": "reload_weights", "kwargs": {"weights_path": model_path, "is_checkpoint_format": True}},
        )
        if weight_version is not None:
            self.set_weight_version(str(weight_version))
        return result

    def init_weights_update_group(self, master_address, master_port, rank_offset, world_size, group_name, backend):
        del group_name, backend
        return self._make_request(
            "init_weight_transfer_engine",
            {
                "init_info": {
                    "master_address": master_address,
                    "master_port": master_port,
                    "rank_offset": rank_offset,
                    "world_size": world_size,
                }
            },
        )

    def destroy_weights_update_group(self, group_name):
        del group_name
        return self._make_request(
            "shutdown_weight_transfer_engine",
            {},
            timeout=self.args.rollout_health_check_timeout,
        )

    def reset_weights_update_groups(self):
        """Remove dead trainer peers while retaining the serving process."""
        return self.destroy_weights_update_group(None)

    def update_weights_from_distributed(
        self,
        names,
        dtypes,
        shapes,
        *,
        flush_cache=False,
        weight_version: str,
    ):
        if flush_cache:
            self.flush_cache()
        dtype_names = [str(d).replace("torch.", "") for d in dtypes]
        update_info = {
            "names": names,
            "dtype_names": dtype_names,
            "shapes": [list(s) for s in shapes],
            "packed": True,
        }
        result = self._make_request("update_weights", {"update_info": update_info})
        del weight_version
        return result

    def pause_generation(self, mode: str = "abort"):
        if self.node_rank != 0:
            return
        response = requests.post(
            f"http://{self.server_host}:{self.server_port}/pause",
            params={"mode": "keep" if mode == "in_place" else mode, "clear_cache": "false"},
            json={},
        )
        response.raise_for_status()
        return response

    def continue_generation(self):
        if self.node_rank != 0:
            return
        response = requests.post(f"http://{self.server_host}:{self.server_port}/resume", json={})
        response.raise_for_status()
        return response

    def post_process_weights(
        self,
        restore_weights_before_load: bool = False,
        post_process_quantization: bool = False,
    ):
        del restore_weights_before_load, post_process_quantization
        return {"ok": True, "noop": True}

    def start_profile(
        self,
        output_dir: str | None = None,
        start_step: int | None = None,
        num_steps: int | None = None,
        activities: list[str] | None = None,
        profile_by_stage: bool = False,
        with_stack: bool | None = None,
        record_shapes: bool | None = None,
    ):
        if self.node_rank != 0:
            return
        response = requests.post(f"http://{self.server_host}:{self.server_port}/start_profile", json={})
        response.raise_for_status()
        return response

    def stop_profile(self):
        if self.node_rank != 0:
            return
        response = requests.post(f"http://{self.server_host}:{self.server_port}/stop_profile", json={})
        response.raise_for_status()
        return response

    def simulate_crash(self):
        if self.args.rollout_external or not getattr(self, "process", None):
            logger.info(
                "simulate_crash called but no local engine process exists (rollout_external=%s); skip kill",
                self.args.rollout_external,
            )
            return

        logger.info(f"Simulating crash on engine {self.server_host}:{self.server_port}...")
        self.shutdown()


def _normalize_vllm_wake_tags(tags: list[str] | None) -> list[str] | None:
    if not tags:
        return tags
    normalized = [t for t in tags if t in _VLLM_WAKE_TAGS]
    dropped = set(tags) - set(normalized)
    if dropped:
        logger.debug("vLLM wake_up: dropped tags not supported by vLLM: %s", sorted(dropped))
    return normalized or None


def _resolve_parallel_sizes(
    args, *, gpus_per_engine: int, overrides: dict[str, Any] | None = None
) -> tuple[int, int, int, int]:
    overrides = {key.replace("-", "_"): value for key, value in (overrides or {}).items()}
    legacy_fields = _LEGACY_VLLM_PARALLEL_FIELDS.intersection(overrides)
    if legacy_fields:
        raise ValueError(
            "vLLM overrides must use native field names: tensor_parallel_size, "
            "pipeline_parallel_size, prefill_context_parallel_size, and data_parallel_size; "
            f"got {sorted(legacy_fields)}"
        )
    invalid_fields = _INVALID_VLLM_PARALLEL_FIELDS.intersection(overrides)
    if invalid_fields:
        raise ValueError(
            "vLLM does not accept explicit EP/MoE-DP sizes; use "
            "enable_expert_parallel with TP/PCP/DP instead: "
            f"{sorted(invalid_fields)}"
        )
    pp = int(overrides.get("pipeline_parallel_size", getattr(args, "vllm_pipeline_parallel_size", 1)) or 1)
    pcp = int(
        overrides.get(
            "prefill_context_parallel_size",
            getattr(args, "vllm_prefill_context_parallel_size", 1),
        )
        or 1
    )
    dp = int(
        overrides.get(
            "data_parallel_size",
            getattr(args, "vllm_dp_size", None) or getattr(args, "vllm_data_parallel_size", 1),
        )
        or 1
    )
    tp_override = overrides.get("tensor_parallel_size")
    parallel_divisor = pp * pcp * dp
    if tp_override is None and gpus_per_engine % parallel_divisor != 0:
        raise ValueError(
            f"num_gpus_per_engine ({gpus_per_engine}) must be divisible by "
            "vllm_pipeline_parallel_size * vllm_prefill_context_parallel_size * "
            f"vllm_data_parallel_size ({pp} * {pcp} * {dp} = {parallel_divisor})"
        )
    tp = int(tp_override) if tp_override is not None else gpus_per_engine // parallel_divisor
    if tp * pp * pcp * dp != gpus_per_engine:
        raise ValueError(
            f"num_gpus_per_engine ({gpus_per_engine}) must equal tensor_parallel_size * "
            "pipeline_parallel_size * prefill_context_parallel_size * data_parallel_size "
            f"({tp} * {pp} * {pcp} * {dp} = {tp * pp * pcp * dp})"
        )
    return tp, pp, pcp, dp


def _engine_visible_devices(base: int, local_num_gpus: int, num_gpus_per_node: int) -> str:
    """Build the visibility mask for a rollout engine subprocess.

    On ROCm the engine's own GPUs must not be the ONLY ones it can see. A HIP IPC handle carries the
    EXPORTING process's device ordinal and ``hipIpcOpenMemHandle`` resolves that ordinal against the
    IMPORTING process's device list, whereas CUDA honours the importer's current device. A trainer
    rank N exporting weights to an engine that enumerates a single device therefore fails with
    ``hipErrorInvalidValue`` for every N > 0, which is why colocate weight sync appears to work on
    GPU 0 only. Listing the engine's own GPUs first and the rest of the node's afterwards keeps the
    engine on its intended devices while putting the trainer's ordinal back in range; only the mask's
    LENGTH matters, not any agreement between the two numberings.
    """
    own = [base + i for i in range(local_num_gpus)]
    try:
        import torch

        is_hip = torch.version.hip is not None
    except Exception:
        is_hip = False
    if not is_hip:
        return ",".join(str(g) for g in own)
    rest = [g for g in range(num_gpus_per_node) if g not in own]
    return ",".join(str(g) for g in own + rest)


def _compute_server_args(
    args,
    rank,
    dist_init_addr,
    host,
    port,
    worker_type: str = "regular",
    disaggregation_bootstrap_port: int | None = None,
    base_gpu_id: int | None = None,
    vllm_overrides: dict | None = None,
    num_gpus_per_engine: int | None = None,
):
    vllm_overrides = {key.replace("-", "_"): value for key, value in (vllm_overrides or {}).items()}
    ec_transfer_override = vllm_overrides.pop("ec_transfer_config", None)

    _gpus_per_engine = num_gpus_per_engine or args.rollout_num_gpus_per_engine
    nnodes = max(1, _gpus_per_engine // args.num_gpus_per_node)
    node_rank = rank % nnodes
    if nnodes == 1:
        local_num_gpus = min(args.num_gpus_per_node, _gpus_per_engine)
    else:
        if _gpus_per_engine % nnodes != 0:
            raise ValueError(
                f"rollout_num_gpus_per_engine ({_gpus_per_engine}) must be divisible by the number of nodes per engine ({nnodes})"
            )
        local_num_gpus = _gpus_per_engine // nnodes

    tp, pp, pcp, dp = _resolve_parallel_sizes(args, gpus_per_engine=_gpus_per_engine, overrides=vllm_overrides)
    base = base_gpu_id if base_gpu_id is not None else get_base_gpu_id(args, rank)

    master_addr: str | None = None
    master_port: int | None = None
    if nnodes > 1:
        if not dist_init_addr:
            raise ValueError("dist_init_addr is required when launching a multi-node vLLM engine")
        ip_part, port_part = dist_init_addr.rsplit(":", 1)
        master_addr = ip_part.strip("[]")
        master_port = int(port_part)

    kwargs: dict[str, Any] = {
        "model": str(args.hf_checkpoint),
        "trust_remote_code": True,
        "seed": args.seed + rank * args.num_gpus_per_node,
        "host": _wrap_ipv6(host or "127.0.0.1"),
        "port": port,
        "nnodes": nnodes,
        "node_rank": node_rank,
        "tensor_parallel_size": tp,
        "logprobs_mode": "processed_logprobs",
        "enable_prompt_tokens_details": True,
        "enable_scale_out": True,
        "sleep_preserve_parameter_names": [
            *(getattr(args, "vllm_sleep_preserve_parameter_names", None) or []),
            "draft.*",
        ],
        "enable_per_request_metrics": True,
        "enable_server_load_tracking": True,
    }

    if pp > 1:
        kwargs["pipeline_parallel_size"] = pp

    if nnodes > 1:
        kwargs["master_addr"] = master_addr
        kwargs["master_port"] = master_port
        kwargs["data_parallel_backend"] = "mp"
        kwargs["distributed_executor_backend"] = "mp"
        if node_rank != 0:
            kwargs["headless"] = True

    if worker_type == "prefill":
        assert (
            disaggregation_bootstrap_port is not None
        ), "disaggregation_bootstrap_port must be set for prefill worker"
        if not args.rollout_external:
            kwargs["kv_transfer_config"] = {
                "kv_connector": "MooncakeConnector",
                "kv_role": "kv_producer",
            }
    elif worker_type == "decode" and not args.rollout_external:
        kwargs["kv_transfer_config"] = {
            "kv_connector": "MooncakeConnector",
            "kv_role": "kv_consumer",
        }

    if ec_transfer_override is not None and worker_type in ("encoder", "regular", "prefill"):
        kwargs["ec_transfer_config"] = {
            "ec_connector": "ECExampleConnector",
            "ec_role": "ec_producer" if worker_type == "encoder" else "ec_consumer",
            **ec_transfer_override,
        }

    if args.use_rollout_routing_replay:
        kwargs["enable_return_routed_experts"] = True
    if getattr(args, "rollout_top_p", 1.0) != 1.0:
        kwargs["return_sampling_mask"] = True
        if getattr(args, "use_score_centering", False):
            kwargs["return_sampling_mask_logprobs"] = True
    if getattr(args, "use_score_centering", False) and getattr(args, "rollout_top_p", 1.0) == 1.0:
        kwargs["max_logprobs"] = args.score_centering_top_k + 1
    if args.fp16:
        kwargs["dtype"] = "float16"

    if args.offload_rollout and not getattr(args, "vllm_enable_sleep_mode", False):
        kwargs["enable_sleep_mode"] = True
        args.vllm_enable_sleep_mode = True

    if (
        getattr(args, "rollout_max_context_len", None) is not None
        and getattr(args, "vllm_max_model_len", None) is None
    ):
        kwargs["max_model_len"] = args.rollout_max_context_len

    transport = "ipc" if args.colocate else "distributed"
    if normalize_weight_transport(getattr(args, "update_weight_transport", "nccl")) == "sparse":
        transport = "sparse"
    weight_backend = accelerator.weight_transfer_backend(transport)
    kwargs["weight_transfer_config"] = {"backend": weight_backend}

    if worker_type == "encoder":
        # vLLM EPD producers have no language-model KV cache groups. Prefix
        # caching must therefore be disabled; vLLM's EPD reference launcher
        # uses the same setting.
        kwargs["enable_prefix_caching"] = False

    external_engine_need_check_fields = [k for k in kwargs.keys() if k not in _EXTERNAL_ENGINE_SKIP_CHECK_FIELDS]

    global _VLLM_SERVER_FIELDS  # noqa: PLW0603
    if _VLLM_SERVER_FIELDS is None:
        _VLLM_SERVER_FIELDS = _vllm_server_field_names()

    for key, value in vars(args).items():
        if not key.startswith("vllm_"):
            continue
        field_name = key[len("vllm_") :]
        if field_name not in _VLLM_SERVER_FIELDS:
            continue
        if field_name in kwargs and field_name != "kv_transfer_config":
            continue
        if value is None:
            continue
        kwargs[field_name] = value
        if args.rollout_external and field_name == "kv_transfer_config":
            external_engine_need_check_fields.append(field_name)

    # Per-server-group overrides from --vllm-config YAML.
    # Applied after base args so they take highest priority.
    if vllm_overrides:
        for key, value in vllm_overrides.items():
            if key in ("model_path",) or key.startswith("disaggregation"):
                continue
            if key not in _VLLM_SERVER_FIELDS:
                logger.warning("vllm_overrides: unsupported field %r dropped (rank=%s)", key, rank)
                continue
            if key in kwargs:
                logger.info(f"vllm_overrides: overriding {key}={kwargs[key]} -> {value} (rank={rank})")
            kwargs[key] = value
        if "model_path" in vllm_overrides:
            kwargs["model"] = str(vllm_overrides["model_path"])

    if transport == "sparse":
        config = kwargs["weight_transfer_config"]
        if not isinstance(config, dict) or config.get("backend") != weight_backend:
            raise ValueError(
                f"Sparse updates require weight_transfer_config.backend={weight_backend!r} on rollout rank {rank}. "
                "Remove the conflicting weight_transfer_config override from --vllm-config."
            )

    if (
        getattr(args, "check_weight_update_equal", False)
        and not args.rollout_external
        and worker_type != "encoder"
        and kwargs.get("worker_cls") in (None, "auto")
    ):
        checker_worker = accelerator.weight_checker_worker_qualname()
        if checker_worker is not None:
            kwargs["worker_cls"] = checker_worker

    speculative = kwargs.get("speculative_config")
    if (
        speculative is not None
        and "per_request_spec_decode_metrics" not in vllm_overrides
        and kwargs.get("per_request_spec_decode_metrics") in (None, "none")
    ):
        kwargs["per_request_spec_decode_metrics"] = "summary"
    if (
        "per_request_spec_decode_metrics" in kwargs
        and "per_request_spec_decode_metrics" not in external_engine_need_check_fields
    ):
        external_engine_need_check_fields.append("per_request_spec_decode_metrics")
    draft_tokens = speculative.get("num_speculative_tokens") if isinstance(speculative, dict) else None
    if (
        kwargs.get("max_num_seqs") is None
        and isinstance(speculative, dict)
        and speculative.get("method")
        in {"mtp", "eagle", "eagle3", "draft_model", "ngram", "ngram_gpu", "dflash", "dspark"}
        and type(draft_tokens) is int
        and draft_tokens > 0
    ):
        kwargs["max_num_seqs"] = 48 // dp if kwargs.get("enable_expert_parallel") else 48
        external_engine_need_check_fields.append("max_num_seqs")

    if getattr(args, "use_score_centering", False):
        if kwargs["logprobs_mode"] != "processed_logprobs":
            raise ValueError("Score centering requires vLLM logprobs_mode=processed_logprobs.")
        external_engine_need_check_fields.append("logprobs_mode")

    kwargs["host"] = _wrap_ipv6(kwargs.get("host") or "127.0.0.1")

    # vLLM-specific: topology metadata consumed by launch_server_process / _build_subprocess_env.
    # These keys are stripped before passing to vLLM's argparse.
    kwargs["_args"] = args
    kwargs["_worker_type"] = worker_type
    kwargs["_visible_devices"] = _engine_visible_devices(base, local_num_gpus, args.num_gpus_per_node)
    kwargs["_disaggregation_bootstrap_port"] = disaggregation_bootstrap_port

    return kwargs, external_engine_need_check_fields


def _vllm_server_field_names() -> frozenset[str]:
    """Return the vLLM fields accepted by CLI generation and config overrides."""
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.common.cli_args import FrontendArgs

    return frozenset(f.name for f in (*dataclasses.fields(AsyncEngineArgs), *dataclasses.fields(FrontendArgs)))


_VLLM_SERVER_FIELDS: frozenset[str] | None = None


_EXTERNAL_ENGINE_SKIP_CHECK_FIELDS = [
    "model",
    "trust_remote_code",
    "seed",
    "host",
    "port",
    "tensor_parallel_size",
    "logprobs_mode",
    "enable_prompt_tokens_details",
    "enable_per_request_metrics",
    "enable_server_load_tracking",
    "enable_scale_out",
    "sleep_preserve_parameter_names",
]
