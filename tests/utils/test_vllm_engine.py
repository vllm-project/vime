"""CPU unit tests for ``vime.backends.vllm_utils.vllm_engine``."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

_tests_root = Path(__file__).resolve().parents[1]
if str(_tests_root) not in sys.path:
    sys.path.insert(0, str(_tests_root))

import _unit_stubs
import pytest
import requests
import torch

_unit_stubs.install_vllm_cli_stubs()

from vime.backends.vllm_utils import vllm_engine as mod

NUM_GPUS = 0


@pytest.fixture(autouse=True)
def _patch_vllm_server_fields(monkeypatch):
    """Stub _VLLM_SERVER_FIELDS so tests don't need a real vllm install."""
    monkeypatch.setattr(
        mod,
        "_VLLM_SERVER_FIELDS",
        frozenset(
            {
                "tensor_parallel_size",
                "pipeline_parallel_size",
                "prefill_context_parallel_size",
                "data_parallel_size",
                "enable_expert_parallel",
                "enable_prefix_caching",
                "speculative_config",
                "per_request_spec_decode_metrics",
                "max_num_seqs",
                "kv_transfer_config",
                "weight_transfer_config",
                "logprobs_mode",
            }
        ),
    )


@pytest.fixture
def vllm_args() -> SimpleNamespace:
    return SimpleNamespace(
        rollout_external=True,
        hf_checkpoint="/tmp/model",
        vllm_router_ip=None,
        vllm_router_port=None,
        num_gpus_per_node=8,
        rollout_num_gpus_per_engine=4,
        colocate=False,
        debug_rollout_only=False,
        actor_num_gpus_per_node=4,
        actor_num_nodes=1,
        use_critic=False,
        critic_num_gpus_per_node=0,
        critic_num_nodes=0,
        seed=1234,
        fp16=False,
        offload_rollout=False,
        use_rollout_routing_replay=False,
        rollout_top_p=1.0,
        rollout_health_check_timeout=600.0,
        vllm_pipeline_parallel_size=1,
        vllm_prefill_context_parallel_size=1,
        vllm_data_parallel_size=1,
        vllm_dp_size=1,
        vllm_enable_expert_parallel=False,
    )


@pytest.fixture
def vllm_engine(vllm_args):
    from vime.backends.vllm_utils.vllm_engine import VLLMEngine

    engine = VLLMEngine(vllm_args, rank=0)
    engine.node_rank = 0
    engine.server_host = "127.0.0.1"
    engine.server_port = 8765
    return engine


class _MockResponse:
    def __init__(self, *, json_data: dict | None = None, text: str = "", status_code: int = 200):
        self._json_data = json_data
        self.text = text
        self.status_code = status_code
        # Model requests.Response.content (raw body bytes) so _response_json's empty-body
        # handling (empty 200 -> {"ok": True}) is actually exercised. A JSON body is non-empty;
        # text-only/empty bodies use the given text (b"" when empty).
        self.content = json.dumps(json_data).encode() if json_data is not None else text.encode()

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            error = requests.exceptions.HTTPError(f"HTTP {self.status_code}")
            error.response = self  # type: ignore[assignment]
            raise error

    def json(self) -> dict:
        if self._json_data is None:
            raise ValueError("no json")
        return self._json_data


@pytest.mark.unit
@pytest.mark.parametrize(
    "first_response, expected_log",
    [
        (_MockResponse(json_data={"success": False}, text='{"success": false}'), "HTTP 200"),
        (_MockResponse(status_code=503, text="busy"), "HTTP 503 'busy'"),
    ],
)
def test_flush_cache_retries(vllm_engine, monkeypatch, caplog, first_response, expected_log):
    responses = iter([first_response, _MockResponse(json_data={"success": True})])
    calls = []
    sleeps = []

    def fake_post(url, *, params):
        calls.append((url, params))
        return next(responses)

    monkeypatch.setattr(mod.requests, "post", fake_post)
    monkeypatch.setattr(mod.time, "sleep", sleeps.append)
    with caplog.at_level("INFO", logger=mod.__name__):
        vllm_engine.flush_cache()

    assert (
        calls
        == [("http://127.0.0.1:8765/reset_prefix_cache", {"reset_running_requests": "true", "reset_external": "true"})]
        * 2
    )
    assert sleeps == [1]
    assert expected_log in caplog.text


@pytest.mark.unit
def test_flush_cache_times_out_after_unsuccessful_resets(vllm_engine, monkeypatch):
    sleeps = []
    monkeypatch.setattr(mod.requests, "post", lambda *args, **kwargs: _MockResponse(json_data={"success": False}))
    monkeypatch.setattr(mod.time, "sleep", sleeps.append)

    with pytest.raises(TimeoutError, match="Timeout while flushing cache"):
        vllm_engine.flush_cache()

    assert sleeps == [1] * 60


@pytest.mark.unit
def test_normalize_vllm_wake_tags_drops_unsupported():
    assert mod._normalize_vllm_wake_tags(["weights", "cuda_graph", "kv_cache"]) == ["weights", "kv_cache"]


@pytest.mark.unit
def test_normalize_vllm_wake_tags_empty_becomes_none():
    assert mod._normalize_vllm_wake_tags(["cuda_graph"]) is None


@pytest.mark.unit
def test_launch_config_single_node(vllm_args):
    vllm_args.num_gpus_per_node = 8
    vllm_args.rollout_num_gpus_per_engine = 4
    vllm_args.vllm_pipeline_parallel_size = 1
    sa, external_check_fields = mod._compute_server_args(
        vllm_args, rank=0, dist_init_addr=None, host="127.0.0.1", port=8000
    )
    assert sa["nnodes"] == 1
    assert sa["node_rank"] == 0
    assert sa["tensor_parallel_size"] == 4
    assert sa["pipeline_parallel_size"] == 1
    assert sa["prefill_context_parallel_size"] == 1
    assert sa["data_parallel_size"] == 1
    assert {"_rank", "_tp_size", "_pp_size", "_pcp_size", "_dp_size"}.isdisjoint(sa)
    assert sa["enable_per_request_metrics"] is True
    assert sa["enable_scale_out"] is True
    assert "enable_scale_out" not in external_check_fields
    assert sa["sleep_preserve_parameter_names"] == ["draft.*"]
    assert "sleep_preserve_parameter_names" not in external_check_fields


@pytest.mark.unit
def test_compute_server_args_preserves_non_topology_vllm_flags(vllm_args, monkeypatch):
    monkeypatch.setattr(mod, "_VLLM_SERVER_FIELDS", frozenset({"server_concurrency", "tool_call_parser"}))
    vllm_args.vllm_server_concurrency = 256
    vllm_args.vllm_tool_call_parser = "qwen3_coder"
    vllm_args.vllm_sleep_preserve_parameter_names = ["frozen.weight"]
    sa, _ = mod._compute_server_args(vllm_args, rank=0, dist_init_addr=None, host="127.0.0.1", port=8000)
    assert sa["server_concurrency"] == 256
    assert sa["tool_call_parser"] == "qwen3_coder"
    assert sa["sleep_preserve_parameter_names"] == ["frozen.weight", "draft.*"]


@pytest.mark.unit
@pytest.mark.parametrize("method", ["mtp", "eagle", "eagle3", "draft_model", "ngram", "ngram_gpu", "dflash", "dspark"])
@pytest.mark.parametrize("dp", [1, 2])
@pytest.mark.parametrize("prefix_caching", [True, False])
def test_compute_server_args_spec_request_default_is_per_domain(vllm_args, method, dp, prefix_caching):
    server_args, checks = mod._compute_server_args(
        vllm_args,
        rank=0,
        dist_init_addr=None,
        host="127.0.0.1",
        port=8000,
        num_gpus_per_engine=dp,
        vllm_overrides={
            "data_parallel_size": dp,
            "enable_prefix_caching": prefix_caching,
            "speculative_config": {"method": method, "num_speculative_tokens": 3},
        },
    )
    assert server_args["max_num_seqs"] == 48
    assert "max_num_seqs" in checks
    assert "mamba_fixed_requests" not in server_args


@pytest.mark.unit
@pytest.mark.parametrize(
    "limit_override,expected_limit",
    [({}, 24), ({"max_num_seqs": None}, 24), ({"max_num_seqs": 12}, 12), ({"max_num_seqs": 48}, 48)],
)
def test_compute_server_args_spec_default_with_dp_ep(vllm_args, limit_override, expected_limit):
    overrides = {
        "data_parallel_size": 2,
        "enable_expert_parallel": True,
        "speculative_config": {"method": "eagle3", "num_speculative_tokens": 3},
    }
    overrides.update(limit_override)
    server_args, checks = mod._compute_server_args(
        vllm_args,
        rank=0,
        dist_init_addr=None,
        host="127.0.0.1",
        port=8000,
        num_gpus_per_engine=4,
        vllm_overrides=overrides,
    )
    assert server_args["max_num_seqs"] == expected_limit
    assert ("max_num_seqs" in checks) == (limit_override.get("max_num_seqs") is None)


@pytest.mark.unit
@pytest.mark.parametrize("limit", [None, 0, 12])
def test_compute_server_args_spec_request_null_uses_default(vllm_args, limit):
    server_args, checks = mod._compute_server_args(
        vllm_args,
        rank=0,
        dist_init_addr=None,
        host="127.0.0.1",
        port=8000,
        vllm_overrides={
            "max_num_seqs": limit,
            "speculative_config": {"method": "mtp", "num_speculative_tokens": 3},
        },
    )
    assert server_args["max_num_seqs"] == (48 if limit is None else limit)
    assert ("max_num_seqs" in checks) == (limit is None)


@pytest.mark.unit
@pytest.mark.parametrize(
    "speculative",
    [
        None,
        {},
        {"method": "extract_hidden_states", "num_speculative_tokens": 3},
        {"method": "mtp", "num_speculative_tokens": 0},
        {"method": "mtp", "num_speculative_tokens": True},
    ],
)
def test_compute_server_args_does_not_invent_a_speculative_request_limit(vllm_args, speculative):
    server_args, _ = mod._compute_server_args(
        vllm_args,
        rank=0,
        dist_init_addr=None,
        host="127.0.0.1",
        port=8000,
        vllm_overrides={"speculative_config": speculative},
    )
    assert "max_num_seqs" not in server_args


@pytest.mark.unit
def test_compute_server_args_ignores_unrecognized_vllm_attrs(vllm_args, monkeypatch):
    monkeypatch.setattr(mod, "_VLLM_SERVER_FIELDS", frozenset({"server_concurrency"}))
    vllm_args.vllm_nonexistent_flag = "keep-out"
    sa, _ = mod._compute_server_args(vllm_args, rank=0, dist_init_addr=None, host="127.0.0.1", port=8000)
    assert "nonexistent_flag" not in sa


@pytest.mark.unit
@pytest.mark.parametrize("global_spec,group_spec", [(None, True), (True, False), (True, None), (None, False)])
@pytest.mark.parametrize("metrics", [None, "none", "summary", "detailed"])
@pytest.mark.parametrize("metrics_source", ["cli", "yaml"])
def test_spec_metrics_use_effective_group_config(vllm_args, global_spec, group_spec, metrics, metrics_source):
    speculative = {"method": "mtp", "num_speculative_tokens": 3}
    vllm_args.vllm_speculative_config = speculative if global_spec else None
    overrides = {} if group_spec is None else {"speculative_config": speculative if group_spec else None}
    if metrics_source == "cli":
        vllm_args.vllm_per_request_spec_decode_metrics = metrics
    elif metrics is not None:
        overrides["per_request_spec_decode_metrics"] = metrics
    server_args, checks = mod._compute_server_args(
        vllm_args, rank=0, dist_init_addr=None, host="127.0.0.1", port=8000, vllm_overrides=overrides
    )
    effective_spec = global_spec if group_spec is None else group_spec
    expected = metrics
    if effective_spec and metrics in (None, "none") and "per_request_spec_decode_metrics" not in overrides:
        expected = "summary"
    assert server_args.get("per_request_spec_decode_metrics") == expected
    assert checks.count("per_request_spec_decode_metrics") == (expected is not None)


@pytest.mark.unit
def test_yaml_overrides_drop_unsupported_fields(vllm_args, monkeypatch, caplog):
    monkeypatch.setattr(mod, "_VLLM_SERVER_FIELDS", frozenset({"max_num_seqs"}))
    overrides = {"max-num-seqs": 12, "unknown-field": True, "model_path": "/group", "disaggregation_mode": "null"}
    server_args, _ = mod._compute_server_args(
        vllm_args, rank=0, dist_init_addr=None, host="127.0.0.1", port=8000, vllm_overrides=overrides
    )
    assert server_args["max_num_seqs"] == 12
    assert server_args["model"] == "/group"
    assert "unknown_field" not in server_args
    assert "disaggregation_mode" not in server_args
    assert "unsupported field 'unknown_field' dropped (rank=0)" in caplog.text
    assert "model_path" not in caplog.text
    assert "disaggregation_mode" not in caplog.text
    assert "unknown-field" in overrides


@pytest.mark.unit
def test_launch_config_multi_node_ranks(vllm_args):
    vllm_args.num_gpus_per_node = 8
    vllm_args.rollout_num_gpus_per_engine = 16
    vllm_args.vllm_pipeline_parallel_size = 2
    sa0, _ = mod._compute_server_args(vllm_args, rank=0, dist_init_addr="10.0.0.1:15000", host="10.0.0.1", port=8000)
    sa1, _ = mod._compute_server_args(vllm_args, rank=1, dist_init_addr="10.0.0.1:15000", host="10.0.0.2", port=8000)
    assert sa0["nnodes"] == 2
    assert sa0["node_rank"] == 0
    assert sa1["node_rank"] == 1


@pytest.mark.unit
def test_distributed_flags_only_when_multi_node(vllm_args):
    vllm_args.num_gpus_per_node = 8
    vllm_args.rollout_num_gpus_per_engine = 4
    vllm_args.vllm_pipeline_parallel_size = 1
    sa, _ = mod._compute_server_args(vllm_args, rank=0, dist_init_addr=None, host="127.0.0.1", port=8000)
    assert "master_addr" not in sa

    vllm_args.rollout_num_gpus_per_engine = 16
    vllm_args.vllm_pipeline_parallel_size = 2
    sa_multi, _ = mod._compute_server_args(
        vllm_args, rank=1, dist_init_addr="10.0.0.2:16000", host="10.0.0.2", port=8000
    )
    assert sa_multi["nnodes"] == 2
    assert sa_multi["node_rank"] == 1
    assert sa_multi["master_addr"] == "10.0.0.2"
    assert sa_multi.get("headless") is True
    assert sa_multi.get("data_parallel_backend") == "mp"
    assert sa_multi.get("distributed_executor_backend") == "mp"


@pytest.mark.unit
def test_compute_server_args_applies_worker_type_and_bootstrap_port(vllm_args):
    vllm_args.rollout_external = False
    sa_prefill, _ = mod._compute_server_args(
        vllm_args,
        rank=0,
        dist_init_addr=None,
        host="127.0.0.1",
        port=8000,
        worker_type="prefill",
        disaggregation_bootstrap_port=12345,
    )
    assert sa_prefill["kv_transfer_config"] == {
        "kv_connector": "MooncakeConnector",
        "kv_role": "kv_producer",
    }

    sa_decode, _ = mod._compute_server_args(
        vllm_args,
        rank=0,
        dist_init_addr=None,
        host="127.0.0.1",
        port=8000,
        worker_type="decode",
    )
    assert sa_decode["kv_transfer_config"] == {
        "kv_connector": "MooncakeConnector",
        "kv_role": "kv_consumer",
    }


@pytest.mark.unit
@pytest.mark.parametrize("worker_type, role", [("prefill", "kv_producer"), ("decode", "kv_consumer")])
def test_compute_server_args_selects_pd_connector_per_accelerator(vllm_args, monkeypatch, worker_type, role):
    vllm_args.rollout_external = False
    vllm_args.rollout_num_gpus_per_engine = 8
    overrides = {
        "pipeline_parallel_size": 2,
        "prefill_context_parallel_size": 2,
        "data_parallel_size": 2,
    }
    results = {}
    for device in ("cuda", "npu"):
        monkeypatch.setenv("VIME_ACCELERATOR", device)
        monkeypatch.setattr(mod.accelerator, "_ACCELERATOR", None)
        server_args, _ = mod._compute_server_args(
            vllm_args,
            rank=0,
            dist_init_addr=None,
            host="127.0.0.1",
            port=8000,
            worker_type=worker_type,
            disaggregation_bootstrap_port=12345,
            vllm_overrides=overrides,
        )
        results[device] = (
            server_args["kv_transfer_config"],
            server_args["_disaggregation_bootstrap_port"],
        )

    assert results["cuda"] == ({"kv_connector": "MooncakeConnector", "kv_role": role}, 12345)
    assert results["npu"] == (
        {"kv_connector": "MooncakePullConnector", "kv_role": role, "kv_port": 12345},
        12345 + 8,
    )


@pytest.mark.unit
def test_compute_server_args_allows_mooncake_group_override(vllm_args):
    config = {
        "kv_connector": "MooncakeConnector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {"device_name": "mlx5_0,mlx5_1"},
    }
    server_args, _ = mod._compute_server_args(
        vllm_args,
        rank=0,
        dist_init_addr=None,
        host="127.0.0.1",
        port=8000,
        worker_type="prefill",
        disaggregation_bootstrap_port=12345,
        vllm_overrides={"kv_transfer_config": config},
    )
    assert server_args["kv_transfer_config"] == config


@pytest.mark.unit
@pytest.mark.parametrize("worker_type", ["prefill", "decode"])
@pytest.mark.parametrize("yaml_override", [False, True])
def test_kv_transfer_cli_replaces_pd_default_but_yaml_wins(vllm_args, monkeypatch, worker_type, yaml_override):
    monkeypatch.setattr(mod, "_VLLM_SERVER_FIELDS", frozenset({"kv_transfer_config"}))
    cli_config = {"kv_connector": "MooncakeConnector", "kv_role": "kv_both"}
    yaml_config = {"kv_connector": "NixlConnector", "kv_role": "kv_both", "engine_id": "yaml-engine"}
    vllm_args.vllm_kv_transfer_config = cli_config
    server_args, checks = mod._compute_server_args(
        vllm_args,
        rank=0,
        dist_init_addr=None,
        host="127.0.0.1",
        port=8000,
        worker_type=worker_type,
        disaggregation_bootstrap_port=12345,
        vllm_overrides={"kv_transfer_config": yaml_config} if yaml_override else None,
    )
    assert server_args["kv_transfer_config"] == (yaml_config if yaml_override else cli_config)
    assert "kv_transfer_config" in checks
    assert vllm_args.vllm_kv_transfer_config == cli_config


@pytest.mark.unit
@pytest.mark.parametrize("worker_type", ["prefill", "decode"])
def test_external_attach_rejects_changed_declared_mode(vllm_engine, monkeypatch, worker_type):
    from vime.backends.vllm_utils.external import _normalize_server_info

    vllm_engine.worker_type = worker_type
    actual = _normalize_server_info(
        {
            "tensor_parallel_size": 1,
            "kv_transfer_config": {"kv_connector": "NixlConnector", "kv_role": "kv_both"},
            "disaggregation_mode": worker_type,
        }
    )
    monkeypatch.setattr(mod, "get_server_info", lambda url: actual)
    register = Mock()
    monkeypatch.setattr(vllm_engine, "_register_to_router", register)
    expected = {"tensor_parallel_size": 1}
    vllm_engine._init_external(expected, ["tensor_parallel_size"])
    register.assert_called_once_with(actual)
    register.reset_mock()
    actual["disaggregation_mode"] = "decode" if worker_type == "prefill" else "prefill"
    with pytest.raises(ValueError, match="disaggregation_mode"):
        vllm_engine._init_external(expected, ["tensor_parallel_size"])
    register.assert_not_called()


@pytest.mark.unit
@pytest.mark.parametrize("external", [False, True])
def test_compute_server_args_prefill_requires_bootstrap_port(vllm_args, external):
    vllm_args.rollout_external = external
    with pytest.raises(AssertionError, match="disaggregation_bootstrap_port"):
        mod._compute_server_args(
            vllm_args,
            rank=0,
            dist_init_addr=None,
            host="127.0.0.1",
            port=8000,
            worker_type="prefill",
        )


@pytest.mark.unit
@pytest.mark.parametrize("worker_type, role", [("prefill", "kv_producer"), ("decode", "kv_consumer")])
def test_external_attach_only_checks_explicit_kv_config(vllm_args, vllm_engine, monkeypatch, worker_type, role):
    from vime.backends.vllm_utils.external import _normalize_server_info

    monkeypatch.setattr(mod, "_VLLM_SERVER_FIELDS", frozenset({"kv_transfer_config"}))
    vllm_engine.worker_type = worker_type
    expected, checks = mod._compute_server_args(
        vllm_args,
        rank=0,
        dist_init_addr=None,
        host="127.0.0.1",
        port=8000,
        worker_type=worker_type,
        disaggregation_bootstrap_port=12345,
    )
    assert "kv_transfer_config" not in expected
    assert "kv_transfer_config" not in checks
    config = {"kv_connector": "MooncakeConnector", "kv_role": role, "engine_id": "external-id"}
    actual = _normalize_server_info({**expected, "kv_transfer_config": config})
    monkeypatch.setattr(mod, "get_server_info", lambda url: actual)
    register = Mock()
    monkeypatch.setattr(vllm_engine, "_register_to_router", register)
    vllm_engine._init_external(expected, checks)
    register.assert_called_once_with(actual)
    register.reset_mock()
    vllm_args.vllm_kv_transfer_config = {**config, "engine_id": "requested-id"}
    expected, checks = mod._compute_server_args(
        vllm_args,
        rank=0,
        dist_init_addr=None,
        host="127.0.0.1",
        port=8000,
        worker_type=worker_type,
        disaggregation_bootstrap_port=12345,
    )
    assert "kv_transfer_config" in checks
    with pytest.raises(AssertionError, match="kv_transfer_config"):
        vllm_engine._init_external(expected, checks)
    register.assert_not_called()


@pytest.mark.unit
def test_compute_server_args_applies_rollout_and_dtype_flags(vllm_args):
    vllm_args.use_rollout_routing_replay = True
    vllm_args.vllm_speculative_config = {"method": "mtp"}
    vllm_args.rollout_top_p = 0.9
    vllm_args.fp16 = True
    sa, _ = mod._compute_server_args(vllm_args, rank=0, dist_init_addr=None, host="127.0.0.1", port=8000)
    assert sa["enable_return_routed_experts"] is True
    assert sa["per_request_spec_decode_metrics"] == "summary"
    assert sa["return_sampling_mask"] is True
    assert sa["dtype"] == "float16"


@pytest.mark.unit
def test_compute_server_args_enables_sampling_mask_logprobs_for_score_centering(vllm_args):
    vllm_args.rollout_top_p = 0.9
    vllm_args.use_score_centering = True
    sa, _ = mod._compute_server_args(vllm_args, rank=0, dist_init_addr=None, host="127.0.0.1", port=8000)
    assert sa["return_sampling_mask"] is True
    assert sa["return_sampling_mask_logprobs"] is True


@pytest.mark.unit
def test_score_centering_requires_processed_server_logprobs(vllm_args):
    vllm_args.use_score_centering = True
    vllm_args.score_centering_top_k = 3
    server_args, check_fields = mod._compute_server_args(
        vllm_args, rank=0, dist_init_addr=None, host="127.0.0.1", port=8000
    )
    assert server_args["logprobs_mode"] == "processed_logprobs"
    assert "logprobs_mode" in check_fields
    with pytest.raises(ValueError, match="processed_logprobs"):
        mod._compute_server_args(
            vllm_args,
            rank=0,
            dist_init_addr=None,
            host="127.0.0.1",
            port=8000,
            vllm_overrides={"logprobs_mode": "raw_logprobs"},
        )


@pytest.mark.unit
def test_compute_server_args_applies_max_model_len_from_rollout_context(vllm_args):
    vllm_args.rollout_max_context_len = 8192
    vllm_args.vllm_max_model_len = None
    sa, _ = mod._compute_server_args(vllm_args, rank=0, dist_init_addr=None, host="127.0.0.1", port=8000)
    assert sa["max_model_len"] == 8192


@pytest.mark.unit
def test_compute_server_args_model_path_override_wins(vllm_args, monkeypatch):
    monkeypatch.setattr(mod, "_VLLM_SERVER_FIELDS", frozenset({"model", "server_concurrency"}))
    sa, _ = mod._compute_server_args(
        vllm_args,
        rank=0,
        dist_init_addr=None,
        host="127.0.0.1",
        port=8000,
        vllm_overrides={"model_path": "/tmp/override", "server-concurrency": 123},
    )
    assert sa["model"] == "/tmp/override"
    assert sa["server_concurrency"] == 123


@pytest.mark.unit
@pytest.mark.parametrize("platform,backend", [("cuda", "nccl"), ("npu", "hccl")])
def test_compute_server_args_external_check_fields_skip_orchestration_fields(
    vllm_args, monkeypatch, platform, backend
):
    monkeypatch.setattr(mod.accelerator, "_ACCELERATOR", None)
    monkeypatch.setenv("VIME_ACCELERATOR", platform)
    sa, check_fields = mod._compute_server_args(vllm_args, rank=0, dist_init_addr=None, host="127.0.0.1", port=8000)
    assert "model" not in check_fields
    assert "host" not in check_fields
    assert "port" not in check_fields
    assert "nnodes" in check_fields
    assert "node_rank" in check_fields
    assert "weight_transfer_config" in check_fields
    assert sa["weight_transfer_config"] == {"backend": backend}


@pytest.mark.unit
@pytest.mark.parametrize("platform,backend", [("cuda", "sparse_nccl"), ("npu", "sparse_hccl")])
@pytest.mark.parametrize("explicit", [False, True])
def test_compute_server_args_selects_sparse_receiver(vllm_args, monkeypatch, platform, backend, explicit):
    monkeypatch.setattr(mod.accelerator, "_ACCELERATOR", None)
    monkeypatch.setenv("VIME_ACCELERATOR", platform)
    vllm_args.update_weight_mode = "delta"
    vllm_args.update_weight_transport = "sparse"
    server_args, check_fields = mod._compute_server_args(
        vllm_args,
        rank=0,
        dist_init_addr=None,
        host="127.0.0.1",
        port=8000,
        vllm_overrides={"weight_transfer_config": {"backend": backend}} if explicit else None,
    )
    assert "weight_transfer_config" in check_fields
    assert server_args["weight_transfer_config"] == {"backend": backend}


@pytest.mark.unit
@pytest.mark.parametrize(
    "platform,override", [("cuda", {"backend": "nccl"}), ("npu", {"backend": "sparse_nccl"}), ("cuda", None)]
)
def test_sparse_receiver_rejects_conflicting_group_config(vllm_args, monkeypatch, platform, override):
    monkeypatch.setattr(mod.accelerator, "_ACCELERATOR", None)
    monkeypatch.setenv("VIME_ACCELERATOR", platform)
    vllm_args.update_weight_mode = "delta"
    vllm_args.update_weight_transport = "sparse"
    with pytest.raises(ValueError, match=r"weight_transfer_config\.backend"):
        mod._compute_server_args(
            vllm_args,
            rank=0,
            dist_init_addr=None,
            host="127.0.0.1",
            port=8000,
            vllm_overrides={"weight-transfer-config": override},
        )


@pytest.mark.unit
def test_build_vllm_subprocess_env_colocate(vllm_args, monkeypatch):
    vllm_args.colocate = True
    monkeypatch.delenv("PYTHONPATH", raising=False)
    env = mod._build_subprocess_env(
        {
            "_args": vllm_args,
            "_visible_devices": "0,1",
        }
    )
    assert "VLLM_ALLOW_INSECURE_SERIALIZATION" in env
    assert env["VLLM_ALLOW_INSECURE_SERIALIZATION"] == "1"
    assert "PYTHONPATH" in env


@pytest.mark.unit
@pytest.mark.parametrize(
    "rpc_range",
    [
        {},
        {"MC_MIN_RPC_PORT": "31000", "MC_MAX_RPC_PORT": "32000"},
        {"MC_MIN_PRC_PORT": "31000", "MC_MAX_PRC_PORT": "32000"},
        {"MC_MIN_RPC_PORT": "16000"},
        {"MC_MAX_PRC_PORT": "25000"},
    ],
)
def test_launch_server_process_drops_trainer_allocator_config(vllm_args, monkeypatch, rpc_range):
    for bound in ("MIN", "MAX"):
        for spelling in ("RPC", "PRC"):
            monkeypatch.delenv(f"MC_{bound}_{spelling}_PORT", raising=False)
    for name, value in rpc_range.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:True")

    env = {}
    process = SimpleNamespace(start=lambda: None)
    monkeypatch.setattr(mod.multiprocessing, "set_start_method", lambda *args, **kwargs: None)
    monkeypatch.setattr(mod.multiprocessing, "Process", lambda *, target, args: env.update(args[1]) or process)
    mod.launch_server_process({"_args": vllm_args, "_visible_devices": "0", "node_rank": 1})

    assert "PYTORCH_CUDA_ALLOC_CONF" not in env
    assert "PYTORCH_ALLOC_CONF" not in env
    assert "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
    assert "PYTORCH_ALLOC_CONF" not in os.environ
    assert {name: value for name, value in env.items() if name.startswith(("MC_MIN_", "MC_MAX_"))} == (
        rpc_range or {"MC_MIN_PRC_PORT": "27000", "MC_MAX_PRC_PORT": "28000"}
    )


@pytest.mark.unit
def test_build_vllm_subprocess_env_sets_batch_invariant_when_deterministic(vllm_args, monkeypatch):
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    vllm_args.vllm_enable_deterministic_inference = True
    env = mod._build_subprocess_env({"_args": vllm_args, "_visible_devices": "0"})
    assert env["VLLM_BATCH_INVARIANT"] == "1"


@pytest.mark.unit
def test_build_vllm_subprocess_env_enables_v2_runner_by_default(vllm_args):
    env = mod._build_subprocess_env({"_args": vllm_args, "_visible_devices": "0"})
    assert env["VLLM_USE_V2_MODEL_RUNNER"] == "1"


@pytest.mark.unit
def test_build_vllm_subprocess_env_no_batch_invariant_by_default(vllm_args, monkeypatch):
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    vllm_args.vllm_enable_deterministic_inference = False
    env = mod._build_subprocess_env({"_args": vllm_args, "_visible_devices": "0"})
    assert "VLLM_BATCH_INVARIANT" not in env


@pytest.mark.unit
@pytest.mark.parametrize("node_rank", [0, 1])
def test_build_vllm_subprocess_env_sets_disaggregation_side_channel(vllm_args, node_rank):
    env = mod._build_subprocess_env(
        {
            "_args": vllm_args,
            "_visible_devices": "0",
            "_worker_type": "prefill",
            "_disaggregation_bootstrap_port": 29999,
            "node_rank": node_rank,
            "host": "10.0.0.8",
        }
    )
    assert env["VLLM_MOONCAKE_BOOTSTRAP_PORT"] == "29999"
    if node_rank == 0:
        assert env["VLLM_NIXL_SIDE_CHANNEL_HOST"] == "10.0.0.8"
        assert env["VLLM_NIXL_SIDE_CHANNEL_PORT"] == "29999"


@pytest.mark.unit
def test_compute_server_args_adds_sleep_mode_for_offload_rollout(vllm_args):
    vllm_args.offload_rollout = True
    sa, _ = mod._compute_server_args(vllm_args, rank=0, dist_init_addr=None, host="127.0.0.1", port=8000)
    assert sa.get("enable_sleep_mode") is True
    assert vllm_args.vllm_enable_sleep_mode is True


@pytest.mark.unit
@pytest.mark.parametrize("worker", ["auto", "user.Worker"])
def test_weight_checker_preserves_worker_cls(vllm_args, monkeypatch, worker):
    monkeypatch.setattr(mod, "_VLLM_SERVER_FIELDS", {"worker_cls"})
    vllm_args.check_weight_update_equal = True
    server_args, _ = mod._compute_server_args(
        vllm_args, rank=0, dist_init_addr=None, host="127.0.0.1", port=8000, vllm_overrides={"worker_cls": worker}
    )
    assert server_args["worker_cls"] == worker


@pytest.mark.unit
def test_compute_server_args_no_sleep_mode_from_colocate(vllm_args):
    vllm_args.colocate = True
    vllm_args.offload_rollout = False
    sa, _ = mod._compute_server_args(vllm_args, rank=0, dist_init_addr=None, host="127.0.0.1", port=8000)
    assert "enable_sleep_mode" not in sa
    assert not getattr(vllm_args, "vllm_enable_sleep_mode", False)


@pytest.mark.unit
def test_get_base_gpu_id_colocate(vllm_args):
    vllm_args.colocate = True
    vllm_args.num_gpus_per_node = 8
    vllm_args.rollout_num_gpus_per_engine = 4
    assert mod.get_base_gpu_id(vllm_args, rank=1) == 4


@pytest.mark.unit
def test_start_weight_update_posts_four_phase_endpoint(vllm_engine, monkeypatch):
    calls: list[tuple] = []

    def fake_post(endpoint: str, payload: dict):
        calls.append((endpoint, payload))
        return {"ok": True}

    monkeypatch.setattr(vllm_engine, "_make_request", fake_post)

    result = vllm_engine.start_weight_update()

    assert result == {"ok": True}
    assert len(calls) == 1
    assert calls[0][0] == "start_weight_update"
    assert calls[0][1] == {}


@pytest.mark.unit
def test_start_draft_weight_update_posts_empty_body(vllm_engine, monkeypatch):
    calls: list[tuple] = []

    def fake_post(endpoint: str, payload: dict):
        calls.append((endpoint, payload))
        return {"ok": True}

    monkeypatch.setattr(vllm_engine, "_make_request", fake_post)

    result = vllm_engine.start_draft_weight_update()

    assert result == {"ok": True}
    assert calls == [("start_draft_weight_update", {})]


@pytest.mark.unit
def test_finish_weight_update_posts_empty_body(vllm_engine, monkeypatch):
    calls: list[tuple] = []

    def fake_post(endpoint: str, payload: dict):
        calls.append((endpoint, payload))
        return {"done": True}

    monkeypatch.setattr(vllm_engine, "_make_request", fake_post)

    result = vllm_engine.finish_weight_update()

    assert result == {"done": True}
    assert calls == [("finish_weight_update", {})]


@pytest.mark.unit
def test_finish_weight_update_commits_version(vllm_engine, monkeypatch):
    calls: list[tuple] = []

    def fake_post(endpoint: str, payload: dict):
        calls.append((endpoint, payload))
        return {"done": True}

    monkeypatch.setattr(vllm_engine, "_make_request", fake_post)

    assert vllm_engine.finish_weight_update(weight_version="42") == {"done": True}
    assert calls == [("finish_weight_update", {"weight_version": "42"})]


@pytest.mark.unit
@pytest.mark.parametrize("status_code", [200, 400, 500])
def test_finish_weight_update_propagates_http_result(vllm_engine, monkeypatch, status_code):
    calls = []

    def fake_post(url, *, json, timeout):
        calls.append((url, json, timeout))
        return _MockResponse(json_data={"done": status_code == 200}, status_code=status_code)

    monkeypatch.setattr(mod.requests, "post", fake_post)
    if status_code == 200:
        assert vllm_engine.finish_weight_update(weight_version="42") == {"done": True}
    else:
        with pytest.raises(requests.exceptions.HTTPError):
            vllm_engine.finish_weight_update(weight_version="42")
    assert calls == [("http://127.0.0.1:8765/finish_weight_update", {"weight_version": "42"}, None)]


@pytest.mark.unit
def test_update_weights_posts_ipc_payload(vllm_engine, monkeypatch):
    posted: list[tuple[str, dict]] = []

    def fake_post(endpoint: str, payload: dict):
        posted.append((endpoint, payload))
        return {"ok": True}

    monkeypatch.setattr(vllm_engine, "_make_request", fake_post)

    vllm_engine.update_weights(
        {
            "names": ["a", "b"],
            "dtype_names": ["bfloat16", "float32"],
            "shapes": [[2], [1]],
            "ipc_handles": {"uuid-gpu0": ("rebuild_fn", (1, 2, 3))},
            "tensor_sizes": [4, 4],
        }
    )

    assert posted[0][0] == "update_weights"
    sent = posted[0][1]["update_info"]
    # ipc_handles got cloudpickle'd into ipc_handles_pickled
    assert "ipc_handles" not in sent
    assert isinstance(sent["ipc_handles_pickled"], str)
    assert sent["names"] == ["a", "b"]
    assert sent["shapes"] == [[2], [1]]
    assert sent["tensor_sizes"] == [4, 4]
    assert "packed" not in sent


@pytest.mark.unit
def test_update_weights_serializes_rank_local_payloads(vllm_engine, monkeypatch):
    posted: list[tuple[str, dict]] = []

    def fake_post(endpoint: str, payload: dict):
        posted.append((endpoint, payload))
        return {"ok": True}

    monkeypatch.setattr(vllm_engine, "_make_request", fake_post)

    first = {
        "names": ["experts.0.weight"],
        "dtype_names": ["bfloat16"],
        "shapes": [[2]],
        "ipc_handles": {"uuid-gpu0": ("first", ())},
        "tensor_sizes": [4],
    }
    third = {
        **first,
        "names": ["experts.2.weight"],
        "ipc_handles": {"uuid-gpu2": ("third", ())},
    }
    vllm_engine.update_weights([first, None, third])

    sent = posted[0][1]["update_info"]
    assert sent[1] is None
    assert sent[0]["names"] == ["experts.0.weight"]
    assert sent[2]["names"] == ["experts.2.weight"]
    assert "ipc_handles" not in sent[0]
    assert "ipc_handles" not in sent[2]
    assert isinstance(sent[0]["ipc_handles_pickled"], str)
    assert isinstance(sent[2]["ipc_handles_pickled"], str)


@pytest.mark.unit
def test_update_weights_propagates_failure(vllm_engine, monkeypatch):
    def fake_post_fail(endpoint: str, payload: dict) -> dict:
        raise RuntimeError("simulated POST failure")

    monkeypatch.setattr(vllm_engine, "_make_request", fake_post_fail)

    with pytest.raises(RuntimeError, match="simulated POST failure"):
        vllm_engine.update_weights(
            {"names": [], "dtype_names": [], "shapes": [], "ipc_handles": {}, "tensor_sizes": []}
        )


@pytest.mark.unit
def test_get_weight_version_reads_vllm_weight_info(vllm_engine, monkeypatch):
    monkeypatch.setattr(
        mod.requests,
        "get",
        lambda *args, **kwargs: _MockResponse(json_data={"weight_version": "7"}),
    )

    assert vllm_engine.get_weight_version() == "7"


@pytest.mark.unit
def test_get_weight_version_preserves_uninitialized_none(vllm_engine, monkeypatch):
    monkeypatch.setattr(
        mod.requests,
        "get",
        lambda *args, **kwargs: _MockResponse(json_data={"weight_version": None}),
    )

    assert vllm_engine.get_weight_version() is None


@pytest.mark.unit
def test_set_weight_version_updates_vllm(vllm_engine, monkeypatch):
    calls: list[tuple] = []

    def fake_post(endpoint: str, payload: dict):
        calls.append((endpoint, payload))
        return {"success": True}

    monkeypatch.setattr(vllm_engine, "_make_request", fake_post)

    assert vllm_engine.set_weight_version("9") == {"success": True}
    assert calls == [("update_weight_version", {"new_version": "9"})]


@pytest.mark.unit
def test_get_weight_version_worker_rank_returns_none_without_raise(vllm_engine):
    """Worker ranks short-circuit (matches the class-wide idiom)."""
    vllm_engine.node_rank = 1
    assert vllm_engine.get_weight_version() is None


@pytest.mark.unit
def test_update_weights_from_distributed_posts_update_weights_without_checkpoint_flag(vllm_engine, monkeypatch):
    calls: list[dict] = []

    def fake_make_request(endpoint: str, payload: dict) -> dict:
        calls.append(payload.get("update_info", payload))
        return {"ok": True}

    monkeypatch.setattr(vllm_engine, "_make_request", fake_make_request)

    names = ["layer.0.weight"]
    dtypes = [torch.float32]
    shapes = [torch.Size([2, 2])]

    vllm_engine.update_weights_from_distributed(
        names,
        dtypes,
        shapes,
        weight_version="7",
    )

    assert len(calls) == 1
    info = calls[0]
    assert info["names"] == names
    assert info["dtype_names"] == ["float32"]
    assert info["shapes"] == [[2, 2]]
    assert info["packed"] is True
    assert "is_checkpoint_format" not in info


@pytest.mark.unit
@pytest.mark.parametrize(
    ("host", "expected_host"),
    [
        ("127.0.0.1", "127.0.0.1"),
        ("2001:db8::1", "[2001:db8::1]"),
        ("[2001:db8::1]", "[2001:db8::1]"),
    ],
)
@pytest.mark.parametrize("use_args_router", [False, True])
def test_init_formats_server_and_router_hosts_for_urls(vllm_engine, monkeypatch, host, expected_host, use_args_router):
    server_args = {}
    monkeypatch.setattr(vllm_engine, "_init_external", lambda args, **kwargs: server_args.update(args))
    vllm_engine.args.vllm_router_ip = host
    vllm_engine.args.vllm_router_port = 30000

    vllm_engine.init(
        dist_init_addr="127.0.0.1:29500",
        port=8765,
        nccl_port=None,
        host=host,
        router_ip=None if use_args_router else host,
        router_port=None if use_args_router else 30000,
    )

    assert server_args["host"] == expected_host
    assert vllm_engine.server_host == expected_host
    assert vllm_engine.router_ip == expected_host
    assert vllm_engine.router_port == 30000
    assert vllm_engine.get_url() == f"http://{expected_host}:8765"


@pytest.mark.unit
@pytest.mark.parametrize("actual_tp", [1, 2])
def test_external_registration_uses_verified_actual_metadata(vllm_engine, monkeypatch, actual_tp):
    vllm_engine.server_host = "127.0.0.1"
    vllm_engine.server_port = 8000
    actual = {"tensor_parallel_size": actual_tp, "disaggregation_bootstrap_port": 22000}
    monkeypatch.setattr(mod, "get_server_info", lambda url: actual)
    register = Mock()
    monkeypatch.setattr(vllm_engine, "_register_to_router", register)
    expected = {"tensor_parallel_size": 1, "_disaggregation_bootstrap_port": 12000}
    if actual_tp == 1:
        vllm_engine._init_external(expected, ["tensor_parallel_size"])
        register.assert_called_once_with(actual)
    else:
        with pytest.raises(AssertionError):
            vllm_engine._init_external(expected, ["tensor_parallel_size"])
        register.assert_not_called()


@pytest.mark.unit
@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("address, expected_port", [(None, 12000), ("127.0.0.1:8998", 8998)])
def test_prefill_registration_preserves_explicit_bootstrap(vllm_engine, monkeypatch, multi, address, expected_port):
    vllm_engine.worker_type = "prefill"
    vllm_engine.router_ip = "127.0.0.1"
    vllm_engine.router_port = 30000
    connector = {
        "kv_connector": "MooncakeConnector",
        "kv_connector_extra_config": {} if address is None else {"bootstrap_server_address": address},
    }
    config = (
        {"kv_connector": "MultiConnector", "kv_connector_extra_config": {"connectors": [connector]}}
        if multi
        else connector
    )
    register = Mock()
    monkeypatch.setattr(mod, "register_worker", register)
    vllm_engine._register_to_router({"kv_transfer_config": config, "_disaggregation_bootstrap_port": 12000})
    assert register.call_args.args[1]["bootstrap_port"] == expected_port


@pytest.mark.unit
def test_launch_server_process_brackets_ipv6_health_url(vllm_args, monkeypatch):
    process = SimpleNamespace(start=lambda: None, is_alive=lambda: True)
    base_urls = []
    subprocess_args = {}

    monkeypatch.setattr(mod, "_build_subprocess_env", lambda _: {})
    monkeypatch.setattr(mod.multiprocessing, "set_start_method", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        mod.multiprocessing,
        "Process",
        lambda *, target, args: subprocess_args.update(args[0]) or process,
    )
    monkeypatch.setattr(mod, "_wait_server_healthy", lambda base_url, **_: base_urls.append(base_url))

    launched_process = mod.launch_server_process(
        {
            "_args": vllm_args,
            "_visible_devices": "0",
            "host": "[2001:db8::1]",
            "port": 8000,
            "node_rank": 0,
        }
    )

    assert launched_process is process
    assert subprocess_args["host"] == "2001:db8::1"
    assert base_urls == ["http://[2001:db8::1]:8000"]


@pytest.mark.parametrize("encoder_only", [False, True])
@pytest.mark.parametrize("parent_alive", [False, True])
def test_spawned_server_selects_current_entrypoint(monkeypatch, encoder_only, parent_alive):
    from vllm.entrypoints.cli.serve import ServeSubcommand
    from vllm.entrypoints.common import cli_args

    calls = []
    watchers = []
    parent = SimpleNamespace(is_alive=lambda: parent_alive, join=lambda: calls.append("joined"))
    monkeypatch.setattr(mod.multiprocessing, "parent_process", lambda: parent)
    monkeypatch.setattr(
        mod, "Thread", lambda *, target, daemon: SimpleNamespace(start=lambda: watchers.append(target))
    )
    monkeypatch.setattr(mod, "kill_process_tree", lambda pid: calls.append(pid))
    monkeypatch.setattr(mod, "_prepare_server_stdin", lambda: None)
    monkeypatch.setattr(mod.os, "getpid", lambda: 123)
    monkeypatch.setattr(
        cli_args, "make_arg_parser", lambda _: SimpleNamespace(parse_args=lambda *, args, namespace: namespace)
    )
    monkeypatch.setattr(cli_args, "validate_parsed_serve_args", lambda args: None)
    monkeypatch.setattr(ServeSubcommand, "cmd", lambda args: calls.append(vars(args)), raising=False)
    kwargs = {"ec_transfer_config": {"ec_role": "ec_producer"}} if encoder_only else {}
    mod._run_vllm_server(kwargs, {})
    assert calls == ([kwargs] if parent_alive else [])
    assert len(watchers) == 1
    watchers[0]()
    assert calls[-2:] == ["joined", 123]


@pytest.mark.unit
def test_get_base_gpu_id_with_critic_offset(vllm_args):
    vllm_args.colocate = False
    vllm_args.debug_rollout_only = False
    vllm_args.actor_num_gpus_per_node = 4
    vllm_args.actor_num_nodes = 1
    vllm_args.use_critic = True
    vllm_args.critic_num_gpus_per_node = 2
    vllm_args.critic_num_nodes = 1
    vllm_args.num_gpus_per_node = 8
    vllm_args.rollout_num_gpus_per_engine = 2
    # actor 4 + critic 2 + rank0*2 = 6
    assert mod.get_base_gpu_id(vllm_args, rank=0) == 6


@pytest.mark.unit
def test_resume_memory_occupation_wake_tags_query(vllm_engine, monkeypatch):
    seen: list[tuple] = []

    def fake_post(url, *, params=None, timeout=30, json=None):
        seen.append((url, params, timeout, json))
        return _MockResponse(json_data={"ok": True})

    vllm_args = vllm_engine.args
    vllm_args.vllm_enable_sleep_mode = True
    monkeypatch.setattr(mod.requests, "post", fake_post)

    vllm_engine.resume_memory_occupation(tags=["weights", "cuda_graph"])

    assert len(seen) == 1
    assert seen[0][1] == [("tags", "weights")]


@pytest.mark.unit
def test_resume_memory_occupation_returns_none_for_unsupported_tags(vllm_engine, monkeypatch):
    seen: list[tuple] = []

    def fake_post(url, *, params=None, timeout=30, json=None):
        seen.append((url, params, timeout, json))
        return _MockResponse(json_data={"ok": True})

    monkeypatch.setattr(mod.requests, "post", fake_post)

    assert vllm_engine.resume_memory_occupation(tags=["cuda_graph"]) == {"ok": True}
    assert seen[0][1] is None


@pytest.mark.unit
@pytest.mark.parametrize("node_rank", [0, 1])
def test_release_memory_occupation_keeps_requests_during_sleep(vllm_engine, monkeypatch, node_rank):
    calls: list[str] = []

    def fake_post(url, *, params=None, timeout=30, json=None):
        calls.append(url)
        assert params == {"level": 2, "mode": "keep"}
        assert timeout == 30
        assert json is None
        return _MockResponse(json_data={"ok": True, "sleep_mode": True})

    vllm_engine.args.vllm_enable_sleep_mode = False
    vllm_engine.node_rank = node_rank
    monkeypatch.setattr(mod.requests, "post", fake_post)

    assert vllm_engine.release_memory_occupation(level=2) == (
        {"ok": True, "sleep_mode": True} if node_rank == 0 else None
    )
    assert calls == (["http://127.0.0.1:8765/sleep"] if node_rank == 0 else [])


@pytest.mark.unit
@pytest.mark.parametrize("node_rank", [0, 1])
def test_resume_memory_occupation_posts_wake_even_when_sleep_disabled(vllm_engine, monkeypatch, node_rank):
    seen: list[tuple] = []

    def fake_post(url, *, params=None, timeout=30, json=None):
        seen.append((url, params, timeout, json))
        return _MockResponse(json_data={"ok": True, "sleep_mode": True})

    vllm_engine.args.vllm_enable_sleep_mode = False
    vllm_engine.node_rank = node_rank
    monkeypatch.setattr(mod.requests, "post", fake_post)

    assert vllm_engine.resume_memory_occupation() == ({"ok": True, "sleep_mode": True} if node_rank == 0 else None)
    assert seen == ([("http://127.0.0.1:8765/wake_up", None, 30, None)] if node_rank == 0 else [])


@pytest.mark.unit
def test_init_weights_update_group_posts_init_info(vllm_engine, monkeypatch):
    calls: list[tuple] = []

    def fake_post(endpoint: str, payload: dict):
        calls.append((endpoint, payload))
        return {"initialized": True}

    monkeypatch.setattr(vllm_engine, "_make_request", fake_post)

    result = vllm_engine.init_weights_update_group(
        "127.0.0.1",
        29500,
        rank_offset=1,
        world_size=4,
        group_name="unused",
        backend="nccl",
    )

    assert result == {"initialized": True}
    assert len(calls) == 1
    assert calls[0][0] == "init_weight_transfer_engine"
    assert calls[0][1]["init_info"]["master_address"] == "127.0.0.1"
    assert calls[0][1]["init_info"]["rank_offset"] == 1


@pytest.mark.unit
def test_update_weights_from_disk_posts_collective_rpc(vllm_engine, monkeypatch):
    seen: list[tuple] = []

    def fake_post(url, *, params=None, timeout=30, json=None):
        seen.append((url, params, timeout, json))
        return _MockResponse(json_data={"reloaded": True})

    monkeypatch.setattr(mod.requests, "post", fake_post)

    assert vllm_engine.update_weights_from_disk("/tmp/model", weight_version="8") == {"reloaded": True}
    assert seen[0][0] == "http://127.0.0.1:8765/collective_rpc"
    assert seen[0][3]["method"] == "reload_weights"
    assert seen[1][0] == "http://127.0.0.1:8765/update_weight_version"
    assert seen[1][3] == {"new_version": "8"}


@pytest.mark.unit
@pytest.mark.parametrize("flush_cache", [False, True])
def test_pipeline_rl_pause_and_disk_reload(vllm_engine, monkeypatch, flush_cache):
    calls = []

    def post(url, *, json, params=None, timeout=None):
        assert timeout is None
        calls.append((url, json, params))
        return _MockResponse(json_data={"success": True})

    monkeypatch.setattr(mod.requests, "post", post)
    monkeypatch.setattr(vllm_engine, "set_weight_version", lambda version: None)
    vllm_engine.pause_generation(mode="abort" if flush_cache else "in_place")
    vllm_engine.update_weights_from_disk("/weights", weight_version="2", flush_cache=flush_cache)
    vllm_engine.continue_generation()

    assert calls == [
        (
            "http://127.0.0.1:8765/pause",
            {},
            {"mode": "abort" if flush_cache else "keep", "clear_cache": "false"},
        ),
        (
            "http://127.0.0.1:8765/collective_rpc",
            {"method": "reload_weights", "kwargs": {"weights_path": "/weights", "is_checkpoint_format": True}},
            None,
        ),
        ("http://127.0.0.1:8765/resume", {}, None),
    ]


def test_pipeline_rl_worker_rank_does_not_send_control_requests(vllm_engine, monkeypatch):
    vllm_engine.node_rank = 1
    monkeypatch.setattr(
        mod.requests, "post", lambda *args, **kwargs: pytest.fail("Only node rank zero controls serving")
    )
    vllm_engine.pause_generation()
    vllm_engine.update_weights_from_disk("/weights", weight_version="2")
    vllm_engine.continue_generation()


def test_pull_weights_posts_collective_rpc(vllm_engine, monkeypatch):
    vllm_engine.args.update_weight_local_checkpoint_dir = "/local/checkpoint"
    vllm_engine.args.update_weight_disk_dir = "/shared/checkpoints"
    seen = []

    def fake_post(url, *, json=None, timeout=None):
        seen.append((url, json))
        return _MockResponse(json_data={"success": True, "weight_version": "8"})

    monkeypatch.setattr(mod.requests, "post", fake_post)

    assert vllm_engine.pull_weights(8) == {"success": True, "weight_version": "8"}
    assert seen == [
        (
            "http://127.0.0.1:8765/collective_rpc",
            {
                "method": "pull_weights",
                "kwargs": {
                    "local_checkpoint_dir": "/local/checkpoint",
                    "source_dir": "/shared/checkpoints",
                    "target_version": 8,
                },
            },
        ),
    ]


@pytest.mark.unit
@pytest.mark.parametrize("operation", ["pull", "reload"])
def test_disk_update_does_not_advance_version_on_failure(vllm_engine, monkeypatch, operation):
    vllm_engine.args.update_weight_local_checkpoint_dir = "/local/checkpoint"
    vllm_engine.args.update_weight_disk_dir = "/shared/checkpoints"
    set_version = Mock()
    monkeypatch.setattr(vllm_engine, "set_weight_version", set_version)

    def fake_post(url, *, json=None, timeout=None):
        del url, json
        return _MockResponse(status_code=500, text="disk update failed")

    monkeypatch.setattr(mod.requests, "post", fake_post)

    with pytest.raises(requests.exceptions.HTTPError) as error:
        if operation == "pull":
            vllm_engine.pull_weights(8)
        else:
            vllm_engine.update_weights_from_disk("/local/checkpoint", weight_version="8")
    set_version.assert_not_called()
    assert "disk update failed" in str(error.value.__notes__)


@pytest.mark.unit
def test_profile_worker_rank_skips_http(vllm_engine, monkeypatch):
    vllm_engine.node_rank = 1
    monkeypatch.setattr(mod.requests, "post", lambda *args, **kwargs: pytest.fail("unexpected HTTP request"))

    assert vllm_engine.start_profile() is None
    assert vllm_engine.stop_profile() is None


@pytest.mark.unit
@pytest.mark.parametrize("action", ["checksum", "reset", "compare"])
def test_check_weights_worker_rank_skips_http(vllm_engine, monkeypatch, action):
    vllm_engine.node_rank = 1
    monkeypatch.setattr(mod.requests, "post", lambda *args, **kwargs: pytest.fail("unexpected HTTP request"))
    assert vllm_engine.check_weights(action) is None


@pytest.mark.unit
def test_weight_checker_uses_native_checksum_reset_and_compare(vllm_engine, monkeypatch):
    rank = "dp0:pp0:pcp0:tp0"
    name = f"{rank}:model.weight"
    monkeypatch.setattr(mod, "get_server_info", lambda *args, **kwargs: {})
    monkeypatch.setattr(mod.requests, "get", lambda *args, **kwargs: _MockResponse(json_data={"is_paused": True}))
    post = Mock(
        side_effect=[
            _MockResponse(json_data={"checksums": {name: "a" * 64}}),
            _MockResponse(json_data={"status": "reset"}),
            _MockResponse(json_data={"match": True, "mismatches": []}),
        ]
    )
    monkeypatch.setattr(mod.requests, "post", post)

    ranks = vllm_engine.get_weight_check_info()["rank_prefixes"]
    assert ranks == [rank]
    baseline = vllm_engine.check_weights("checksum", expected_ranks=ranks)
    assert baseline == {name: "a" * 64}
    assert vllm_engine.check_weights("reset") is None
    assert vllm_engine.check_weights("compare", baseline=baseline) is None
    assert [request.kwargs["json"] for request in post.call_args_list] == [
        {"action": "checksum"},
        {"action": "reset"},
        {"action": "compare", "baseline": {name: "a" * 64}},
    ]


@pytest.mark.unit
@pytest.mark.parametrize("action", ["snapshot", "reset_tensors", "invalid", "checksum", "compare"])
def test_check_weights_rejects_invalid_requests(vllm_engine, monkeypatch, action):
    monkeypatch.setattr(mod.requests, "post", lambda *args, **kwargs: pytest.fail("unexpected HTTP request"))
    with pytest.raises(ValueError):
        vllm_engine.check_weights(action)


@pytest.mark.unit
@pytest.mark.parametrize("baseline", [None, {}, ["layer.weight"], "invalid", 123])
def test_compare_rejects_invalid_baseline_before_http(vllm_engine, monkeypatch, baseline):
    post = Mock()
    monkeypatch.setattr(mod.requests, "post", post)
    with pytest.raises(ValueError, match="non-empty baseline dictionary"):
        vllm_engine.check_weights("compare", baseline=baseline)
    post.assert_not_called()


@pytest.mark.unit
@pytest.mark.parametrize("count", [1, 10, 11, 1000])
def test_compare_limits_mismatch_details_in_errors(vllm_engine, monkeypatch, caplog, count):
    keys = [f"dp0:pp0:pcp0:tp0:layer.{i}.weight" for i in range(count)]
    monkeypatch.setattr(vllm_engine, "_make_request", Mock(return_value={"match": False, "mismatches": keys}))

    with caplog.at_level("DEBUG", logger=mod.__name__), pytest.raises(ValueError) as error:
        vllm_engine.check_weights("compare", baseline={keys[0]: "a" * 64})

    if count <= 10:
        assert str(error.value) == f"mismatches={keys}"
        assert not caplog.messages
    else:
        assert str(error.value) == f"mismatch_count={count}, mismatches={keys[:10]}, omitted={count - 10}"
        assert caplog.messages == [f"Full weight checker mismatches: {keys}"]


@pytest.mark.unit
def test_compare_omits_full_mismatch_list_at_info(vllm_engine, monkeypatch, caplog):
    keys = [f"layer.{i}.weight" for i in range(11)]
    monkeypatch.setattr(vllm_engine, "_make_request", Mock(return_value={"match": False, "mismatches": keys}))

    with caplog.at_level("INFO", logger=mod.__name__), pytest.raises(ValueError) as error:
        vllm_engine.check_weights("compare", baseline={keys[0]: "a" * 64})

    assert keys[-1] not in str(error.value)
    assert keys[-1] not in caplog.text


@pytest.mark.unit
def test_check_weights_propagates_http_failure(vllm_engine, monkeypatch):
    monkeypatch.setattr(mod.requests, "post", lambda *args, **kwargs: _MockResponse(status_code=404))
    with pytest.raises(requests.HTTPError, match="404"):
        vllm_engine.check_weights("checksum", expected_ranks=["dp0:pp0:pcp0:tp0"])


@pytest.mark.unit
def test_weight_check_info_uses_actual_endpoint_layout(vllm_engine, monkeypatch):
    get = Mock(return_value=_MockResponse(json_data={"is_paused": True}))
    monkeypatch.setattr(mod.requests, "get", get)
    info = Mock(
        return_value={
            "tensor_parallel_size": 2,
            "data_parallel_size": 8,
            "data_parallel_size_local": 1,
            "data_parallel_index": 4,
            "data_parallel_external_lb": True,
        }
    )
    monkeypatch.setattr(mod, "get_server_info", info)
    assert vllm_engine.get_weight_check_info() == {
        "url": "http://127.0.0.1:8765",
        "generation": 0,
        "rank_prefixes": ["dp4:pp0:pcp0:tp0", "dp4:pp0:pcp0:tp1"],
    }
    get.assert_called_once_with("http://127.0.0.1:8765/is_paused", timeout=300.0)
    info.assert_called_once_with("http://127.0.0.1:8765", timeout=300.0)


@pytest.mark.unit
@pytest.mark.parametrize("body", [b'{"is_paused": false}', b'{"is_paused": 1}', b"{}", b"null", b"[]", b"not JSON"])
def test_weight_check_info_repauses_when_status_is_unconfirmed(vllm_engine, monkeypatch, body):
    response = requests.Response()
    response.status_code = 200
    response._content = body
    monkeypatch.setattr(mod.requests, "get", Mock(return_value=response))
    pause = Mock()
    monkeypatch.setattr(vllm_engine, "pause_generation", pause)
    info = Mock()
    monkeypatch.setattr(mod, "get_server_info", info)
    with pytest.raises(RuntimeError, match=r"requires paused generation at http://127\.0\.0\.1:8765.*/is_paused"):
        vllm_engine.get_weight_check_info()
    pause.assert_called_once_with()
    info.assert_not_called()


@pytest.mark.unit
def test_weight_check_info_reports_failed_repause(vllm_engine, monkeypatch):
    monkeypatch.setattr(mod.requests, "get", Mock(return_value=_MockResponse(json_data={"is_paused": False})))
    error = requests.ConnectionError("engine unavailable")
    monkeypatch.setattr(vllm_engine, "pause_generation", Mock(side_effect=error))
    with pytest.raises(RuntimeError, match="re-pause request failed") as failure:
        vllm_engine.get_weight_check_info()
    assert failure.value.__cause__ is error


@pytest.mark.unit
@pytest.mark.parametrize("operation", ["pull", "reload"])
@pytest.mark.parametrize("response_kind", ["empty", "json", "invalid", "connection_error"])
def test_disk_update_response_and_version_order(vllm_engine, monkeypatch, operation, response_kind):
    vllm_engine.args.update_weight_local_checkpoint_dir = "/local"
    vllm_engine.args.update_weight_disk_dir = "/shared"
    calls = []

    def post(url, *, json, timeout):
        assert timeout is None
        calls.append(json["method"])
        if response_kind == "connection_error":
            raise requests.ConnectionError("disconnected")
        if response_kind == "invalid":
            return _MockResponse(text="not JSON")
        return _MockResponse(json_data={"success": True} if response_kind == "json" else None)

    monkeypatch.setattr(mod.requests, "post", post)
    monkeypatch.setattr(vllm_engine, "set_weight_version", lambda version: calls.append(("version", version)))
    if response_kind in ("invalid", "connection_error"):
        with pytest.raises(ValueError if response_kind == "invalid" else requests.ConnectionError):
            if operation == "pull":
                vllm_engine.pull_weights(8)
            else:
                vllm_engine.update_weights_from_disk("/local", weight_version="8")
    else:
        result = (
            vllm_engine.pull_weights(8)
            if operation == "pull"
            else vllm_engine.update_weights_from_disk("/local", weight_version="8")
        )
        assert result == ({"success": True} if response_kind == "json" else {"ok": True})
    expected = ["pull_weights" if operation == "pull" else "reload_weights"]
    if operation == "reload" and response_kind in ("empty", "json"):
        expected.append(("version", "8"))
    assert calls == expected


@pytest.mark.unit
def test_pull_weights_worker_rank_skips_http(vllm_engine, monkeypatch):
    vllm_engine.node_rank = 1
    vllm_engine.args.update_weight_local_checkpoint_dir = "/local"
    vllm_engine.args.update_weight_disk_dir = "/shared"
    monkeypatch.setattr(mod.requests, "post", lambda *args, **kwargs: pytest.fail("unexpected HTTP request"))
    assert vllm_engine.pull_weights(8) is None


@pytest.mark.unit
def test_update_weights_from_disk_surfaces_http_error(vllm_engine, monkeypatch):
    def fake_post(url, *, params=None, timeout=30, json=None):
        return _MockResponse(text="boom", status_code=500)

    monkeypatch.setattr(mod.requests, "post", fake_post)
    with pytest.raises(requests.exceptions.HTTPError):
        vllm_engine.update_weights_from_disk("/tmp/model")


@pytest.mark.unit
def test_resolve_parallel_sizes_is_per_engine_not_global(vllm_args):
    # The global flag is 1, but THIS engine has 2 GPUs → tp must be 2 (per-engine), not 1.
    # A stale global vllm_tp_size must NOT shadow the per-engine value.
    vllm_args.rollout_num_gpus_per_engine = 1
    vllm_args.vllm_pipeline_parallel_size = 1
    vllm_args.vllm_tp_size = 1  # stale global; must be ignored now
    tp, pp, pcp, dp = mod._resolve_parallel_sizes(vllm_args, gpus_per_engine=2)
    assert (tp, pp, pcp, dp) == (2, 1, 1, 1)


@pytest.mark.unit
def test_launch_config_heterogeneous_per_group_tp(vllm_args):
    vllm_args.num_gpus_per_node = 8
    vllm_args.rollout_num_gpus_per_engine = 1
    vllm_args.vllm_pipeline_parallel_size = 1
    sa, _ = mod._compute_server_args(
        vllm_args, rank=0, dist_init_addr=None, host="127.0.0.1", port=8000, num_gpus_per_engine=2
    )
    assert sa["tensor_parallel_size"] == 2
    assert sa["nnodes"] == 1


@pytest.mark.unit
def test_resolve_parallel_sizes_dp_consumes_gpus(vllm_args):
    # vLLM DP consumes GPUs (total = tp * pp * pcp * dp), so tp = gpus // (pp * pcp * dp).
    # dp=2, pp=1, 4 GPUs/engine → tp=2.
    vllm_args.vllm_pipeline_parallel_size = 1
    vllm_args.vllm_data_parallel_size = 2
    vllm_args.vllm_dp_size = 2
    tp, pp, pcp, dp = mod._resolve_parallel_sizes(vllm_args, gpus_per_engine=4)
    assert (tp, pp, pcp, dp) == (2, 1, 1, 2)


@pytest.mark.unit
def test_resolve_parallel_sizes_dp_and_pp_combined(vllm_args):
    # dp=2, pp=2, 8 GPUs/engine → tp = 8 // (2*2) = 2.
    vllm_args.vllm_pipeline_parallel_size = 2
    vllm_args.vllm_data_parallel_size = 2
    vllm_args.vllm_dp_size = 2
    tp, pp, pcp, dp = mod._resolve_parallel_sizes(vllm_args, gpus_per_engine=8)
    assert (tp, pp, pcp, dp) == (2, 2, 1, 2)


@pytest.mark.unit
def test_resolve_parallel_sizes_pcp_consumes_gpus(vllm_args):
    vllm_args.vllm_pipeline_parallel_size = 2
    vllm_args.vllm_prefill_context_parallel_size = 2
    vllm_args.vllm_data_parallel_size = 1
    vllm_args.vllm_dp_size = 1

    tp, pp, pcp, dp = mod._resolve_parallel_sizes(vllm_args, gpus_per_engine=8)

    assert (tp, pp, pcp, dp) == (2, 2, 2, 1)


@pytest.mark.unit
@pytest.mark.parametrize("field", ["ep_size", "expert_parallel_size", "moe_dp_size", "moe_data_parallel_size"])
def test_resolve_parallel_sizes_rejects_pseudo_expert_overrides(vllm_args, field):
    with pytest.raises(ValueError, match="does not accept explicit EP/MoE-DP sizes"):
        mod._resolve_parallel_sizes(vllm_args, gpus_per_engine=4, overrides={field: 4})


@pytest.mark.unit
@pytest.mark.parametrize("field", ["tp_size", "pp_size", "pcp_size", "dp_size"])
def test_resolve_parallel_sizes_rejects_non_native_aliases(vllm_args, field):
    with pytest.raises(ValueError, match="native field names"):
        mod._resolve_parallel_sizes(vllm_args, gpus_per_engine=4, overrides={field: 1})


@pytest.mark.unit
def test_resolve_parallel_sizes_rejects_indivisible_dp(vllm_args):
    # gpus_per_engine not divisible by pp*dp must raise (fail fast, not desync the rendezvous).
    vllm_args.vllm_pipeline_parallel_size = 1
    vllm_args.vllm_data_parallel_size = 2
    vllm_args.vllm_dp_size = 2
    with pytest.raises(ValueError, match="divisible"):
        mod._resolve_parallel_sizes(vllm_args, gpus_per_engine=3)


@pytest.mark.unit
def test_make_request_short_circuits_on_headless(vllm_engine, monkeypatch):
    # _make_request is the single control-plane POST choke point; on a headless worker
    # (node_rank>0) it must no-op to None without issuing any HTTP request.
    def _boom(*a, **k):
        raise AssertionError("control-plane HTTP must not be called on a headless worker")

    monkeypatch.setattr(mod.requests, "post", _boom)
    vllm_engine.node_rank = 1
    assert vllm_engine._make_request("whatever", {}) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
