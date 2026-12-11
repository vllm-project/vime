import argparse
import json
import logging
from dataclasses import fields, is_dataclass

from vllm.engine.arg_utils import AsyncEngineArgs, _expand_json_human_readable_numbers
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm_router.launch_router import RouterArgs

from vime.utils.http_utils import _wrap_ipv6

logger = logging.getLogger(__name__)


def _watchdog_abort_on_timeout_supported() -> bool:
    """Whether the installed vLLM still models ``abort_on_timeout``.

    Recent releases dropped the field, and passing it then fails engine startup
    with a validation error, so the default is only set when it exists.
    """
    try:
        from vllm.config import WatchdogConfig
    except Exception:
        return False
    if is_dataclass(WatchdogConfig):
        return any(field.name == "abort_on_timeout" for field in fields(WatchdogConfig))
    model_fields = getattr(WatchdogConfig, "model_fields", None) or {}
    return "abort_on_timeout" in model_fields


# TODO: use all vllm router arguments with `--vllm-router` prefix
def add_vllm_router_arguments(parser):
    """
    Add arguments to the parser for the vLLM router.
    """
    parser.add_argument(
        "--vllm-router-ip",
        type=str,
        default=None,
        help="IP address of the vLLM router",
    )
    parser.add_argument(
        "--vllm-router-port",
        type=int,
        default=None,
        help="Port of the vLLM router",
    )
    parser.add_argument(
        "--vllm-router-request-timeout-secs",
        type=int,
        default=14400,
        help="Timeout for requests to the vLLM router in seconds",
    )
    RouterArgs.add_cli_args(parser, use_router_prefix=True, exclude_host_port=True)
    # Keep driver logs quiet by default while allowing --router-log-level to
    # expose router dispatch and retry details when needed.
    parser.set_defaults(router_log_level="warning", router_kv_connector="mooncake")
    return parser


def add_vllm_arguments(parser):
    """
    Add arguments to the parser for the vLLM server.
    """
    parser = add_vllm_router_arguments(parser)
    parser.set_defaults(router_balance_abs_threshold=10, router_balance_rel_threshold=1.2)
    parser.add_argument("--vllm-server-concurrency", type=int, default=512)
    parser.add_argument(
        "--vllm-python-executable",
        default=None,
        help="Python executable or activation wrapper used to start vLLM server subprocesses. "
        "Must exist on every rollout node. Ray actors remain in the training environment.",
    )
    parser.add_argument(
        "--vllm-enable-deterministic-inference",
        action="store_true",
        default=False,
        help=(
            "Make rollout sampling deterministic. Forwards a per-sample ``seed`` "
            "AND exports ``VLLM_BATCH_INVARIANT=1`` to the vLLM subprocess."
        ),
    )
    # Monkey-patch parser to prefix all engine flags with --vllm- / vllm_
    old_add_argument = parser.add_argument
    old_add_argument_group = parser.add_argument_group

    skipped_args = [
        "model",
        "config",
        "trust_remote_code",
        "seed",
        "tensor_parallel_size",
        "nnodes",
        "node_rank",
        "master_addr",
        "master_port",
        "data_parallel_backend",
        "distributed_executor_backend",
        "port",
        "host",
        "enable_return_routed_experts",
    ]

    def _wrap_add_argument(target_add_argument):
        def wrapper(*name_or_flags, **kwargs):
            """
            Add arguments to the parser, ensuring that the server arguments are prefixed and skippable.
            """
            canonical = kwargs.get("dest")
            if canonical is None:
                for s in name_or_flags:
                    if isinstance(s, str) and s.startswith("--"):
                        canonical = s[2:].replace("-", "_")
                        break
            if canonical in skipped_args:
                return None

            # If not skipped, proceed to prefix flags and dest
            new_flags = []
            for s in name_or_flags:
                if isinstance(s, str) and s.startswith("-"):
                    new_flags.append(f"--vllm-{s.lstrip('-')}")
                else:
                    new_flags.append(s)

            # Prepare kwargs for the actual add_argument call.
            # Make a copy to avoid modifying the original kwargs dict.
            new_kwargs = kwargs.copy()
            if canonical == "kv_transfer_config":
                native_type = new_kwargs["type"]

                def parse_kv_transfer_config(value):
                    parsed = native_type(value)
                    if parsed is None:
                        return None
                    explicit = json.loads(_expand_json_human_readable_numbers(value))
                    return {
                        field.name: getattr(parsed, field.name)
                        for field in fields(parsed)
                        if field.name in explicit and not (field.name == "engine_id" and explicit[field.name] is None)
                    }

                new_kwargs["type"] = parse_kv_transfer_config
            # If 'dest' is explicitly provided and is a string, prefix it.
            # This ensures the attribute on the args namespace becomes, e.g., args.vllm_dest_name.
            if "dest" in new_kwargs and isinstance(new_kwargs["dest"], str):
                if not new_kwargs["dest"].startswith("vllm_"):
                    new_kwargs["dest"] = f"vllm_{new_kwargs['dest']}"

            return target_add_argument(*new_flags, **new_kwargs)

        return wrapper

    def patched_add_argument_group(*g_args, **g_kwargs):
        group = old_add_argument_group(*g_args, **g_kwargs)
        group.add_argument = _wrap_add_argument(group.add_argument)
        return group

    parser.add_argument = _wrap_add_argument(old_add_argument)
    parser.add_argument_group = patched_add_argument_group
    AsyncEngineArgs.add_cli_args(parser)
    # Abort on watchdog timeout by default, on the vLLM versions that still
    # model the field; newer ones reject it and apply their own defaults.
    if _watchdog_abort_on_timeout_supported():
        parser.set_defaults(vllm_watchdog_config={"abort_on_timeout": True})
    from vllm.entrypoints.common.cli_args import FrontendArgs

    FrontendArgs.add_cli_args(parser)
    parser.set_defaults(
        **{f"vllm_{field.name}": None for field in fields(FrontendArgs) if field.name not in skipped_args}
    )
    parser.add_argument = old_add_argument
    parser.add_argument_group = old_add_argument_group

    # PD disaggregation / multi-group config
    parser.add_argument(
        "--prefill-num-servers",
        type=int,
        default=None,
        help="Number of prefill servers for disaggregation.",
    )
    parser.add_argument(
        "--vllm-config",
        type=str,
        default=None,
        dest="vllm_config",
        help=(
            "Path to a YAML config for vLLM engine deployment. "
            "Defines server_groups with worker_type (regular/prefill/decode/placeholder), "
            "num_gpus per group, and optional per-group 'overrides' dict of "
            "AsyncEngineArgs / FrontendArgs field names that override the base --vllm-* CLI args. "
            "Placeholder groups reserve GPU slots without creating engines. "
            "Mutually exclusive with --prefill-num-servers and --rollout-external."
        ),
    )

    return parser


def validate_args(args):
    args.vllm_dp_size = args.vllm_data_parallel_size
    args.vllm_pp_size = args.vllm_pipeline_parallel_size

    if getattr(args, "vllm_router_ip", None):
        args.vllm_router_ip = _wrap_ipv6(args.vllm_router_ip)

    assert not (
        getattr(args, "prefill_num_servers", None) is not None and getattr(args, "rollout_external", False)
    ), "prefill_num_servers cannot be set with --rollout-external-engine-addrs."

    assert not (
        getattr(args, "vllm_config", None) is not None and getattr(args, "rollout_external", False)
    ), "vllm_config cannot be set with --rollout-external-engine-addrs."

    assert not (
        getattr(args, "vllm_config", None) is not None and getattr(args, "prefill_num_servers", None) is not None
    ), "vllm_config and prefill_num_servers are mutually exclusive. Use server_groups in the YAML config instead."


def vllm_parse_args():
    """
    Parse vLLM server arguments independently using a separate ArgumentParser.
    Uses parse_known_args() to only consume vLLM-related arguments from sys.argv,
    allowing the remaining arguments to be parsed by megatron separately.

    Returns:
        argparse.Namespace: Parsed vLLM arguments (all attributes prefixed with vllm_).
    """
    parser = FlexibleArgumentParser(add_help=False)
    add_vllm_arguments(parser)

    # Compute default vllm_tensor_parallel_size from CLI args.
    temp_parser = argparse.ArgumentParser(add_help=False)
    temp_parser.add_argument("--rollout-num-gpus-per-engine", type=int, default=1)
    temp_parser.add_argument("--vllm-pipeline-parallel-size", type=int, default=1)
    temp_parser.add_argument("--vllm-prefill-context-parallel-size", type=int, default=1)
    temp_parser.add_argument("--vllm-data-parallel-size", type=int, default=1)
    temp_args, _ = temp_parser.parse_known_args()
    pp_size = temp_args.vllm_pipeline_parallel_size
    pcp_size = temp_args.vllm_prefill_context_parallel_size
    dp_size = temp_args.vllm_data_parallel_size
    vllm_tp_size = temp_args.rollout_num_gpus_per_engine // (pp_size * pcp_size * dp_size)
    parser.set_defaults(vllm_tensor_parallel_size=vllm_tp_size)

    args, _ = parser.parse_known_args()
    return args
