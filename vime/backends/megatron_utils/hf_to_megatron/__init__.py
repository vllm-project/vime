from pathlib import Path

from vime.utils.model_config import load_hf_config

from .common import load_model_hf_weights
from .deepseek import deepseek_hf_tensor
from .glm import glm4_hf_tensor, glm4_moe_hf_tensor
from .glm5_next import glm5_next_hf_tensor
from .nemotron_h import nemotron_h_hf_tensor
from .nemotron_h_vl import nemotron_h_vl_hf_tensor
from .qwen import mimo_hf_tensor, minimax_m2_hf_tensor, qwen_hf_tensor, qwen_moe_hf_tensor
from .qwen3_5 import qwen3_5_hf_tensor
from .qwen3_8_next import qwen3_8_next_hf_tensor
from .qwen3_next import qwen3_next_hf_tensor
from .qwen3_omni import qwen3_omni_hf_tensor
from .qwen3_vl import qwen3_vl_hf_tensor

_LOADERS = {
    "glm5_next": glm5_next_hf_tensor,
    "deepseek_v3": deepseek_hf_tensor,
    "deepseek_v32": deepseek_hf_tensor,
    "glm4": glm4_hf_tensor,
    "glm4_moe": glm4_moe_hf_tensor,
    "glm4_moe_lite": deepseek_hf_tensor,
    "glm_moe_dsa": deepseek_hf_tensor,
    "kimi_k2": deepseek_hf_tensor,
    "llama": qwen_hf_tensor,
    "mimo": mimo_hf_tensor,
    "minimax_m2": minimax_m2_hf_tensor,
    "nemotron_h": nemotron_h_hf_tensor,
    "nemotron_h_omni": nemotron_h_vl_hf_tensor,
    "qwen2": qwen_hf_tensor,
    "qwen2_moe": qwen_moe_hf_tensor,
    "qwen3": qwen_hf_tensor,
    "qwen3_5": qwen3_5_hf_tensor,
    "qwen3_5_moe": qwen3_5_hf_tensor,
    "qwen4_exp": qwen3_8_next_hf_tensor,
    "qwen3_moe": qwen_moe_hf_tensor,
    "qwen3_next": qwen3_next_hf_tensor,
    "qwen3_omni_moe": qwen3_omni_hf_tensor,
    "qwen3_vl": qwen3_vl_hf_tensor,
}

# Source HF weight key prefixes that the Megatron spec does not build; they are
# copied verbatim from the source checkpoint into the saved one. Keys are the
# top-level model_type of the HF config; matched with str.startswith.
_PASSTHROUGH_PREFIXES: dict[str, tuple[str, ...]] = {
    "qwen3_5": ("model.visual.", "mtp."),
    "qwen3_5_moe": ("model.visual.", "mtp."),
    "qwen4_exp": ("model.visual.", "mtp."),
}


def _get_passthrough_prefixes(config) -> tuple[str, ...]:
    """Return the source HF weight key prefixes the spec does not build.

    Also appends one ``model.language_model.layers.{id-1}.ple.ple_embedding.``
    prefix per ``ple_layer_ids`` entry (1-based, text_config or top level): the
    PLE n-gram table is a frozen non-state_dict asset whose hosting layer id
    changes across trimmed checkpoints, so it is derived from the config.
    """
    prefixes = list(_PASSTHROUGH_PREFIXES.get(config.model_type, ()))
    text = getattr(config, "text_config", config)
    for layer_id in getattr(text, "ple_layer_ids", None) or []:
        prefixes.append(f"model.language_model.layers.{layer_id - 1}.ple.ple_embedding.")
    return tuple(prefixes)


def supports_hf_weight_loading(path: str | Path) -> bool:
    config = load_hf_config(path, trust_remote_code=True)
    return config.model_type in _LOADERS


def load_hf_weights(args, model, path: str | Path) -> None:
    config = load_hf_config(path, trust_remote_code=True)
    try:
        get_hf_tensor = _LOADERS[config.model_type]
    except KeyError as exc:
        raise ValueError(f"Unsupported HuggingFace model type: {config.model_type}") from exc
    load_model_hf_weights(args, model, path, config, get_hf_tensor)
