"""PLE n-gram context hooks (input token ids never reach a transformer layer).

In vime the spec function returns a model provider closure (the VLM-provider
pattern in ``vime.backends.megatron_utils.model_provider``), and that closure
installs these hooks on the built ``GPTModel``.
"""

import logging

from megatron.core.models.gpt import GPTModel

from .ops.ple import Qwen38NextFrozenNGramEmbedding, build_ngram_contexts_packed, clear_ple_batch, publish_ple_batch

logger = logging.getLogger(__name__)


def _find_ple_embedding(model):
    for _, module in model.named_modules():
        if isinstance(module, Qwen38NextFrozenNGramEmbedding):
            return module
    return None


def _install_ple_context_hooks(model: GPTModel) -> None:
    ple_embedding = _find_ple_embedding(model)
    if ple_embedding is None:
        return

    def pre_hook(_module, args, kwargs):
        input_ids = kwargs.get("input_ids")
        if input_ids is None and args:
            input_ids = args[0]
        if input_ids is None:
            return
        packed = kwargs.get("packed_seq_params")
        cu_seqlens = (
            getattr(packed, "cu_seqlens_q", None) if packed is not None else None
        )  # config-access-exempt: packed-sequence implementations may omit cumulative lengths
        flat = input_ids.reshape(-1)
        contexts = build_ngram_contexts_packed(flat, cu_seqlens, ple_embedding.ngram_size, ple_embedding.eos_token_id)
        ngram_ids = ple_embedding.compute_ngram_ids(contexts)
        publish_ple_batch(ngram_ids, cu_seqlens)

    def post_hook(_module, _args, _output):
        clear_ple_batch()

    model.register_forward_pre_hook(pre_hook, with_kwargs=True)
    model.register_forward_hook(post_hook)
    logger.info("PLE n-gram context hooks installed on the stage hosting the PLE layer")
