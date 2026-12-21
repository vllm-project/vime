"""CLI options for online external Draft training."""

import argparse


def add_external_draft_training_arguments(parser):
    """Add online external speculative Draft training arguments."""
    group = parser.add_argument_group("external draft training")
    group.add_argument(
        "--enable-external-draft-training",
        action="store_true",
        default=False,
        help="Train an external EAGLE3 or Qwen DSpark speculative Draft model during RL.",
    )
    group.add_argument("--draft-algorithm", choices=["eagle3", "dspark"], default="eagle3")
    group.add_argument("--draft-model-path", type=str, default=None)
    group.add_argument(
        "--draft-target-embedding-path",
        type=str,
        default=None,
        help="Target HF checkpoint used to initialize Draft embeddings; defaults to --hf-checkpoint.",
    )
    group.add_argument(
        "--draft-target-embedding-key",
        type=str,
        default="model.embed_tokens.weight",
    )
    group.add_argument(
        "--draft-model-factory-path",
        type=str,
        default=None,
        help=(
            "Optional import path to a Draft model factory. The callable receives "
            "(args, device) and must return a compatible trainable Draft module. "
            "Qwen DSpark uses VIME's Speculators factory by default."
        ),
    )
    group.add_argument(
        "--draft-feature-layer-ids",
        type=str,
        default=None,
        help="Ordered vLLM aux IDs (CSV or JSON). ID 0 is decoder input, " "k is the output of block k - 1.",
    )
    group.add_argument("--draft-collect-interval", type=int, default=1)
    group.add_argument("--draft-collection-sample-rate", type=float, default=1.0)
    group.add_argument("--draft-max-samples-per-rollout-per-dp", type=int, default=16)
    group.add_argument("--draft-max-tokens-per-rollout-per-dp", type=int, default=16384)
    group.add_argument(
        "--draft-hidden-window-mode",
        choices=["front", "random"],
        default="front",
    )
    group.add_argument("--draft-hidden-window-tokens", type=int, default=512)
    group.add_argument("--draft-train-interval", type=int, default=1)
    group.add_argument("--draft-train-steps-per-trigger", type=int, default=10)
    group.add_argument("--draft-batch-size-per-gpu", type=int, default=4)
    group.add_argument("--draft-learning-rate", type=float, default=1e-5)
    group.add_argument("--draft-weight-decay", type=float, default=0.0)
    group.add_argument(
        "--draft-lr-scheduler-type",
        choices=["constant", "cosine"],
        default="constant",
    )
    group.add_argument("--draft-lr-warmup-steps", type=int, default=0)
    group.add_argument(
        "--draft-lr-total-steps",
        type=int,
        default=0,
        help="Total Draft optimizer steps for cosine decay; 0 derives it from the rollout schedule.",
    )
    group.add_argument("--draft-max-grad-norm", type=float, default=1.0)
    group.add_argument("--draft-temporal-decay", type=float, default=0.8)
    group.add_argument("--draft-ttt-length", type=int, default=1)
    group.add_argument("--draft-eagle3-loss-fn", type=str, default="kl_div")
    group.add_argument(
        "--draft-dspark-block-size",
        type=int,
        default=None,
        help="DSpark block size; inferred from the checkpoint config when omitted.",
    )
    group.add_argument("--draft-dspark-max-anchors", type=int, default=64)
    group.add_argument("--draft-dspark-loss-fn", type=str, default='{"ce": 0.1, "tv": 0.9}')
    group.add_argument("--draft-dspark-decay-gamma", type=float, default=4.0)
    group.add_argument("--draft-dspark-confidence-head-alpha", type=float, default=1.0)
    group.add_argument(
        "--draft-dspark-per-position-loss-weight",
        choices=["fixed-exp-decay", "dpace"],
        default="fixed-exp-decay",
    )
    group.add_argument("--draft-dspark-dpace-alpha", type=float, default=0.5)
    group.add_argument("--draft-publish-interval", type=int, default=1)
    group.add_argument(
        "--draft-publish-dtype",
        choices=["bf16", "fp16", "fp32"],
        default="bf16",
    )
    group.add_argument(
        "--draft-checkpoint-path",
        type=str,
        default=None,
        help=(
            "Directory holding the external Draft checkpoints (draft_round_XXXXX.pt and "
            "draft_latest.pt). A fresh training start restores draft_latest.pt when the "
            "directory already has one; use a new directory to start the Draft from its "
            "initial weights."
        ),
    )
    group.add_argument("--draft-save-interval", type=int, default=None)
    group.add_argument(
        "--draft-allow-missing-checkpoint",
        action="store_true",
        default=False,
        help=(
            "Allow the external Draft to start from its initial weights when the Actor "
            "resumes at a round whose Draft checkpoint is missing under "
            "--draft-checkpoint-path. Without this flag a missing Draft checkpoint is an "
            "error. With it the Draft never loads another round's checkpoint."
        ),
    )
    group.add_argument(
        "--draft-save-hf",
        type=str,
        default=None,
        help=(
            "Path template used to export a trained DSpark model in HuggingFace/Speculators format "
            "with Draft checkpoint saves and at the final rollout. Supports {rollout_id} formatting "
            "and must not resolve to "
            "--draft-model-path. With vLLM method=dspark, this option also enables the external "
            "Draft training replica and infers --draft-model-path from the speculative model."
        ),
    )
    group.add_argument("--draft-queue-max-samples", type=int, default=2048)
    group.add_argument("--draft-vocab-mapping-path", type=str, default=None)
    group.add_argument("--draft-random-seed", type=int, default=1234)
    group.add_argument(
        "--draft-freeze-embeddings",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser
