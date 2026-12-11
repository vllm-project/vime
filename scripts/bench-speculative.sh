#!/bin/bash
# PR 7: unified benchmark runner for the speculative-decoding matrix.
#
# Usage:
#   bash scripts/bench-speculative.sh <case> [extra args...]
#
#   case = baseline | eagle3_fixed | eagle3_online | dspark_fixed | dspark_online | mtp
#
# Every case runs the same model, dataset, seed and token budget, and writes a
# JSON summary next to the log so GPU/NPU runs can be compared directly.  The
# script never assumes a device: pick it with --accelerator (or VIME_ACCELERATOR)
# and the matching backend is selected by the accelerator registry.
#
# Requires: MODEL_DIR, DATA_PATH, DRAFT_CKPT (for the *_fixed/_online cases).
set -euo pipefail

CASE=${1:-baseline}
shift || true

MODEL_DIR=${MODEL_DIR:?set MODEL_DIR to the HF policy checkpoint}
DATA_PATH=${DATA_PATH:?set DATA_PATH to a jsonl prompt dataset}
DRAFT_CKPT=${DRAFT_CKPT:-}
OUT_DIR=${OUT_DIR:-./bench_out}
SEED=${SEED:-1234}
NUM_ROLLOUT=${NUM_ROLLOUT:-30}
ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-32}
N_SAMPLES_PER_PROMPT=${N_SAMPLES_PER_PROMPT:-8}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-256}
MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-8192}
ACCELERATOR=${VIME_ACCELERATOR:-auto}

mkdir -p "$OUT_DIR"
STAMP=$(date +%Y%m%d_%H%M%S)
TAG="${CASE}_${ACCELERATOR}_${STAMP}"
LOG="$OUT_DIR/$TAG.log"
JSON="$OUT_DIR/$TAG.json"

# ------------------------------------------------------------------ case table
SPEC_ARGS=()
DRAFT_ARGS=()

case "$CASE" in
  baseline)
    ;;
  mtp)
    SPEC_ARGS=(--vllm-speculative-config '{"method":"mtp","num_speculative_tokens":3}')
    ;;
  eagle3_fixed)
    : "${DRAFT_CKPT:?DRAFT_CKPT is required for $CASE}"
    SPEC_ARGS=(--vllm-speculative-config "{\"method\":\"eagle3\",\"model\":\"$DRAFT_CKPT\",\"num_speculative_tokens\":5}")
    ;;
  eagle3_online)
    : "${DRAFT_CKPT:?DRAFT_CKPT is required for $CASE}"
    SPEC_ARGS=(--vllm-speculative-config "{\"method\":\"eagle3\",\"model\":\"$DRAFT_CKPT\",\"num_speculative_tokens\":5}")
    DRAFT_ARGS=(
      --enable-external-draft-training
      --draft-algorithm eagle3
      --draft-collect-interval 1
      --draft-train-interval 1
      --draft-train-steps-per-trigger 1
    )
    ;;
  dspark_fixed)
    : "${DRAFT_CKPT:?DRAFT_CKPT is required for $CASE}"
    SPEC_ARGS=(--vllm-speculative-config "{\"method\":\"dspark\",\"model\":\"$DRAFT_CKPT\",\"num_speculative_tokens\":7}")
    ;;
  dspark_online)
    : "${DRAFT_CKPT:?DRAFT_CKPT is required for $CASE}"
    SPEC_ARGS=(--vllm-speculative-config "{\"method\":\"dspark\",\"model\":\"$DRAFT_CKPT\",\"num_speculative_tokens\":7}")
    DRAFT_ARGS=(
      --enable-external-draft-training
      --draft-algorithm dspark
      --draft-collect-interval 1
      --draft-train-interval 1
      --draft-train-steps-per-trigger 1
      --dspark-block-size 7
      --dspark-num-draft-layers 5
    )
    ;;
  *)
    echo "unknown case: $CASE"
    echo "choose from: baseline mtp eagle3_fixed eagle3_online dspark_fixed dspark_online"
    exit 2
    ;;
esac

echo "== case=$CASE accelerator=$ACCELERATOR seed=$SEED =="
echo "== log: $LOG =="

# ------------------------------------------------------------------- run
set +e
VIME_ACCELERATOR="$ACCELERATOR" python -m train \
  --train-backend megatron \
  --hf-checkpoint "$MODEL_DIR" \
  --prompt-data "$DATA_PATH" \
  --input-key prompt \
  --label-key label \
  --apply-chat-template \
  --rollout-shuffle \
  --num-rollout "$NUM_ROLLOUT" \
  --rollout-batch-size "$ROLLOUT_BATCH_SIZE" \
  --n-samples-per-prompt "$N_SAMPLES_PER_PROMPT" \
  --global-batch-size "$GLOBAL_BATCH_SIZE" \
  --use-dynamic-batch-size \
  --max-tokens-per-gpu "$MAX_TOKENS_PER_GPU" \
  --seed "$SEED" \
  "${SPEC_ARGS[@]}" \
  "${DRAFT_ARGS[@]}" \
  "$@" 2>&1 | tee "$LOG"
RC=${PIPESTATUS[0]}
set -e

# ---------------------------------------------- extract the comparison fields
python - "$LOG" "$JSON" "$CASE" "$ACCELERATOR" <<'PY'
import json
import re
import sys

log_path, out_path, case, accel = sys.argv[1:5]

# keys the sprint compares across devices
KEYS = [
    "perf/rollout_time", "perf/actor_train_time", "perf/step_time",
    "perf/actor_train_tok_per_s", "perf/peak_allocated_gib",
    "perf/weight_update_time",
    "rollout/spec_accept_rate", "rollout/spec_accept_length",
    "rollout/tokens_per_second",
    "draft/train_time", "draft/version", "draft/loss",
]

def last_values(text):
    found = {}
    for key in KEYS:
        pat = re.escape(key) + r"'?[:=]\s*([-+0-9.eE]+)"
        hits = re.findall(pat, text)
        if hits:
            try:
                found[key] = float(hits[-1])
            except ValueError:
                pass
    # the metrics are also dumped inside a single dict per step; grab the last one
    for m in re.finditer(r"perf \d+: (\{[^\n]*\})", text):
        try:
            d = eval(m.group(1), {"__builtins__": {}})  # noqa: S307 - log content only
        except Exception:
            continue
        for k, v in d.items():
            if isinstance(v, (int, float)):
                found[k] = float(v)
    return found

text = open(log_path, errors="ignore").read()
values = last_values(text)

summary = {
    "case": case,
    "accelerator": accel,
    "metrics": values,
}
if "perf/step_time" in values and values["perf/step_time"] > 0:
    summary["baseline_ratio_computed_externally"] = True

with open(out_path, "w") as fh:
    json.dump(summary, fh, indent=2, sort_keys=True)

print()
print(f"== summary -> {out_path} ==")
for k in sorted(values):
    print(f"  {k:36s} {values[k]:.6g}")
if not values:
    print("  (no metrics found in the log - check that the run reached the perf log line)")
PY

exit "$RC"
