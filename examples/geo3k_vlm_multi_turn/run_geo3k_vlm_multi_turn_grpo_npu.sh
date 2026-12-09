#!/bin/bash

# Multi-turn Qwen3-VL GRPO on Geo3K for Ascend NPU. Run from the repository root.
set -eo pipefail

export VIME_SCRIPT_DATASET_NAME=${VIME_SCRIPT_DATASET_NAME:-VeraIsHere/geo3k_imgurl_processed}
# Preserve the message list: rollout.py calls vLLM render once, then appends tokens.
export VIME_SCRIPT_APPLY_CHAT_TEMPLATE=0

# Apply each engine's device selection before Python imports the NPU runtime.
bash examples/geo3k_vlm/run_geo3k_vlm_npu.sh \
   --vllm-python-executable "$(command -v python3)" \
   --no-vllm-mm-device-do-normalize \
   --custom-generate-function-path examples.geo3k_vlm_multi_turn.rollout.generate \
   --custom-config-path examples/geo3k_vlm_multi_turn/geo3k_vlm_multi_turn_config.yaml \
   --router-policy consistent_hash \
   --vllm-generation-config vllm \
   --rollout-batch-size 32 \
   --global-batch-size 256 \
   "$@"
