# Qwen3.8-27B GRPO on Ascend

## Prepare the model and dataset

Use the Vime Ascend A3 image and expose 16 NPU devices. Initialize CANN and
ATB as described in the [NPU setup guide](../get_started/NPU.md#environment-setup).

From the Vime checkout, download the model and dataset and start training.

```bash
export DATA_ROOT=/root
hf download Qwen/Qwen3.8-27B --local-dir "${DATA_ROOT}/models/Qwen3.8-27B"
hf download --repo-type dataset zhuzilin/dapo-math-17k \
  --local-dir "${DATA_ROOT}/datasets/dapo-math-17k"
bash scripts/run-qwen3.8-27B-npu.sh
```

The launcher uses 8 NPUs for Megatron training and another 8 NPUs for two
vLLM rollout engines. Training uses TP4, PP2, sequence parallelism, and CP1.
It reuses the Qwen3.5-27B model spec and enables the fused Gated DeltaNet (GDN)
path with `--qwen-gdn-implementation fused_tp --qwen-gdn-backend fla_npu`.
The vLLM V2 engines receive the updated weights over HCCL between rounds.

## Run with 2K input and 8K output limits

| Setting | Default |
| --- | --- |
| Prompt limit after chat templating | 2,048 tokens |
| Response limit | 8,192 tokens |
| Training and serving context limit | 10,240 tokens |
| GRPO rounds | 100 |
| Prompts and responses per round | 32 prompts, 8 responses per prompt |
| Checkpoint interval | 25 rounds |

Set `ROLLOUT_MAX_PROMPT_LEN` and `ROLLOUT_MAX_RESPONSE_LEN` to change the
two limits. Their sum sets the Megatron sequence length and the vLLM context
limit. Set `MODEL_DIR`, `DATASET_DIR`, `CHECKPOINT_DIR`, `LOG_FILE`, or
`NUM_ROLLOUT` to override the paths or the run length. By default, the launcher
saves the model and optimizer under `${DATA_ROOT}/checkpoints/Qwen3.8-27B`
and writes the training log to `${DATA_ROOT}/vime_qwen38_27b_npu.log`.

For a short performance run, use a separate log and set `CHECKPOINT_DIR` to an
empty string to disable checkpoint saves.

```bash
CHECKPOINT_DIR="" NUM_ROLLOUT=5 LOG_FILE="${DATA_ROOT}/qwen38_27b_2k8k.log" \
  bash scripts/run-qwen3.8-27B-npu.sh
grep -E 'perf [0-9]+: ' "${DATA_ROOT}/qwen38_27b_2k8k.log"
```

Use `perf/rollout_time` for rollout wall time in seconds and
`perf/tokens_per_gpu_per_sec` for generated tokens per second per rollout NPU.
Record `rollout/response_len/mean` and `rollout/response_len/max` with the
throughput since responses can end before they reach the token limit.

The launcher starts a dedicated Ray head and keeps it available for inspection
after the job. For concurrent jobs, choose a free `RAY_PORT_BASE` and unused
`HCCL_HOST_SOCKET_PORT_RANGE` and `HCCL_NPU_SOCKET_PORT_RANGE` values. Ray uses
ports from `RAY_PORT_BASE` through `RAY_PORT_BASE + 1099`.

## Run the NPU smoke test

Run the same launcher with two short GRPO rounds. The test checks the initial
HCCL weight transfer against the serving weights, then exercises training and
generation in the next round after the update.

```bash
python tests/test_qwen3.8_27B_npu.py
```

The test uses 16 A3 NPUs and downloads its inputs under `HF_HOME` (default
`/root`). In Buildkite, select `smk` at the NPU gate.
