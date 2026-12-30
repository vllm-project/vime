# Debugging

## Aligning Precision

During the development of vime, it is often necessary to check if the model's precision is correct. This can be verified in the following ways:

1.  **First Training Step**
    1.  Check if the generated `rollout` is coherent. If not, there are two possible reasons:
        * Parameters were not loaded correctly. You need to check the logs for a confirmation that Megatron successfully loaded the checkpoint (ckpt).
        * There was an error in updating the parameters. You can check if all parameters were converted and mapped correctly, or if the parameter names were converted according to the parallelization strategy (e.g., when `pp_size > 1`, check if the layer IDs for the parameters provided by the second stage are correct). A thorough method is to save all parameters in the `load_weights` implementation of the corresponding model in vLLM and verify that they are consistent with the loaded checkpoint.
        * If all parameters are updated correctly and the problem persists, it's possible that some special buffers in vLLM were released during the release process.
        * If you are testing with a pretrained model, you can switch to an instruct version of a model with the same architecture to see if this garbled output is specific to the pretrained model.

    2.  Check the printed rollout stats to see if `log_probs` and `ref_log_probs` are exactly equal (meaning KL divergence is 0 in the first step) and their values are small.
        * If they are not exactly equal, it is usually caused by certain non-deterministic kernels in the Transformer Engine, for example:
            * In some versions of Transformer Engine (TE), Megatron requires `--attention-backend flash` to enforce the use of Flash Attention, thereby avoiding numerical instability from the fused attention under Context Parallelism (CP).
        * If the values are large (e.g., > 1), there are generally two possibilities:
            * If the value is extremely large, there is likely a problem with the training configuration.
            * If the value is only slightly larger than the SFT loss, for example, if the log probability of an instruct model reaches 0.8, it might be because the data does not conform to the trained chat template or does not match the cold-start distribution.

    3.  When running one inference step per training step (`num_steps_per_rollout == 1`), check if the KL divergence is 0 and if the `grad_norm` is small.
        * This is basically due to some Megatron / TE related bugs, for example:
            * Mixture of Experts (MoE) requires enabling `--moe-permute-fusion`.

2.  **Second Training Step**
    1.  For integrated training and inference, check if the second step can be loaded correctly and whether it results in an Out of Memory (OOM) error.

## Separate Debugging for Training and Inference

vime supports debugging the training and inference parts separately, which allows for the following:

* When tuning/debugging the inference part, you can start the task with only a few GPUs.
* When tuning/debugging the training part, you can ensure the model input is fixed, removing the randomness of rollouts.

Specifically, vime currently provides the following parameters for separate debugging:

1.  `--debug-rollout-only`

    When enabled, vime will not load Megatron and will only initialize vLLM. You can use this method to debug the inference part.

2.  `--debug-train-only`

    When enabled, vime will not load vLLM and will only initialize Megatron. You can use this method to debug the training part.

3.  `--save-debug-rollout-data /your/saved/debug/data_{rollout_id}.pt`

    When enabled, the results of each rollout will be saved. This can be used in conjunction with `--debug-rollout-only`. Note that the data is saved using the format: `args.save_debug_rollout_data.format(rollout_id=rollout_id)`.

4.  `--load-debug-rollout-data /your/saved/debug/data_{rollout_id}.pt`

    When enabled, data will be loaded from `args.load_debug_rollout_data.format(rollout_id=rollout_id)`, and vLLM will not be initialized (automatically setting `debug_train_only=True`). This method allows you to fix the input for the training part to tune it, for example, by switching between different parallelization strategies.

5.  `--save-debug-train-data /your/saved/debug/train_{rollout_id}.pt`

    Saves one train-side file per rollout. Only the last Pipeline Parallel stage and Tensor Parallel rank 0 participate. They restore response-token fields such as `log_probs`, `ref_log_probs`, `values`, `advantages`, `returns`, `kl`, and `entropy` across Context Parallel ranks. Context Parallel rank 0 moves each restored tensor to CPU immediately, so complete tensors do not accumulate on the GPU, and then gathers the distinct Data Parallel shards to one writer.

    The version-2 payload mirrors the rollout debug dump: a top-level `samples` list holds one dict per training sample (`sample_index`, `data_parallel_rank`, and its per-sample fields such as `tokens`, `log_probs`, `advantages`), sorted by `sample_index` so it lines up one-to-one with the rollout dump's `samples` (join on `sample_index` ↔ the rollout side's `index`). A parallel `dp_shards` key preserves the DP/micro-batch layout — each entry records `rank`, `data_parallel_rank`, that shard's `sample_indices`, and the DP-local schedule (`micro_batch_indices`, `num_microbatches`, `global_batch_sizes`) — without duplicating any per-sample tensor. Whole-batch fields such as `raw_reward` are stored once at the top level. If any sample lacks a `sample_index` (custom rollouts that build fresh `Sample` objects leave it `None`), the samples stay in DP-gather order and a warning is logged. With or without CP, response-token fields use the same full-response format. In configs that skip the separate actor log-prob recompute (`can_reuse_log_probs_in_loss` or `--use-rollout-logprobs`), the actor `log_probs` are snapshotted from the training forward itself (keyed by rollout position, at no extra forward), so the dump still carries them.

## Replay a fixed decode sequence

Add `metadata.trace_replay` to a text row in the rollout JSONL file. Use the exact input and output token IDs recorded with the model and tokenizer. The default rollout sends the recorded input IDs directly to vLLM.

```json
{"prompt":"Original prompt","metadata":{"trace_replay":{"prompt_token_ids":[151644,8948,198],"decode_token_ids":[444,2210,13]}}}
```

Start Vime with `--vllm-enable-trace-replay`, `--prompt-data /path/to/replay.jsonl` and `--input-key prompt`. The default metadata key is `metadata`. The rollout response budget must cover the complete output sequence and the engine context must fit the input and output together. For Vime-managed engines, you can also set `enable_trace_replay: true` in the target group’s `overrides` under `--vllm-config`. For an external engine, enable Model Runner V2 and start vLLM with `--enable-trace-replay` and the `/inference/v1/generate` endpoint enabled.

The default non-streaming rollout checks the returned token IDs and logprobs before appending them to the sample. A completed replay may have `finish_reason="length"`, which Vime records as `TRUNCATED`. A replay can therefore count toward the truncation ratio even when every recorded token was returned. Prompt-length filtering uses the recorded prompt token IDs for replay samples. Rows without replay metadata use ordinary generation.

Use complete text requests with partial rollout, score centering and speculative decoding disabled. To compare raw model probabilities, set `logprobs_mode: raw_logprobs` in the engine group's `overrides` in [vLLM Config](../advanced/vllm-config.md). For a run focused on inference diagnostics, use `--debug-rollout-only` with `--save-debug-rollout-data` to inspect the resulting tokens and scores.

### Stream replay output

Set `--custom-generate-function-path vime.rollout.vllm_streaming_rollout.generate_streaming` to receive replay results over SSE. Send the complete `prompt_token_ids` and `decode_token_ids` in one request. Vime checks the tokens and logprobs as each output chunk arrives and saves the sample after the replay completes.

Streaming replay does not retry automatically. An HTTP error or interrupted connection fails the request. Use the default non-streaming rollout if you need automatic retries for transient errors.

## INT4 / Compressed-Tensors Quantization Checkpoint Issues

When using INT4-quantized models (e.g., `compressed-tensors` with `W4A16`), the checkpoint's `config.json` contains a `quantization_config.ignore` list that specifies which parameters should **not** be quantized. During online weight updates (Megatron → vLLM), vime also reads this ignore list to decide which parameters to INT4-quantize. An incorrect ignore list can cause silent errors:

1. **MoE router weights (`mlp.gate.weight`) become all zeros**

   The MoE router weight (`mlp.gate.weight`, shape `[num_experts, hidden_size]`) is a plain 2D weight tensor, but it is **not** a Linear layer weight. If it is not in the ignore list, the online quantizer will INT4-quantize it into `weight_packed`, `weight_scale`, `weight_zero_point`, etc. However, vLLM does not expect quantized names for the router, so these parameters are silently skipped during `load_weights`, resulting in all-zero gate weights.

   **Fix**: Ensure `config.json` contains `"re:.*mlp\\.gate\\..*"` in the ignore list.

2. **Other non-Linear 2D weights**

   Similar issues can occur with any 2D `.weight` tensor that is not a true Linear layer, such as `model.embed_tokens.weight`. Always verify the ignore list covers all non-Linear weights.

   **Recommended ignore patterns** (for GLM-style MoE models):
   ```json
   "ignore": [
     "lm_head",
     "model.embed_tokens.weight",
     "re:.*self_attn.*",
     "re:.*mlp\\.shared_experts.*",
     "re:.*mlp\\.gate_up_proj.*",
     "re:.*mlp\\.gate_proj.*",
     "re:.*mlp\\.up_proj.*",
     "re:.*mlp\\.down_proj.*",
     "re:.*eh_proj.*",
     "re:.*mlp\\.gate\\..*"
   ]
   ```

3. **Missing safetensors shards**

   Conversion tools may occasionally produce an incomplete checkpoint (e.g., a missing `model-00010-of-00093.safetensors`). After conversion, always verify:
   - The number of `.safetensors` files matches the expected count.
   - The `model.safetensors.index.json` contains entries for every layer.
   - Spot-check that critical layers (e.g., the first MoE layer) have the expected number of keys.

4. **How to diagnose**

   - Use `--check-weight-update-equal` to verify that weights after a Megatron → vLLM sync match the expected values. The checker deliberately zeroes parameters before the first full sync. If a parameter that was nonzero in the baseline is still zero after the sync, use the reported endpoint, rank and parameter name to check the weight mapping, checkpoint shards and quantization layout.
   - Use `--debug-rollout-only` with a small number of GPUs to quickly test whether vLLM can generate coherent text from the quantized checkpoint alone.

## Check the initial weight update

Add `--check-weight-update-equal` to the training launch to check the first weight sync into newly created serving engines. Initialize training and inference from the same logical checkpoint. Each updatable engine is paused, its target-model parameter SHA-256 digests are saved, and its parameters are zeroed through vLLM's `/weight_checker`. After the first complete weight update, every engine is compared against its own baseline before rollout resumes.

The serving worker hashes the parameter bytes using vLLM’s checksum utility. VIME validates rank coverage and saves each engine’s baseline. After the update, VIME sends that baseline to the same engine for comparison through vLLM’s `/weight_checker` endpoint. Errors include the engine endpoint and keys of the form `dp0:pp0:pcp0:tp0:<tensor_name>`. The checker covers the first model selected for weight updates. Frozen reference and reward models retain their weights. A parameter that is already all zero in the baseline can still match if the update omits it, because reset leaves its bytes unchanged.

Use the CUDA environment from `docker/Dockerfile` or follow the [Ascend NPU setup guide](../platform_support/npu_tutorial.md). Use a serving backend that supports the native `/weight_checker` `checksum`, `reset`, and `compare` actions. For external engines, set `VLLM_SERVER_DEV_MODE=1` and pass `--enable-scale-out`. Keep the same workers running throughout the check. Reloading the initial checkpoint after reset can mask an incomplete update.

Run `VIME_ACCELERATOR=cuda python tests/test_qwen3_moe_weight_checker.py` on three CUDA GPUs, or set `VIME_ACCELERATOR=npu` for Ascend. The shared test runs the worker protocol check and uses two Megatron EP ranks and one rollout device. It covers the first weight update and one training step with the checker enabled and with default startup. It also changes one serving checkpoint weight to verify that a mismatch is reported before generation or training starts.

For the full 48-layer Qwen3-30B-A3B test, set `VIME_TEST_WEIGHT_CHECKER_MODEL` to a local unquantized checkpoint directory and run `python -m pytest -s tests/test_qwen3_moe_weight_checker.py::test_full_layer_first_weight_update` with the same accelerator setting. This test uses eight devices, four for Megatron training and four for a single vLLM rollout engine. It checks rank coverage, successful weight verification, and the first training step.

Use `--weight-checker-timeout 1800` for a longer per-phase and HTTP timeout on large models. The default is 300 seconds. The phase wait includes Ray scheduling and result delivery, so a request using the full HTTP budget may exceed the phase deadline. A comparison mismatch, invalid response, missing rank, changed engine, or timeout fails startup and keeps rollout admission paused. A timed-out remote operation can still be running, so recovery must establish a stable serving state and install complete weights before generation resumes.

Retained serving attachments and debug-only modes log a skipped check. To repeat a failed check, recreate serving from the intended checkpoint and start a fresh training attachment to run the initial sync again. A retained engine may contain weights from a different training boundary than the restored trainer. A fresh startup that loads different training and inference checkpoints reports their parameter differences.

On the first weight update with rollout offload enabled, Vime waits for the KV cache to be restored before explicitly resuming generation and restoring the rollout producer’s previous admission state. When the checker runs, each endpoint must pass comparison before KV restoration. When the check is disabled or skipped, KV restoration follows the weight update directly. This startup order also applies to release-train with a full checkpoint published on disk. If weights-only wake-up unexpectedly resumes generation, the checker pauses the engine again and reports the scheduling change. Backend sleep/wake behavior therefore needs coverage in the deployment's integration tests.

The checked tensors and supported quantization/offload layouts follow the paired vLLM version. The target-model parameter scope and upstream limitations are described in the [vLLM Weight Checker documentation](https://github.com/vllm-project/vllm/blob/544f182d9f0c9bfe8bd7645525951d5e3692a542/docs/training/weight_checker.md).

## Debug vllm illegal memory access (IMA)

When running large scale RL, we will occationally meet the IMA in vLLM, there are some debug suggestions based on our experience:

1. Enable `CUDA_LAUNCH_BLOCKING=1`

2. Enable or disable speculative decoding and cuda graph to see if anything changed

   IMA always appears in the padding in cuda graph replay, or the difference between draft model and main model. We can minimize the scope by tuning them.

3. Turn off deepep

   If you are using deepep during training or inference, you can try turn it off.

4. Try CUDA Core Dump to find the error kernel

   We recommend reading the blog from the vLLM team: [CUDA Core Dump: An Effective Tool to Debug Memory Access Issues and Beyond](https://blog.vllm.ai/2025/08/11/cuda-debugging.html)

## Step-by-Step Debugging with Ray Distributed Debugger

Ray provides a [distributed debugger](https://docs.ray.io/en/latest/ray-observability/ray-distributed-debugger.html) based on debugpy that lets you set breakpoints in the driver process and step through code interactively.

1. Install debugpy:

   ```bash
   pip install debugpy==1.8.0
   ```

2. Enable `RAY_DEBUG_POSTMORTEM` in your launch script:

   ```bash
   export RAY_DEBUG_POSTMORTEM=1

   RUNTIME_ENV_JSON="{
     \"env_vars\": {
       ...
       \"RAY_DEBUG_POSTMORTEM\": \"${RAY_DEBUG_POSTMORTEM:-0}\"
     }
   }"

   ray job submit --address="http://127.0.0.1:8265" \
      --runtime-env-json="${RUNTIME_ENV_JSON}" \
      -- python3 train.py [args...]
   ```

3. Add `ray.init()` before `breakpoint()` in `train.py`:

   ```python
   if __name__ == "__main__":
       ray.init()
       breakpoint()
       args = parse_args()
       train(args)
   ```

   `ray.init()` is required because the distributed debugger depends on `core_worker`, which is only available after Ray initialization. Without it, `breakpoint()` raises `AttributeError: 'Worker' object has no attribute 'core_worker'`.

4. Connect via VS Code:

   Install the [Ray Distributed Debugger](https://marketplace.visualstudio.com/items?itemName=ray-project.ray-distributed-debugger) extension in VS Code. Run your launch script to submit the job. Once the job hits `breakpoint()`, open the Ray Dashboard panel in VS Code and click the active breakpoint to attach the debugger. You can then step through code, inspect variables, and set additional breakpoints directly in the editor.

> **Note**: Remove `ray.init()` and `breakpoint()` after debugging. An explicit `ray.init()` without arguments may cause issues in multi-node training where Ray injects specific namespace and runtime environment configurations via `ray job submit`.
