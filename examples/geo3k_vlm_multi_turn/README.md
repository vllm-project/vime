# VLM Multi-Turn (geo3k dataset)
Training VLM on [geo3k dataset](https://huggingface.co/datasets/hiyouga/geometry3k) with multi-turn reasoning with interactive environment feedback, using GRPO. For the dataset, we used the [processed version](https://huggingface.co/datasets/VeraIsHere/geo3k_imgurl_processed).

For NVIDIA GPUs, please make sure the cudnn version in the environment is 9.16.0.29 to prevent severe performance regression in conv3d in torch 2.9 mentioned in https://github.com/pytorch/pytorch/issues/168167. Otherwise, you can reinstall cudnn with:
```bash
pip install nvidia-cudnn-cu12==9.16.0.29
```

The multi-turn rollout is implemented through a [custom generate function](rollout.py), overriding the original generate function.

In terms of the environment interaction, this example initializes a [custom interactive environment](env_geo3k.py) with the APIs below.
<details>
<summary>Environment API (geo3k)</summary>

- `build_env(sample: Sample | None = None, args: Any | None = None, **_) -> Geo3kEnv`: constructs the env.
- `reset() -> tuple[dict, dict]`: clears internal state.
- `step(response_text: str) -> tuple[dict, bool, dict]`: parses the actor's response text and update the state. Return new observation, a flag that marks whether the task is done, and step_info.
- `format_observation(observation: dict) -> dict`: converts an env observation into a chat message.
</details><br>


The reward model is the default math RM. 

![VLM multi-turn geo3k reward](vlm-multiturn-rewardscore.png)

## Reproduce
```bash
# 1) Set environment variable
export WANDB_API_KEY=...
export VIME_SCRIPT_NUM_GPUS=8

# 2) Download the dataset
hf download --repo-type dataset VeraIsHere/geo3k_imgurl_processed --local-dir /root/datasets/geo3k_imgurl_processed

# 3) Run the script:
cd /root/vime
python examples/geo3k_vlm_multi_turn/run_geo3k_vlm_multi_turn.py
```

### Ascend NPU

See [NPU setup](https://github.com/vllm-project/vime/blob/main/docs/en/platform_support/npu_tutorial.md). Default: Qwen3-VL-8B-Instruct on 8 NPUs.

Run from the repository root:

```bash
bash examples/geo3k_vlm_multi_turn/run_geo3k_vlm_multi_turn_grpo_npu.sh
```

Set `MODEL_ROOT` and `DATASET_PATH` for local downloads.

Short run:

```bash
VIME_SCRIPT_NUM_ROLLOUT=2 bash examples/geo3k_vlm_multi_turn/run_geo3k_vlm_multi_turn_grpo_npu.sh \
  --rollout-batch-size 4 --n-samples-per-prompt 4 --global-batch-size 16
```

## What each file does
- `examples/geo3k_vlm_multi_turn/run_geo3k_vlm_multi_turn.py`: downloads Qwen3.5-35B-A3B, sets training/rollout args, and launches the run.
- `examples/geo3k_vlm_multi_turn/run_geo3k_vlm_multi_turn_grpo_npu.sh`: launches Qwen3-VL-8B multi-turn GRPO on Ascend NPUs.
- `examples/geo3k_vlm_multi_turn/geo3k_vlm_multi_turn_config.yaml`: specifies `max_turns` and `rollout_interaction_env_path` for the multi-turn rollout.
- `examples/geo3k_vlm_multi_turn/rollout.py`: custom multi-turn rollout that calls vLLM for token generation, builds loss masks/log_probs, enforces max_turns, and early-stops on max_new_tokens.
- `examples/geo3k_vlm_multi_turn/env_geo3k.py`: geo3k tool-calling env that parses <tool_call>{...}</tool_call>, scores math answers, and returns tool feedback per turn.
