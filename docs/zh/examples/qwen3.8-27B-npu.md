# 在 Ascend 上运行 Qwen3.8-27B GRPO

## 准备模型和数据

使用 Vime 的 Ascend A3 镜像，并为作业提供 16 个可见 NPU。启动前初始化 CANN 和
ATB，步骤见 [NPU 环境准备](https://github.com/vllm-project/vime/blob/ascend/docs/en/get_started/NPU.md#environment-setup)。

在 Vime 仓库目录下下载模型和数据集，然后启动训练。

```bash
export DATA_ROOT=/root
hf download Qwen/Qwen3.8-27B --local-dir "${DATA_ROOT}/models/Qwen3.8-27B"
hf download --repo-type dataset zhuzilin/dapo-math-17k \
  --local-dir "${DATA_ROOT}/datasets/dapo-math-17k"
bash scripts/run-qwen3.8-27B-npu.sh
```

启动脚本使用 8 个 NPU 做 Megatron 训练，另 8 个 NPU 运行两个 vLLM 生成引擎。
训练使用 TP4、PP2、序列并行和 CP1。脚本复用 Qwen3.5-27B 模型配置，通过
`--qwen-gdn-implementation fused_tp --qwen-gdn-backend fla_npu` 开启融合 GDN
（Gated DeltaNet）。每轮训练后通过 HCCL 把权重同步给 vLLM V2 引擎。

## 运行 2K 输入和 8K 输出配置

| 配置项 | 默认值 |
| --- | --- |
| 应用聊天模板后的输入上限 | 2,048 token |
| 输出上限 | 8,192 token |
| 训练和推理的上下文上限 | 10,240 token |
| GRPO 轮数 | 100 |
| 每轮输入和输出样本数 | 32 道题，每题生成 8 个样本 |
| 检查点保存间隔 | 25 轮 |

用 `ROLLOUT_MAX_PROMPT_LEN` 和 `ROLLOUT_MAX_RESPONSE_LEN` 修改输入和输出上限。
两者之和用于设置 Megatron 序列长度和 vLLM 上下文上限。可以通过 `MODEL_DIR`、
`DATASET_DIR`、`CHECKPOINT_DIR`、`LOG_FILE` 或 `NUM_ROLLOUT` 调整路径或轮数。
默认将模型和优化器保存在 `${DATA_ROOT}/checkpoints/Qwen3.8-27B`，并将训练日志
写入 `${DATA_ROOT}/vime_qwen38_27b_npu.log`。

短程性能测试可以使用独立日志，将 `CHECKPOINT_DIR` 设为空字符串以关闭检查点保存。

```bash
CHECKPOINT_DIR="" NUM_ROLLOUT=5 LOG_FILE="${DATA_ROOT}/qwen38_27b_2k8k.log" \
  bash scripts/run-qwen3.8-27B-npu.sh
grep -E 'perf [0-9]+: ' "${DATA_ROOT}/qwen38_27b_2k8k.log"
```

`perf/rollout_time` 是生成阶段的墙钟耗时，单位为秒。
`perf/tokens_per_gpu_per_sec` 是每个生成 NPU 每秒生成的 token 数。输出可能在达到
长度上限前结束。记录吞吐时同时记录 `rollout/response_len/mean` 和
`rollout/response_len/max`。

脚本启动独立的 Ray head，作业结束后可继续查看会话。并行运行多个作业时，为各作业
选择空闲的 `RAY_PORT_BASE`，以及互相独立的 `HCCL_HOST_SOCKET_PORT_RANGE` 和
`HCCL_NPU_SOCKET_PORT_RANGE`。Ray 使用 `RAY_PORT_BASE` 到 `RAY_PORT_BASE + 1099`
之间的端口。

## 运行 NPU 冒烟测试

测试通过同一个脚本运行两轮短 GRPO。用例检查首轮生成前 HCCL 回传的权重是否与
推理引擎的初始权重一致，并在训练更新后运行下一轮生成。

```bash
python tests/test_qwen3.8_27B_npu.py
```

用例使用 16 个 A3 NPU，模型和数据下载到 `HF_HOME`（默认 `/root`）。在 Buildkite 的
NPU gate 选择 `smk` 即可运行。
