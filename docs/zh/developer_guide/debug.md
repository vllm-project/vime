# Debug 指南

## 对齐精度

在开发 vime 的过程中，经常会需要检查模型的精度是否正确，可以通过以下方式检查：

1. 训练第一步
   1. rollout 的生成是否是人话，如果不是，有以下 2 种可能：
      - 参数没有正常加载。需要查看是否有 megatron 成功加载 ckpt 的日志；
      - 更新参数有误。可以查看是不是所有的参数都做了转换和参数对应，或者参数名是不是根据并行做了转换（例如 pp_size > 1 时，第二个 stage 提供的参数的 layer id 是不是正确的）。一个比较彻底的方法是在对应模型的 vllm 实现的 `load_weights` 中保存所有的参数，查看和加载的 ckpt 中是否一致；
      - 如果所有参数更新都正确，还出现问题，有可能是 vllm 里有一些特殊的 buffer 在 release 的时候被释放了；
      - 如果是用 pretrain 模型进行的测试，可以换成同结构模型的 instruct 版本，查看这种乱码是不是 pretrain 模型特有的。
   2. 查看打印的 rollout stats 的 `log_probs` 和 `ref_log_probs` 是否完全相等（即第一步 kl=0），且值较小
      - 如果不是完全相等的，一般是 transformer engine 中的某些 non-deterministic kernel 导致的，例如：
        - 在某些版本的 te 里，megatron 需要 `--attention-backend flash`，来强制使用 flash attention，从而避免 CP 下 fused attention 的数值不稳定；
      - 如果数值较大（例如 >1），一般有 2 种可能：
        - 如果值非常大，应该是训练配置有问题；
        - 如果值只是比 sft loss 的状态略大，例如 instruct 模型的 logprob 到了 0.8，有可能是数据不符合训练的 chat template，或者不符合冷启动的分布。
   3. 查看在推一训一（`num_steps_per_rollout == 1`），kl 是否为 0，grad_norm 是否较小
      - 基本上就是一些 megatron / te 相关的 bug，例如：
        - moe 需要开启 `--moe-permute-fusion`。

2. 训练第二步
   1. 对于训推一体，查看是否能正确加载第二步，是否会 OOM；

## 训练推理单独 debug

vime 支持将训练部分和推理部分分开进行调试，从而实现：

- 在调优/debug 推理部分时，只用少量卡就可以启动任务；
- 在调优/debug 训练部分时，可以保证模型输入固定，去除 rollout 的随机性。

具体来说，目前 vime 提供了如下的参数来进行分离调试：

1. `--debug-rollout-only`

   开启后，vime 将不会加载 megatron，只初始化 vllm ，可以用这个方法来进行推理部分的调试。

1. `--debug-train-only`

   开启后，vime 将不会加载 vllm，只初始化 megatron ，可以用这个方法来进行训练部分的调试。

2. `--save-debug-rollout-data /your/saved/debug/data_{rollout_id}.pt`

   开启后，会保存每次 rollout 的结果，可以和 `--debug-rollout-only` 配合使用。注意保存的方式为 `args.save_debug_rollout_data.format(rollout_id=rollout_id)`。

3. `--load-debug-rollout-data /your/saved/debug/data_{rollout_id}.pt`

   开启后，会从 `args.load_debug_rollout_data.format(rollout_id=rollout_id)` 来加载数据，并且不会初始化 vllm（自动设置 `debug_train_only=True`）。可以以这种方式来固定训练部分的输入，对训练部分进行调优，例如切换各种并行。

4. `--save-debug-train-data /your/saved/debug/train_{rollout_id}.pt`

   每个 rollout 只保存一个训练侧文件。只有 Pipeline Parallel 最后一级和 Tensor Parallel rank 0 参与：跨 Context Parallel rank 逐个还原 `log_probs`、`ref_log_probs`、`values`、`advantages`、`returns`、`kl`、`entropy` 等 response-token tensor；Context Parallel rank 0 会将每个完整 tensor 立即搬到 CPU，避免它们在显存中累计，最后再把不同的 Data Parallel shard 汇总给一个 writer。

   version 2 payload 对标 rollout debug dump：顶层 `samples` 列表每项是一个训练样本的 dict（含 `sample_index`、`data_parallel_rank` 以及 `tokens`、`log_probs`、`advantages` 等 per-sample 字段），并按 `sample_index` 排序，从而和 rollout dump 的 `samples` 一一对齐（用 `sample_index` ↔ rollout 侧的 `index` 来 join）。并列的 `dp_shards` key 保留 DP/micro-batch 排布——每项记录 `rank`、`data_parallel_rank`、该分片的 `sample_indices`，以及 DP-local 调度（`micro_batch_indices`、`num_microbatches`、`global_batch_sizes`）——且不重复存储任何 per-sample tensor。`raw_reward` 等整批字段在顶层只存一份。若某些样本没有 `sample_index`（自定义 rollout 新建 `Sample` 时会是 `None`），则 samples 保持 DP-gather 顺序并打印一条 warning。开启或关闭 CP 时，response-token 字段都是相同的完整 response 格式。在跳过 actor log-prob 单独重算的配置下（`can_reuse_log_probs_in_loss` 或 `--use-rollout-logprobs`），actor 的 `log_probs` 会直接从训练前向里快照下来（按 rollout position 归位，无额外前向），所以 dump 里依然会带上它。

## 回放固定的 decode 序列

在 rollout JSONL 的文本样本中加入 `metadata.trace_replay`。保留原始模型和 tokenizer 实际使用的输入、输出 token IDs。默认 rollout 会把记录的输入 IDs 直接发给 vLLM。

```json
{"prompt":"原始提示词","metadata":{"trace_replay":{"prompt_token_ids":[151644,8948,198],"decode_token_ids":[444,2210,13]}}}
```

启动 Vime 时设置 `--vllm-enable-trace-replay`、`--prompt-data /path/to/replay.jsonl` 和 `--input-key prompt`。元数据的默认字段名是 `metadata`。rollout 的输出预算需要容纳完整的目标序列，引擎的上下文需要容纳输入和输出之和。Vime 自管引擎也可在 `--vllm-config` 对应组的 `overrides` 中设置 `enable_trace_replay: true`。使用外部引擎时，启动 vLLM 时启用 Model Runner V2、`--enable-trace-replay` 和 `/inference/v1/generate` 接口。

默认非流式 rollout 会校验引擎返回的 token IDs 和逐 token logprobs，再写回样本。完整回放可能以 `finish_reason="length"` 结束，Vime 会将其记为 `TRUNCATED`。因此，即使所有目标 token 都已返回，该样本也可能计入截断比例。回放样本按记录的 prompt token IDs 做输入长度过滤。没有回放元数据的样本继续使用普通生成。

回放使用完整的文本请求，并关闭 partial rollout、score centering 和 speculative decoding。比较模型原始概率时，在 [vLLM Config](../advanced/vllm-config.md) 的对应引擎组 `overrides` 中设置 `logprobs_mode: raw_logprobs`。仅调试推理时，可用 `--debug-rollout-only` 和 `--save-debug-rollout-data` 保存输出 token 和分数。

### 流式返回回放结果

添加 `--custom-generate-function-path vime.rollout.vllm_streaming_rollout.generate_streaming` 可通过 SSE 接收回放结果。请求仍一次提交完整的 `prompt_token_ids` 和 `decode_token_ids`。Vime 逐段校验返回的 token 和 logprob，完整回放后才把结果写入样本。

流式回放遇到 HTTP 错误或连接中断时会直接失败。需要在临时故障后自动重试时，请使用默认非流式 rollout。

## INT4 / Compressed-Tensors 量化 Checkpoint 问题

使用 INT4 量化模型（如 `compressed-tensors` 的 `W4A16`）时，checkpoint 的 `config.json` 中有一个 `quantization_config.ignore` 列表，指定哪些参数**不**做量化。在线权重更新（Megatron → vLLM）时，vime 也会读取这个 ignore list 来决定哪些参数需要 INT4 量化。ignore list 不正确会导致静默错误：

1. **MoE 路由权重（`mlp.gate.weight`）变成全零**

   MoE 的路由权重（`mlp.gate.weight`，shape `[num_experts, hidden_size]`）是一个普通的 2D weight tensor，但它**不是** Linear 层的权重。如果它不在 ignore list 中，在线量化器会把它 INT4 量化为 `weight_packed`、`weight_scale`、`weight_zero_point` 等。然而 vLLM 不会以量化名称来加载路由权重，因此这些参数在 `load_weights` 时被静默跳过，导致 gate 权重全零。

   **修复方法**：确保 `config.json` 的 ignore list 中包含 `"re:.*mlp\\.gate\\..*"`。

2. **其他非 Linear 的 2D 权重**

   类似问题可能出现在任何不是真正 Linear 层的 2D `.weight` tensor 上，例如 `model.embed_tokens.weight`。务必检查 ignore list 覆盖了所有非 Linear 权重。

   **推荐的 ignore 配置**（以 GLM 系 MoE 模型为例）：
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

3. **safetensors 分片缺失**

   转换工具偶尔可能产出不完整的 checkpoint（例如缺少 `model-00010-of-00093.safetensors`）。转换完成后，务必检查：
   - `.safetensors` 文件数量是否与预期一致。
   - `model.safetensors.index.json` 中是否包含所有 layer 的条目。
   - 抽查关键 layer（如第一个 MoE layer）的 key 数量是否正确。

4. **如何排查**

   - 使用 `--check-weight-update-equal` 验证 Megatron → vLLM 权重同步后的值是否正确。校验会在首次完整同步前主动清零参数。如果基线中非零的参数在同步完成后仍为零，可根据报错中的端点、rank 和参数名排查权重映射、checkpoint 分片和量化布局。
   - 使用 `--debug-rollout-only` 配合少量 GPU，快速测试 vLLM 能否从量化 checkpoint 正常生成文本。

## 检查首次权重同步

在训练启动参数中加入 `--check-weight-update-equal`，检查新建 serving 引擎的首次权重同步。训练与推理初始化应对应同一份逻辑 checkpoint。检查会暂停接收更新的引擎，保存 target model 参数的 SHA-256 摘要，并通过 vLLM 的 `/weight_checker` 将参数清零。首次完整权重同步结束后，每个引擎分别与自己的基线比较，全部通过后恢复 rollout。

推理 worker 使用 vLLM 的摘要函数对参数字节计算哈希，VIME 保存基线并在供权后逐项比较摘要。错误包含引擎 endpoint，以及形如 `dp0:pp0:pcp0:tp0:<tensor_name>` 的参数 key。检查覆盖实际接收权重更新的第一个模型。冻结的 reference 和 reward 模型保留原有权重。如果某个参数在基线中已经全零，清零不会改变其字节内容，即使供权时漏传，该参数仍可能通过校验。

CUDA 环境使用 `docker/Dockerfile`，Ascend 环境请参阅 [Ascend NPU 环境搭建指南](../platform_support/npu_tutorial.md)。启用校验时，使用默认 worker 的托管引擎会自动选择对应平台的校验 worker。外部引擎需要在 serving 解释器安装同一版本的 VIME，设置 `VLLM_SERVER_DEV_MODE=1`，传入 `--enable-scale-out`，并通过 `--worker-cls` 指定对应的类。

- CUDA 使用 `vime.utils.accelerator.cuda.CudaWeightCheckerWorker`。
- Ascend 使用 `vime.utils.accelerator.npu.AscendWeightCheckerWorker`。

在三张 CUDA GPU 上运行 `VIME_ACCELERATOR=cuda python tests/test_qwen3_moe_weight_checker.py`，Ascend 使用 `VIME_ACCELERATOR=npu`。共享用例先检查 worker 协议，再以两卡 Megatron EP2 训练和一卡 rollout 分别验证开启校验及默认启动时的首次供权和一个训练步。另有一个用例修改推理存档中的一项权重，检查发现差异后会报告对应参数，并阻止生成和训练。

验证完整 48 层 Qwen3-30B-A3B 时，将 `VIME_TEST_WEIGHT_CHECKER_MODEL` 设为本地未量化权重目录，使用同样的设备设置运行 `python -m pytest -s tests/test_qwen3_moe_weight_checker.py::test_full_layer_first_weight_update`。该用例使用四张卡训练和四张卡启动一个 rollout 引擎，验证四个推理 rank 的权重校验覆盖及首个训练步。

大模型可使用 `--weight-checker-timeout 1800` 延长单个检查阶段及 HTTP 请求的超时，默认值为 300 秒。阶段的等待时间包含 Ray 调度和结果返回，请求耗尽其 HTTP 预算时整个阶段可能已超时。比较不一致、响应异常、rank 缺失、引擎变化或超时会使启动失败，并保持 rollout admission 暂停。超时后远端操作可能仍在执行，恢复流程需要先建立稳定的 serving 状态，再完整安装权重并恢复生成。

复用已有 serving 和 debug-only 模式会明确记录 skipped。失败后要重新校验，请从预期 checkpoint 重新创建 serving 并建立新的训练 attachment，再执行首次完整同步。已有引擎可能持有与恢复后的 trainer 不同训练时刻的权重。新建 serving 时，训练与推理加载不同 checkpoint 会报告实际参数差异。

首次供权启用 rollout offload 时，Vime 等待 KV cache 唤醒成功后才显式恢复引擎生成，并将 rollout producer 恢复到原先的准入状态。本次执行校验时，各端点的权重须先通过比较，再恢复 KV；关闭或跳过校验时，供权完成后直接恢复 KV。release-train 通过磁盘发布完整 checkpoint 时也遵循这一次序。如果 weights-only 唤醒意外恢复了生成，检查会再次暂停该引擎并报告调度状态变化。目标部署的集成测试需要覆盖对应后端的 sleep/wake 行为。

检查对象、量化布局和 offload 支持范围遵循配套 vLLM 版本，具体参数范围和限制见 [vLLM Weight Checker 文档](https://github.com/vllm-project/vllm/blob/544f182d9f0c9bfe8bd7645525951d5e3692a542/docs/training/weight_checker.md)。

## Debug vllm illegal memory access (IMA)

在进行大规模 RL 时，不时会遇到 vLLM IMA 的问题，以下是我们的一些 debug 建议：

1. 开启 `CUDA_LAUNCH_BLOCKING=1`

2. 开启关闭投机采样、 cuda graph 来查看问题是否消除

   IMA 经常出现在 cuda graph replay 的 padding 中，或者是投机采样与主模型的区别。经常可以通过两者的各种开关组合来缩小问题。

3. 关闭 deepep

   如果训练和推理中开启了 deepep，可以关闭查看有没有差别

4. 尝试 CUDA Core Dump 确定报错 kernel

   这里推荐 vllm 团队的这一文档：[CUDA Core Dump: An Effective Tool to Debug Memory Access Issues and Beyond](https://blog.vllm.ai/2025/08/11/cuda-debugging.html)

## 使用 Ray Distributed Debugger 单步调试

Ray 提供了基于 debugpy 的[分布式调试器](https://docs.ray.io/en/latest/ray-observability/ray-distributed-debugger.html)，可以在 driver 进程中设置断点并单步执行代码。

1. 安装 debugpy：

   ```bash
   pip install debugpy==1.8.0
   ```

2. 在启动脚本中启用 `RAY_DEBUG_POSTMORTEM`：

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

3. 在 `train.py` 中的 `breakpoint()` 前添加 `ray.init()`：

   ```python
   if __name__ == "__main__":
       ray.init()
       breakpoint()
       args = parse_args()
       train(args)
   ```

   必须先调用 `ray.init()`，因为分布式调试器依赖 `core_worker`，只有 Ray 初始化后才可用。否则 `breakpoint()` 会报错 `AttributeError: 'Worker' object has no attribute 'core_worker'`。

4. 通过 VS Code 连接调试器：

   在 VS Code 中安装 [Ray Distributed Debugger](https://marketplace.visualstudio.com/items?itemName=ray-project.ray-distributed-debugger) 扩展。运行启动脚本提交 job 后，当 job 执行到 `breakpoint()` 暂停后，在 VS Code 的 Ray Dashboard 面板中点击活跃的断点即可 attach 调试器，之后可以直接在编辑器中单步执行、查看变量、设置新断点。

> **注意**：调试完成后务必移除 `ray.init()` 和 `breakpoint()`。不带参数的 `ray.init()` 在多节点训练中可能导致问题，因为 `ray job submit` 会注入特定的 namespace 和 runtime environment 配置。
