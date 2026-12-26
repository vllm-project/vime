# 投机采样

投机采样是加速 rollout 的重要优化手段。推理过程中不再让昂贵的 Target Model 逐个 token 进行 decode，而是先由一个轻量级的 draft model 先进行 decode，生成多个 token 后，再由大模型进行批量验证。

## 使用投机采样加速推理

对于有 MTP 层的模型（例如 GLM-4.6、Deepseek-V3/R1），只需要添加：

```bash
--vllm-speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```

如果要使用单独训练的 draft model（例如 [SpecForge](https://docs.sglang.ai/SpecForge/) 训练的），还需要在同一个 JSON 里设置 `model`：

```bash
--vllm-speculative-config '{"method":"eagle","num_speculative_tokens":3,"model":"/your/draft/model/path"}'
```

详细参数含义及配置方法，请参考 vLLM 的 speculative decoding [文档](https://docs.vllm.ai/en/latest/features/speculative_decoding/)

## 在交互向导中配置 EAGLE

在首页 **Serving / 推理引擎** 步骤开启 **EAGLE · 投机采样**。有内置 MTP 配方的模型可以使用 checkpoint 自带的预测层；也可选择「独立 EAGLE 头」，填写 checkpoint 目录或 Hugging Face 模型 ID。独立头必须匹配目标模型，任意较小的语言模型并不等于 EAGLE 头；每台推理主机都需要能访问其权重。

向导导出一个 vLLM `SpeculativeConfig`：支持的内置投机头使用 `method="mtp"`，独立 EAGLE 头使用 `method="eagle"` 和 `model`。投机深度 $\gamma$ 映射到 `num_speculative_tokens=γ`，默认 3（GLM-5.3 配方为 4）。这些是起点设置，不是实测最优值；attention backend 按模型与 vLLM 配置选择。

**Your little RL world** 展示 PD / HiCache / EAGLE 的八种开关组合。PD 把 prefill、decode 分成两个引擎池，增加缓存传输；HiCache 增加 CPU 缓存层，当前 PD 配方只在 prefill 使用它；EAGLE 增加投机头、候选 token、目标模型验证和最终提交。关闭 EAGLE 时，目标模型逐 token 解码。「演示一轮」会依次高亮这些阶段；接受与拒绝的结果仅为示意。

托管引擎的 `experiment.sh` 使用 `--vllm-speculative-config` 参数。外部引擎需要在启动时应用 `serving-reference.sh` 中的 `--speculative-config` 参数；训练侧参数还负责启用 vime 的投机采样指标，但不能重新配置已运行的外部引擎。投机头路径保存在本地和下载的配置中，分享链接会移除该路径。切换目标模型会清空路径，避免误用另一模型的投机头。

向导配置的是推理，不会开启在线 MTP 或独立投机头训练。随着 RL 改变目标模型，需要观察 `spec_accept_rate`、`spec_accept_length` 和 rollout 延迟。投机头权重、验证 buffers，以及 hybrid 递归状态快照也会占用显存。

## 为什么需要验证

[EAGLE](https://arxiv.org/abs/2401.15077) 用轻量投机头结合目标模型特征提出候选，再交给目标模型验证。下面是 [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318) 中标准单路径拒绝采样的概率推导，描述理想采样过程，不意味着各后端的 kernel 完全相同。

固定一个 prefix，设 $p(a)$ 为目标分布，$q(a)$ 为 draft 分布。对 $a\sim q$，接受概率为：

$$\alpha(a)=\min\left(1,\frac{p(a)}{q(a)}\right).$$

Token $a$ 被接受的概率质量是 $q(a)\alpha(a)=\min(p(a),q(a))$。总拒绝概率为：

$$Z=1-\sum_a\min(p(a),q(a))=\sum_a[p(a)-q(a)]_+.$$

拒绝后，从残差分布 $r(a)=[p(a)-q(a)]_+/Z$ 采样修正 token。合并接受与修正的概率质量：

$$\Pr(\text{output}=a)=\min(p(a),q(a))+Zr(a)=p(a).$$

当 $Z=0$ 时不会拒绝。在逐步接受的 prefix 上重复这一过程；首次拒绝后丢弃其余候选，从修正后的前缀继续。若所有候选都被接受，还可多输出一个目标 token。因此图中展示的是接受前缀与修正 token，不会直接拿未经验证的 draft token 去训练。

用一个简化模型分析收益：$A$ 为接受的候选数，$t_d$ 为单步 draft 耗时，$t_v$ 为目标模型批量验证耗时，$t_o$ 为缓存和调度开销，普通目标模型单步解码耗时为 $t_t$，则：

$$\text{speedup}\approx\frac{(\mathbb E[A]+1)t_t}{\gamma t_d+t_v+t_o}.$$

增加投机步数只有在额外接受的 token 能抵消额外计算时才有收益。因此向导提供深度与接受率指标，不承诺固定加速倍数。

## 在线 SFT draft model

随着 RL 流程的进行，draft model 和 target model 的采样概率差异逐渐增大，能通过验证的 draft token 逐渐减少，spec 甚至可能造成负收益。

目前，vime 支持了在 RL 流程中在线训练 MTP 层，随着训练的进行同步更新 draft model，稳定提高了采样速度，相关原理可参见 [blog](https://www.notion.so/jiajunli-guapisolo/Power-Up-Speculative-Decoding-In-Reinforcement-Learning-2a92d24a293b802d9c73dbae429e581e)。使用方法如下：

```bash
--mtp-num-layers 1
--enable-mtp-training
--mtp-loss-scaling-factor 0.2
```

注意 MTP 训练需要一个包含了 MTP 权重的 checkpoint，所以在将 huggingface checkpoint 转为 torch dist 时，也需要加上 `--mtp-num-layers 1`。

## 训练外部 draft model

vime 可以在 RL 过程中在线训练单独导出的投机 draft model，让它跟随不断变化的 Target，而不是停留在训练它时的那个 checkpoint。这条管线与算法无关，`--draft-algorithm` 目前支持 `eagle3`、`dspark`、`dflash2`。

每次采集时，Actor 在计算 reference log-prob 的同一趟前向里，通过 forward hook 取指定 Target 层的 hidden、进入 LM Head 前的 final hidden，以及 token、position 和 loss mask。样本按 Target 权重版本打标，汇总到 Actor rank 0，在 rollout 之间做一小段优化。新权重通过 draft weight-update 会话发布进正在运行的 rollout 引擎，引擎不需要重启。

```text
rollout 引擎 ──tokens / logprobs──► Actor reference-logprob 前向
                                          │ forward hook（选定 Target 层）
                                          ▼
                                  DraftFeatureCollector
                                          │ DraftFeatureSample
                                          │ + target_weight_version
                                          ▼
                          VersionedFeatureQueue（Actor rank 0）
                                          │ take(batch)
                                          ▼
                        ExternalDraftTrainer（collate → loss → step）
                                          │ draft_version
                                          ▼
                        prepare_publish_snapshot()（过滤 + 排序）
                                          │
                                          ▼
              draft weight-update session ──► 在线 rollout 引擎
```

| 阶段 | 触发 | 输入 | 输出 / 副作用 |
|---|---|---|---|
| 采集 | 每 `--draft-collect-interval` 轮 | reference 前向中 hook 到的 hidden、token、mask | 版本化样本进入 Actor rank 0 的队列 |
| 训练 | 每 `--draft-train-interval` 轮，且本轮有采集 | 队列中当前 Target 版本的样本 | N 个 optimizer step；`draft_version` 加一 |
| 发布 | 每 `--draft-publish-interval` 轮，且本轮训练成功 | `prepare_publish_snapshot()` 的结果 | 引擎内 draft 权重原子替换 |
| 保存 | 每 `--draft-save-interval` 轮或最后一轮 | draft 的模型 / 优化器 / scheduler 状态 | `draft_latest.pt`，下次启动自动恢复 |

Draft 中归属 Target 的权重会跟随本次采集的 Target 版本更新。采集时 Actor 会导出更新前的 Target LM Head，以及输入/输出 embedding 不 tied 时的 Target input embedding。训练器用这份快照刷新冻结的 `lm_head` / `verifier_lm_head`（EAGLE3 只刷新 `verifier_lm_head`）和冻结的 `embed_tokens`。对于 Qwen3-4B 这类 tied target，LM Head 快照本身就是输入 embedding，直接复用，不再重复导出。缩减词表 DSpark 只对 heads 应用 `t2d` 行选择；`embed_tokens` 始终接收完整的 Target embedding。

训练日志在 `draft/train_*` 下同时输出两种接受长度估计：`expected_accept_length` 来自 Speculators 的 `accept_len_sum/_total`（unary 分布的 TV 重叠解析估计）；`greedy_accept_length` 来自 `eal_sum/_total`（贪心接受长度，包含 verifier 的 bonus token）。DSpark 的 `eal` 是 unary top-1 贪心接受长度；DFlash2 的 Speculators 会用候选 selector 的贪心接受长度覆盖它，只统计 target 位于 unary top-k 候选集内的位置，因此可以在 unary 估计旁边直接观察 selector。两者都是训练期代理指标，不等同于线上 rollout acceptance。

### 快速开始

```bash
--enable-external-draft-training
--draft-algorithm dflash2
--draft-model-path /path/to/draft
--draft-checkpoint-path /path/to/draft-checkpoints
--vllm-speculative-config '{"method":"dflash","model":"/path/to/draft","num_speculative_tokens":7}'
--update-weight-mode full
--update-weight-transport nccl
```

- `--draft-model-path` 必须与 `--vllm-speculative-config` 里的 `model` 指向同一个 checkpoint：前者给训练读配置和权重，后者给引擎加载 draft。
- `speculative method` 必须是算法对应的 serving 实现：`eagle` / `eagle3`、`dspark`、`dflash`。写错会在启动时 fail fast。
- 只支持分离式 rollout（`--colocate` 会被拒绝）、Megatron 训练后端、`PP=CP=VPP=1`。
- 必须使用无损接受方式（typical / top-k 会被拒绝）；否则 draft 学到的是有偏的 Target。
- draft 训练目前只在 Actor rank 0 上执行，分片 / 多卡 draft 训练是后续项。
- 与内联 MTP 训练（`--enable-mtp-training`）、`--keep-old-actor`、`--release-train`、routing replay 互斥。

### 参数说明

#### 开关与模型

| 参数 | 默认值 | 适用 | 说明 |
|---|---|---|---|
| `--enable-external-draft-training` | 关闭 | 全部 | 总开关；开启后必须提供 `--draft-model-path` 和 `--vllm-speculative-config` |
| `--draft-algorithm` | `eagle3` | 全部 | `eagle3` / `dspark` / `dflash2` |
| `--draft-model-path` | 必填 | 全部 | 初始 draft checkpoint，本地目录或 HF ID；须与 speculative config 的 `model` 相同 |
| `--draft-model-factory-path` | 空 | 自定义 | `callable(args, device)` 的 import path；内置算法不需要 |
| `--draft-target-embedding-path` | `--hf-checkpoint` | 全部 | 初始化 draft embedding 的 Target checkpoint；冻结的 embedding 会在每次采集时同步到对应 Target 版本 |
| `--draft-target-embedding-key` | `model.embed_tokens.weight` | 全部 | 从 Target checkpoint 读取 embedding 的 key |
| `--draft-vocab-mapping-path` | 空 | 缩减词表 | `t2d` / `d2t` 映射文件；DFlash2 要求全词表，不需要 |
| `--draft-freeze-embeddings` | 冻结 | 全部 | 传 `--no-draft-freeze-embeddings` 可训练 embedding；可训练的 embedding 不再被每版本 Target 同步覆盖 |
| `--draft-num-nodes` | 1 | 兼容 | 已废弃并被忽略 |
| `--draft-num-gpus-per-node` | 1 | 兼容 | 已废弃并被忽略 |

#### 特征采集

| 参数 | 默认值 | 适用 | 说明 |
|---|---|---|---|
| `--draft-feature-layer-ids` | 从 checkpoint 推断 | 全部 | vLLM 采集层 id，逗号分隔或 JSON：`0` 为 embedding 输出，`k` 为第 k 个 Target decoder block 的输出；负值从末尾计。eagle3 必须与 checkpoint 的 `eagle_aux_hidden_state_layer_ids` 一致；dspark / dflash2 读 `aux_hidden_state_layer_ids` 或 `target_layer_ids` |
| `--draft-collect-interval` | 1 | 全部 | 每 N 轮采集一次，按 `(rollout_id + 1) % N == 0` 判定 |
| `--draft-collection-sample-rate` | 1.0 | 全部 | 每个样本的入选概率，确定性哈希，取值 `(0, 1]` |
| `--draft-max-samples-per-rollout-per-dp` | 16 | 全部 | 每个 rollout、每个 DP rank 的样本数上限 |
| `--draft-max-tokens-per-rollout-per-dp` | 16384 | 全部 | 每个 rollout、每个 DP rank 的 token 数上限 |
| `--draft-hidden-window-mode` | `front` | 全部 | `front` 从 prompt 末尾开始取窗口；`random` 按哈希选择偏移 |
| `--draft-hidden-window-tokens` | 512 | 全部 | 每个样本的窗口行数上限 |
| `--draft-random-seed` | 1234 | 全部 | 采样和窗口偏移的哈希种子 |

#### 训练调度与优化器

| 参数 | 默认值 | 适用 | 说明 |
|---|---|---|---|
| `--draft-train-interval` | 1 | 全部 | 每 N 轮触发一次训练 |
| `--draft-train-steps-per-trigger` | 10 | 全部 | 每次触发执行多少个 optimizer step |
| `--draft-batch-size-per-gpu` | 4 | 全部 | 每个 step 的样本数，不足时从队列循环采样 |
| `--draft-learning-rate` | 1e-5 | 全部 | AdamW 学习率 |
| `--draft-weight-decay` | 0.0 | 全部 | AdamW weight decay |
| `--draft-lr-scheduler-type` | `constant` | 全部 | `constant` / `cosine` |
| `--draft-lr-warmup-steps` | 0 | 全部 | 线性 warmup 步数 |
| `--draft-lr-total-steps` | 0 | cosine | 总步数；0 表示按 `num_rollout / train_interval * steps_per_trigger` 估算 |
| `--draft-max-grad-norm` | 1.0 | 全部 | 梯度裁剪阈值 |
| `--draft-queue-max-samples` | 2048 | 全部 | 版本化队列容量；切换 Target 版本时旧样本被丢弃 |
| `--draft-temporal-decay` | 0.8 | 仅 eagle3 | TTT 各步的 loss 衰减 |
| `--draft-ttt-length` | 1 | 仅 eagle3 | TTT 步数，同时作为 proposal 的 speculative tokens |

#### 算法专属参数

| 参数 | 默认值 | 适用 | 说明 |
|---|---|---|---|
| `--draft-eagle3-loss-fn` | `kl_div` | eagle3 | 传给 Speculators 的 loss 名 |
| `--draft-dspark-block-size` | 从 checkpoint 推断 | dspark | block 大小；checkpoint 未声明时必填 |
| `--draft-dspark-max-anchors` | 64 | dspark | 每次前向采样的 anchor 上限 |
| `--draft-dspark-loss-fn` | `{"ce":0.1,"tv":0.9}` | dspark | loss 项与权重 |
| `--draft-dspark-decay-gamma` | 4.0 | dspark | 位置衰减系数 |
| `--draft-dspark-confidence-head-alpha` | 1.0 | dspark | confidence head loss 权重 |
| `--draft-dspark-per-position-loss-weight` | `fixed-exp-decay` | dspark | `fixed-exp-decay` / `dpace` |
| `--draft-dspark-dpace-alpha` | 0.5 | dspark | `dpace` 的 alpha |
| `--draft-dflash2-block-size` | 从 checkpoint 推断 | dflash2 | block 大小；checkpoint 未声明时必填 |
| `--draft-dflash2-max-anchors` | 64 | dflash2 | 每次前向采样的 anchor 上限 |
| `--draft-dflash2-loss-fn` | `{"ce":0.1,"tv":0.9}` | dflash2 | loss 项与权重 |
| `--draft-dflash2-decay-gamma` | 4.0 | dflash2 | 位置衰减系数 |
| `--draft-dflash2-selector-loss-alpha` | 0.1 | dflash2 | candidate selector loss 权重 |
| `--draft-dflash2-per-position-loss-weight` | `fixed-exp-decay` | dflash2 | `fixed-exp-decay` / `dpace` |
| `--draft-dflash2-dpace-alpha` | 0.5 | dflash2 | `dpace` 的 alpha |

#### 发布与保存

| 参数 | 默认值 | 适用 | 说明 |
|---|---|---|---|
| `--draft-publish-interval` | 1 | 全部 | 每 N 轮发布一次 |
| `--draft-publish-dtype` | `bf16` | 全部 | `bf16` / `fp16` / `fp32`；整数张量保持原 dtype |
| `--draft-checkpoint-path` | 空 | 全部 | `draft_latest.pt` 的目录；存在时启动自动恢复 |
| `--draft-save-interval` | 跟随 Actor | 全部 | 每 N 轮保存一次；不传时跟随 Actor 的保存节奏，最后一轮必存 |
| `--draft-save-hf` | 空 | 仅 dspark | HF 目录模板，支持 `{rollout_id}`；不能等于 `--draft-model-path` 或 Actor 的 `--save-hf`。在 `method=dspark` 下还会自动开启 external draft 训练，并从 speculative config 推断 `--draft-model-path` |

#### 必须一起配置的参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--vllm-speculative-config` | 无 | 必填；`method` 必须匹配算法（`eagle`/`eagle3`、`dspark`、`dflash`），`model` 与 `--draft-model-path` 相同 |
| `--update-weight-mode` | `full` | 只支持 `full` |
| `--update-weight-transport` | `nccl` | 只支持 `nccl`（NPU 上对应 HCCL） |

### 接入新算法

这一节面向“vLLM 已经能服务某个 draft 架构，但 vime 还没有对应训练后端”的情况。接入分两类：

- **A. Speculators 已有训练实现**（`DSparkDraftModel`、`DFlash2DraftModel` 这类）：按下面 7 个点接线，复用 `backends/common.py`。DFlash2 的接入可以作为模板。
- **B. 只有 HuggingFace checkpoint 或自定义训练代码**：先用 `--draft-model-factory-path` 提供 `build_model(args, device)`，再按同一套接口写 collate / loss 适配；其余接线与 A 相同。

#### 先理解接口契约

训练器不关心算法内部，只要求三件事：

1. collate 把 `DraftFeatureSample` 变成模型需要的 batch；
2. `model(**batch, **train_kwargs)` 返回 `(_, loss, raw_metrics)`，第一个返回值不参与训练；
3. `compute_<algo>_loss` 把 `raw_metrics` 归一化成训练器要的 metrics，至少包含 `loss_sum`、`token_count`、`top1_correct`、`top5_correct`。

block-parallel 算法的 batch 通用字段：

| 字段 | 形状 | 含义 |
|---|---|---|
| `input_ids` | `[1, rows]` int64 | pack 后的 token 流 |
| `hidden_states` | `[1, rows, aux_width]` bf16 | 采集层 hidden 拼接，`aux_width = len(layer_ids) * hidden` |
| `loss_mask` | `[1, rows]` fp32 | 1 参与 loss，0 屏蔽 |
| `verifier_last_hidden_states` | `[1, rows, hidden]` bf16 | 进入 Target LM Head 前的 final hidden，已经过 norm |
| `document_ids` | `[1, rows]` int64 | 样本所属文档 id，防止跨文档配对 |
| `position_ids` | `[1, rows]` int64 | 连续位置 id |

`verifier_last_hidden_states` 已经归一化，所以 factory 里要把 verifier norm 换成 `Identity`，否则会重复做一次 RMSNorm。

可选接口：

- `get_trainer_kwargs()`：把 CLI 参数解析成模型 loss 需要的 kwargs；
- `load_embedding(path, embedding_key=...)` / `load_vocab_mapping(path)`：自定义 embedding 与 `t2d` / `d2t` 加载；
- `export_for_vllm(dtype=..., device="cpu")`：自定义发布快照；不实现时训练器遍历 `named_parameters()`。

#### 第 1 步：注册 CLI 参数

文件：`vime/utils/arguments.py`，函数 `add_external_draft_training_arguments`。

```python
group.add_argument("--draft-algorithm", choices=["eagle3", "dspark", "dflash2", "foo"], default="eagle3")
group.add_argument("--draft-foo-block-size", type=int, default=None)  # block-parallel 算法才需要
group.add_argument("--draft-foo-loss-fn", type=str, default='{"ce": 0.1, "tv": 0.9}')
```

新参数统一使用 `--draft-<algorithm>-` 前缀。`feature_collector.py` 会按 `args.draft_<algorithm>_block_size` 直接取名，`config.py` 也按同一命名注册参数；保持约定可以少写分支。

#### 第 2 步：注册样本算法名

文件：`vime/backends/speculative_training/feature_schema.py`。

```python
_ALGORITHMS = {"eagle3", "dspark", "dflash2", "foo"}
```

每个 `DraftFeatureSample` 都携带 `algorithm`，入队和反序列化时会校验；不加会直接报 `Unsupported Draft feature algorithm`。

#### 第 3 步：解析配置并尽早校验

文件：`vime/backends/speculative_training/config.py`。

在 `validate_external_draft_args` 中补三处：

```python
if algorithm not in {"eagle3", "dspark", "dflash2", "foo"}:
    raise ValueError(...)

expected_methods = {
    "eagle3": {"eagle", "eagle3"},
    "dspark": {"dspark"},
    "dflash2": {"dflash"},
    "foo": {"foo"},
}[algorithm]
```

```python
elif algorithm == "foo":
    args.draft_foo_block_size = resolve_foo_block_size(args)
```

block size 解析器可以照 `resolve_dflash2_block_size` 写：

```python
def resolve_foo_block_size(args):
    value = getattr(args, "draft_foo_block_size", None)
    if value is None:
        value = _draft_config_value(load_draft_checkpoint_config(args), ("block_size",))
    if value is None:
        raise ValueError(
            f"foo checkpoint {args.draft_model_path!r} config.json does not define block_size; "
            "pass --draft-foo-block-size explicitly"
        )
    value = int(value)
    if value < 2:
        raise ValueError("foo block size must be at least 2")
    return value
```

如果算法不接受 `--draft-save-hf`，也在这里拒绝；block-parallel 算法的 `--draft-foo-max-anchors` 要加入 `positive_names`。如果你的 checkpoint 用新的字段声明采集层，把它加进 `_DRAFT_CAPTURE_LAYER_ID_KEYS`，或照 `resolve_feature_layer_ids` 里 `dspark` / `dflash2` 的分支单独解析。校验放在启动阶段，错误信息才能指向具体参数。

#### 第 4 步：更新采集窗口规则

文件：`vime/backends/speculative_training/feature_collector.py`，`_maybe_collect_sample`。

```python
min_rows = self.block_size + 2 if self.algorithm in ("dspark", "dflash2", "foo") else 3
min_response = self.block_size + 1 if self.algorithm in ("dspark", "dflash2", "foo") else 2

window_loss_mask = token_loss_mask[start:end]
if self.algorithm in ("dspark", "dflash2", "foo") and not self._has_supervised_block(
    window_loss_mask,
    block_size=self.block_size,
    anchor_supervised=self.algorithm == "dspark",
):
    return
```

上面的长度检查只负责 **anchor 资格**：至少要有一个 response token 落在 collator 清掉的尾部 `block_size` 行之外，因此至少需要 `block_size + 2` 行、response 至少 `block_size + 1` 行。**token 监督是独立条件。** `_has_supervised_block()` 复现 collator 尾部掩码与 Speculators 的 anchor 选择规则：DSpark 的 anchor slot 本身受监督；DFlash2 会把 slot 0 清零，因此同一个 block 内还需要第二个受监督位置（连续 front 窗口下，DFlash2 至少需要 `block_size + 3` 行、response 至少 `block_size + 2` 行）。缺少这项检查时，`block_size + 2` 的窗口会通过采集但 `token_count = 0`，训练器会跳过该步。漏掉任一规则都不会直接报错：窗口太短会静默丢弃（`collect accepted=0`），零监督窗口会导致 `no_valid_optimizer_step`。序列级算法（如 eagle3）不需要这两项规则。

#### 第 5 步：接进训练器分派

文件：`vime/backends/speculative_training/draft_trainer.py`。需要改五个位置：

```python
from .backends.foo import collate_foo_samples, compute_foo_loss, foo_trainer_kwargs

# 1) 内置工厂表，_load_draft_model
"foo": "vime.backends.speculative_training.factories.speculators_foo.build_model",

# 2) train kwargs 分派，ExternalDraftTrainer.__init__
elif self.algorithm == "foo":
    self.algorithm_train_kwargs = foo_trainer_kwargs(raw_model, args)

# 3) collate 分派，ExternalDraftTrainer.train
elif self.algorithm == "foo":
    batch = collate_foo_samples(samples, self.device, block_size=int(self.args.draft_foo_block_size))

# 4) loss 分派，ExternalDraftTrainer.train
loss, metrics = compute_foo_loss(self.model, batch, self.algorithm_train_kwargs)

# 5) 额外 loss 指标名，ExternalDraftTrainer.train
loss_config = self.algorithm_train_kwargs.get("loss_config", {})
loss_metric_names = tuple(sorted(f"{name}_loss" for name in loss_config))
```

另外两处按算法语义处理：

- `_training_only_tensor()`：过滤 verifier 头、训练专用的 `t2d` 掩码，以及 DFlash2 与 Target 共享的 embedding / LM head；缩减词表 DSpark 的 serving 必需映射 `d2t` 需要保留；
- `prepare_publish_snapshot()`：block-parallel 且引擎会重建 fused KV 的算法，把 `.self_attn.` 张量排在最前。

#### 第 6 步：实现数据与损失适配器

文件：`vime/backends/speculative_training/backends/foo.py`。

block-parallel 算法可以直接复用 `common.py`，DFlash2 的后端只有 50 行：

```python
def collate_foo_samples(samples, device, *, block_size):
    return collate_block_samples(samples, device, block_size=block_size, algorithm="foo")


def foo_trainer_kwargs(model, args):
    train_kwargs, _ = model.get_trainer_kwargs(
        loss_fn=str(args.draft_foo_loss_fn),
        loss_implementation="eager" if current_platform().is_npu else "fused",
    )
    return train_kwargs


compute_foo_loss = compute_block_loss
```

同时在 `common.py` 的 `_LABELS` 里加 `"foo": "Foo"`，并在 `backends/__init__.py` 导出。

序列级算法（例如 eagle3）需要自己实现 token 对齐和指标归一化：`eagle3.py` 的 `align_eagle3_sample` 演示了 p / p+1 / p+2 的对齐方式；`compute_eagle3_loss` 演示了如何把 Speculators 的 `full_acc_*` 指标换算成训练器要的 `loss_sum` / `token_count`。

#### 第 7 步：提供模型工厂

文件：`vime/backends/speculative_training/factories/speculators_foo.py`，函数签名固定为 `build_model(args, device)`。

```python
def build_model(args, device):
    config = FooSpeculatorConfig.from_dict(...)  # 把 checkpoint config 翻译进来
    model, info = FooDraftModel.from_pretrained(
        args.draft_model_path,
        config=config,
        output_loading_info=True,
    )
    if info.get("missing_keys") or info.get("mismatched_keys"):
        raise ValueError(...)
    model.verifier_norm = torch.nn.Identity()  # Actor 采集的已经是 norm 后的张量
    model = model.to(device=device, dtype=torch.bfloat16)
    return model
```

至少校验：hidden size 与 Target 一致、采集层和 block size 与 checkpoint 声明一致、checkpoint 权重完整。DFlash2 的工厂还做了 dense-Qwen3 限制、全词表检查、`selector_top_k` 和 `conv_group_size` 校验，可以直接照抄结构。

如果不想写工厂，用 `--draft-model-factory-path` 指向任意 `callable(args, device)`；训练器会检查返回模块的 `forward` 是否接受通用 batch 字段。

#### 以 DFlash2 为完整示例

| 接入点 | DFlash2 的实际代码 |
|---|---|
| CLI 参数 | `vime/utils/arguments.py` 中 7 个 `--draft-dflash2-*` |
| 样本算法名 | `feature_schema.py::_ALGORITHMS` |
| 配置与块大小 | `config.py::resolve_dflash2_block_size`、`validate_external_draft_args` |
| 采集窗口 | `feature_collector.py` 的 block-parallel 分支 |
| 训练器分派 | `draft_trainer.py` 的 dflash2 分支、发布过滤与排序 |
| 数据 / 损失 | `backends/dflash2.py`，复用 `backends/common.py` |
| 模型工厂 | `factories/speculators_dflash2.py` |
| 测试 | `tests/speculative_training/test_dflash2_backend.py`、`tests/test_qwen3_4B_dflash2_npu.py` |

#### 验证清单

1. **单测**：collate（跨文档尾部掩码、异算法样本拒绝、短窗口拒绝）、loss / metrics 归一化、publish 过滤与排序。
2. **一轮 smoke**：日志里 collect `accepted > 0`、train `trained=1`、`draft_latest.pt` 落盘、publish 会话全部 200。
3. **三轮 E2E**：用 `tests/draft_update_checks.py` 检查 `draft_version` 递增、发布会话全 200、每轮 `spec_accept_length` 不低于门限、末轮不低于首轮的 70%（DFlash2 的门限是 2.0）。DFlash2 还会把 trainer 的发布快照指纹与引擎内实时 draft 模型指纹做精确比对（TP 分片权重跨 rank 求和、复制权重逐 rank 核对、fused-KV derived buffer 一致），并校验更新后的指纹持续到下一轮 rollout；smoke 通过 `--vllm-worker-cls` 启用这项检查。
4. 确认引擎没有重启，且下一轮 rollout 使用的是新 `draft_version`（DFlash2 由上面的引擎指纹检查证明，而不只依赖 publish HTTP 状态码）。

#### 常见坑

- **采集层对不上**：eagle3 的 checkpoint 必须声明 `eagle_aux_hidden_state_layer_ids`；dspark / dflash2 优先读 checkpoint 声明。声明缺失时 vLLM 会静默使用 fallback 层，训练和推理就会错位。
- **忘记 block 尾部掩码**：block-parallel 的 anchor 不能跨文档。`common.collate_block_samples` 已经对每个文档末尾 `block_size` 行清零，自己写 collate 时不要漏。
- **发布了共享张量**：embedding、LM head、verifier 头、训练专用 `t2d` 都不能发给引擎，否则会覆盖 Target 或翻转权重归属标记。虽然不发布，冻结的 draft `embed_tokens`、`lm_head`、`verifier_lm_head` 仍会按采集时的 Target 版本刷新，保证训练与服务/特征版本一致。缩减词表 DSpark 必须发布自己的 `lm_head` 和 `d2t` 映射，引擎才能把 draft id 转回 target id；DFlash2 要求全词表，没有 `d2t`。
- **self_attn 顺序**：打包权重按 1 GiB 分块广播，引擎每块末尾重建 fused KV buffer；`.self_attn.` 不排最前会在 meta device 上报错。
- **NPU 上用了 fused loss**：Triton kernel 在 Ascend 上不可用，工厂里要强制 `loss_implementation="eager"`，并确认已安装的 Speculators 提供显式 `tv_loss_fn`。
- **改了样本格式却没升级版本**：`FEATURE_SCHEMA_VERSION` 用于拒绝不兼容的缓存和队列样本，字段形状变化时要加一。
