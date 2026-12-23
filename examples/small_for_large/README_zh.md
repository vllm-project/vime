# 以小验大：Qwen3.8-Flash-Next 减层 → 两轮 SFT → RL 验证（Atlas A3 · Ascend NPU）

[English](https://github.com/vllm-project/vime/blob/main/examples/small_for_large/README.md) | [简体中文](https://github.com/vllm-project/vime/blob/main/examples/small_for_large/README_zh.md)

本目录是「以小验大」方法在 Qwen3.8-Flash-Next（GDN + QSA 混合 MoE）上的完整落地：全量模型单机放不下、无法低成本迭代 RL，因此先把模型减到 12 层（保留 PLE、MTP、QSA 等完整结构），在单机 16 卡 Atlas A3（Ascend NPU）上跑通「数据采集 → 减层 → 两轮 SFT → RL」闭环。由于减层模型与全量模型在架构和训推链路上同构，小模型上的端到端验证结果可作为全量模型实验的先行依据。

## 准备工作

### 1. 环境搭建

```bash
git clone -b ascend https://github.com/vllm-project/vime.git
cd vime
docker build -f docker/Dockerfile.npu -t vime-ascend:latest .
```

```bash
export IMAGE=vime-ascend:latest

docker run -d --name vime-npu -it --net=host --shm-size=1024g \
    --privileged=true \
    --cap-add=SYS_PTRACE \
    --device=/dev/davinci_manager \
    --device=/dev/hisi_hdc \
    --device=/dev/devmm_svm \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /usr/local/dcmi:/usr/local/dcmi \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
    -v /usr/local/sbin:/usr/local/sbin \
    -v /home:/home \
    -v /mnt:/mnt \
    -v /tmp:/tmp \
    -v /data:/data \
    -v /usr/share/zoneinfo/Asia/Shanghai:/etc/localtime \
    $IMAGE

docker exec -it vime-npu bash
```

### 2. 下载

```bash
export DATA_ROOT="${DATA_ROOT:-${HF_HOME:-/root}}"

# (1) 全量模型（①推理与②减层的训练起点权重；12 层模型是②的产物，无需下载）
hf download Qwen/Qwen3.8-Flash-Next --local-dir ${DATA_ROOT}/models/Qwen3.8-Flash-Next

# (2) 数据集
hf download --repo-type dataset teknium/OpenHermes-2.5 --local-dir ${DATA_ROOT}/datasets/OpenHermes-2.5
hf download --repo-type dataset meta-math/MetaMathQA --local-dir ${DATA_ROOT}/datasets/MetaMathQA
hf download --repo-type dataset zhuzilin/gsm8k --local-dir ${DATA_ROOT}/datasets/gsm8k
```

### 3. 数据转换

③要求 OpenHermes-2.5 以 `messages` 单列（OpenAI message 格式）parquet 形式放在 `${DATA_ROOT}/datasets/OpenHermes-2.5/openhermes2_5.parquet`，用 `convert_openhermes.py` 转换（角色映射 human→user、gpt→assistant、system→system，与 [SFT Qwen3-4B-Base](https://github.com/vllm-project/vime/blob/main/docs/zh/examples/qwen3-4b-base-openhermes.md) 中的处理方式一致）：

```bash
export DATA_ROOT="${DATA_ROOT:-${HF_HOME:-/root}}"
python examples/small_for_large/convert_openhermes.py \
    --dataset ${DATA_ROOT}/datasets/OpenHermes-2.5 \
    --output ${DATA_ROOT}/datasets/OpenHermes-2.5/openhermes2_5.parquet
```

## 目录说明

| 文件 | 作用 | 对应步骤 |
| --- | --- | --- |
| `convert_openhermes.py` | 把 OpenHermes-2.5 转成 `messages` 单列 parquet（③的输入） | 准备工作 |
| `generate_metamath_data.py` | 用全量模型推理 MetaMathQA，只保留答对样本，产出 SFT parquet | ① 数据采集 |
| `trim_safetensor_layers.py` | 对 HF safetensors 目录做减层 + 流式重分片（layer_types / ple_layer_ids / MTP 同步做 config 手术） | ② 减层 |
| `run-qwen3.8-flash-next-12layer-npu-sft.sh` | 减层模型 SFT，`SFT_STAGE` 切换 openhermes / metamath 两轮 | ③④ 两轮 SFT |
| `run-qwen3.8-flash-next-12layer-npu.sh` | 减层模型 GSM8K GRPO，验证 RL 有效性 | ⑤ RL 验证 |

上游依赖（不在本目录）：

- `scripts/models/qwen3.8-flash-next-12layer.sh`：两轮 SFT 与 RL 共用的 MODEL_ARGS（`MODEL_ARGS_NUM_LAYERS=12`，source 自 `scripts/models/qwen3.8-flash-next.sh`）；
- `train.py`（仓库根）：两个 run 脚本都 `cd` 到仓库根后经 `ray job submit` 运行它，因此无论从哪个目录发起，脚本都能定位仓库。

路径约定：**`DATA_ROOT` 默认为 `${HF_HOME:-/root}`，即设置了 `${HF_HOME}` 时取 `HF_HOME`，否则取 `/root`**。`${DATA_ROOT}` 下分 `models/`（训练起点权重）、`checkpoints/`（训练保存）、`datasets/`（数据集）。run 脚本按同样方式默认 `DATA_ROOT`；下文 ①/② 命令中已包含 `export DATA_ROOT="${DATA_ROOT:-${HF_HOME:-/root}}"`。

## 模型情况（全量 vs 减层）

| 项目 | 全量 | 减层后（本示例） |
| --- | --- | --- |
| 层数 | 48（`--num-layers` 默认 48） | 12（含 PLE 层） |
| 结构 | GDN / QSA 交替（`layer_types`），MoE：512 专家 topk 10 + 共享专家，hidden 2560，24 头 GQA（2 KV 组），vocab 248320，rotary base 1e7 | 同左，仅层数减少；`layer_types` 按保留层重切片 |
| PLE | 原始 layer 索引 1（0 基）为 GDN+PLE 层，含 ~102GB host n-gram 表 | 保留（表整体携带，是磁盘/host 内存大头） |
| MTP | 模型级 `mtp.*` draft 层（1 层 QSA draft + hyper_connection_mixer） | 原样保留（`--exclude-mtp` 才会去掉） |

## 整体流程

主线是 ①→②→③→④→⑤ 的串行流水线；① 用**全量**模型为④准备数学推理数据，② 起全部在减层模型上进行。

| 步骤 | 脚本 | 输入 | 输出 | 效果 |
| --- | --- | --- | --- | --- |
| ① 数据采集 | `generate_metamath_data.py` | 全量模型 + 本地 MetaMathQA | `datasets/metamath_qwen38/train_sft_Qwen3.8-Flash-Next.parquet` | 只保留全量模型答对的样本 |
| ② 减层 | `trim_safetensor_layers.py` | 全量 HF checkpoint（48 层） | `models/Qwen3.8-Flash-Next-12layer-ple-mtp` | 保留 PLE/MTP 完整结构的 12 层切片 |
| ③ 第一轮 SFT | `run-qwen3.8-flash-next-12layer-npu-sft.sh`（`SFT_STAGE=openhermes`） | ② 权重 + `datasets/OpenHermes-2.5/openhermes2_5.parquet` | `checkpoints/Qwen3.8-Flash-Next-12layer-sft-openhermes-hf/` | 输出乱码 → 通顺语言 |
| ④ 第二轮 SFT | `run-qwen3.8-flash-next-12layer-npu-sft.sh`（`SFT_STAGE=metamath`） | ③ 权重 + ① 数据 | `checkpoints/Qwen3.8-Flash-Next-12layer-sft-metamath-hf/` | 通顺语言 → 会解数学题 |
| ⑤ RL 验证 | `run-qwen3.8-flash-next-12layer-npu.sh`（GSM8K GRPO） | ④ 权重（`checkpoints/Qwen3.8-Flash-Next-12layer-sft-metamath-hf`）+ `datasets/gsm8k/` | `checkpoints/Qwen3.8-Flash-Next-12layer_vime_npu_hf/` | raw_reward 正常 · logprob diff 正常 · eval 曲线上升 |

（表中路径均相对 `${DATA_ROOT}`，各步骤输入/输出的完整路径见下文「步骤详解」。）

## 步骤详解

### ① SFT 数据采集：`generate_metamath_data.py`（用全量模型）

- **目的**：小模型尚不会解题，直接 RL 起点太低；用**全量** Qwen3.8-Flash-Next 对 MetaMathQA 逐题推理，只保留答对的样本，得到「模型真实分布内」的数学推理 SFT 数据。
- **输入**：全量模型 HF 路径 + 本地 MetaMathQA 数据集（jsonl/json/parquet 文件或目录均可，流式逐行加载，无 Hub 网络请求）。
- **输出**：单列 `messages` 的 parquet（user=题面模板 prompt，assistant=模型原始输出、缺 think 开头标签时补上），默认写到 `<output-dir>/train_sft_<模型目录名>.parquet`（中间产物 jsonl 同名 `.jsonl`），④的 SFT 脚本按该默认名读取。
- **命令**（8 卡，TP=8 + EP + MTP speculative decode，温度 0）：

  ```bash
  export DATA_ROOT="${DATA_ROOT:-${HF_HOME:-/root}}"
  ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  python examples/small_for_large/generate_metamath_data.py \
      --model ${DATA_ROOT}/models/Qwen3.8-Flash-Next \
      --dataset ${DATA_ROOT}/datasets/MetaMathQA \
      --output-dir ${DATA_ROOT}/datasets/metamath_qwen38 \
      --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
      --max-num-seqs 1024 \
      --cudagraph-capture-sizes 1,2,4,8,16,24,32,48,64,96,128,192,256,512,1024
  ```

- **关键参数**：
  - 判对：`math_verify` 等价判定（未安装时回退字符串归一化，等价的数学写法可能被误判为错、丢掉答对样本；建议先 `pip install math-verify`），从 `answer`/`response` 字段取 gold，从 `Answer: \boxed{}` 提取预测；
  - 断点续跑：`--progress`（默认 `<output-dir>/train_progress.json`）+ `--chunk`（默认 1024）分块推理、逐块落盘；
  - 并行：默认 TP=8、EP 开启（总卡数 = TP×PP×DP），8 卡单实例；
  - MTP speculative decode：`--speculative-config '{"method":"mtp","num_speculative_tokens":3}'` 用模型自带 MTP draft 加速 decode；开 MTP 时 ACL graph 数过多易触发 EE1023（notify 资源耗尽），须显式限制 `--cudagraph-capture-sizes` 并用 `--max-num-seqs` 封顶并发序列数。
- **双实例加速（可选）**：单实例 TP=8 只占 8 卡，A3 单机 16 卡可按样本区间切分同时起两个实例跑满整机，完成后合并 jsonl、免加载模型统一转 parquet。MetaMathQA 共约 39.5 万条，前 20 万条给实例 A、其余给实例 B；两实例用不同 `--output-dir`，进度文件互不干扰、断点续跑各自独立；分片 jsonl 无需单独转换，末尾 `--convert-only` 一次完成：

  ```bash
  export DATA_ROOT="${DATA_ROOT:-${HF_HOME:-/root}}"

  # 实例 A：卡 0-7，前 200000 条
  ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  python examples/small_for_large/generate_metamath_data.py \
      --model ${DATA_ROOT}/models/Qwen3.8-Flash-Next \
      --dataset ${DATA_ROOT}/datasets/MetaMathQA \
      --end 200000 --skip-convert \
      --output-dir ${DATA_ROOT}/datasets/metamath_qwen38/shardA \
      --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
      --max-num-seqs 1024 \
      --cudagraph-capture-sizes 1,2,4,8,16,24,32,48,64,96,128,192,256,512,1024 &

  # 实例 B：卡 8-15，第 200000 条到数据集末尾
  ASCEND_RT_VISIBLE_DEVICES=8,9,10,11,12,13,14,15 \
  python examples/small_for_large/generate_metamath_data.py \
      --model ${DATA_ROOT}/models/Qwen3.8-Flash-Next \
      --dataset ${DATA_ROOT}/datasets/MetaMathQA \
      --start 200000 --skip-convert \
      --output-dir ${DATA_ROOT}/datasets/metamath_qwen38/shardB \
      --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
      --max-num-seqs 1024 \
      --cudagraph-capture-sizes 1,2,4,8,16,24,32,48,64,96,128,192,256,512,1024 &

  wait

  # 合并 jsonl（按样本顺序 A→B），免加载模型直接转 parquet
  cat ${DATA_ROOT}/datasets/metamath_qwen38/shardA/train_sft_Qwen3.8-Flash-Next.jsonl \
      ${DATA_ROOT}/datasets/metamath_qwen38/shardB/train_sft_Qwen3.8-Flash-Next.jsonl \
      > ${DATA_ROOT}/datasets/metamath_qwen38/train_sft_Qwen3.8-Flash-Next.jsonl
  python examples/small_for_large/generate_metamath_data.py \
      --convert-only \
      --output ${DATA_ROOT}/datasets/metamath_qwen38/train_sft_Qwen3.8-Flash-Next.jsonl \
      --parquet-output ${DATA_ROOT}/datasets/metamath_qwen38/train_sft_Qwen3.8-Flash-Next.parquet
  ```

### ② 减层：`trim_safetensor_layers.py`

- **目的**：全量模型过大、无法单机验证，减到 12 层；PLE、MTP、QSA 交替等完整结构保留，使小模型尽可能是全模型行为的忠实缩影。
- **输入**：全量 HF checkpoint 目录（safetensors + config.json）。
- **输出**：`${DATA_ROOT}/models/Qwen3.8-Flash-Next-12layer-ple-mtp`，即 12 层 HF checkpoint（权重重映射到连续 0..11、重分片、config 手术完成），也是③的 SFT 脚本直接读取的路径。
- **命令**（在持有全量 checkpoint 的环境、仓库根 `vime/` 下执行）：

  ```bash
  export DATA_ROOT="${DATA_ROOT:-${HF_HOME:-/root}}"
  python3 examples/small_for_large/trim_safetensor_layers.py \
      --model_dir ${DATA_ROOT}/models/Qwen3.8-Flash-Next \
      --out_dir  ${DATA_ROOT}/models/Qwen3.8-Flash-Next-12layer-ple-mtp \
      --keep-layers "0,1,2,3,40-47" \
      --write_skipped
  ```

- **关键参数**：
  - `--keep-layers`：显式保留原始层号清单（0 基），优先级最高。实际使用 `"0,1,2,3,40-47"` = 前部 4 层（含 PLE 层，原始索引 1）+ 尾部 8 层，共 12 层，与 `MODEL_ARGS_NUM_LAYERS=12` 一致；全模型 48 层为 12 个 `[GDN,GDN,GDN,QSA]` 4 层组（组尾 QSA），`0-3` 与 `40-47` 均为原封完整组（尾段同时覆盖 lm_head 期望的输出分布）；
  - `--write_skipped`：额外落盘 `skipped_keys.txt`，便于审计被裁掉的 tensor；
  - `--num_layers` + `--keep-strategy head|tail|even`：不指定清单时的策略选层（tail 最接近 lm_head 期望的分布，续训最易恢复）；
  - `--keep-layer-type gdn|qsa`：只在该层型候选池内选层；
  - `--exclude-mtp`：默认 MTP 原样保留并校验 `mtp.layers.*` 与 `mtp_num_hidden_layers` 一致，传此开关才去掉 MTP；
  - `--max_shard_size_gb`：流式重分片上限；PLE 表 ~102GB 整体保留，任何包含它的切片都无法先集齐再重分片，必须流式。
- **config 手术**（脚本自动完成）：`num_hidden_layers` 改为保留数；`layer_types` 重切片到重映射后的层号；1 基 `ple_layer_ids` 重映射（PLE 层被丢弃时同步剔除其 n-gram 表）；tokenizer 等 asset 按白名单拷贝。

### ③ 第一轮 SFT（openhermes）：`run-qwen3.8-flash-next-12layer-npu-sft.sh`

- **目的**：减层后残差流错位、输出乱码；在 OpenHermes-2.5 上冷启动，恢复到能输出通顺语言。
- **输入**：权重 `${DATA_ROOT}/models/Qwen3.8-Flash-Next-12layer-ple-mtp`（②的产物）；数据 `${DATA_ROOT}/datasets/OpenHermes-2.5/openhermes2_5.parquet`。
- **输出**：`${DATA_ROOT}/checkpoints/Qwen3.8-Flash-Next-12layer-sft-openhermes-hf/`（`--save-hf` 产物，供④继续训练）。
- **命令**：

  ```bash
  SFT_STAGE=openhermes bash examples/small_for_large/run-qwen3.8-flash-next-12layer-npu-sft.sh
  ```

- **关键参数**（两轮 SFT 共用，随 `SFT_STAGE` 切换）：
  - SFT 语义：`--rollout-function-path vime.rollout.sft_rollout.generate_rollout`、`--loss-type sft_loss --calculate-per-token-loss --loss-mask-type qwen3_5`、`--input-key messages`、`--disable-compute-advantages-and-returns --debug-train-only`；
  - 并行（16 卡）：TP=2 + sequence-parallel、PP=2、EP=4、alltoall dispatcher、recompute full/uniform/1、`--micro-batch-size 1 --use-dynamic-batch-size --max-tokens-per-gpu 9216`、`--actor-num-gpus-per-node 16`；
  - 优化器：adam lr 1e-5 cosine（min 1e-6、warmup 0.1）、distributed optimizer + cpu offload + d2h/h2d overlap + precision-aware；
  - GDN（NPU）：`--qwen-gdn-implementation fused_tp --qwen-gdn-backend fla_npu`、`--attention-backend flash`、`--model-name qwen4_exp`；
  - 保存：`--save-interval 10000 --no-save-optim --no-load-optim`；
  - 日志：`tee` 到 `${DATA_ROOT}/vime_qwen38_flash_next_npu_12layer_sft_${SFT_STAGE}.log`；
  - 脚本若无 `RAY_API_SERVER_ADDRESS` 会自起 ray head（`--resources '{"NPU": 16}'`），再经 `ray job submit` 在仓库根运行 `train.py`。

### ④ 第二轮 SFT（metamath）：仍用 `run-qwen3.8-flash-next-12layer-npu-sft.sh`

- **目的**：在③恢复语言能力的基础上，用①的答对样本继续训练，使模型从「能输出通顺语言」变为「能解决数学问题」，为 RL 提供有意义的初始策略。
- **输入**：权重 `${DATA_ROOT}/checkpoints/Qwen3.8-Flash-Next-12layer-sft-openhermes-hf`（③的 `--save-hf` 输出）；数据 `${DATA_ROOT}/datasets/metamath_qwen38/train_sft_Qwen3.8-Flash-Next.parquet`（①的产物）。
- **输出**：`${DATA_ROOT}/checkpoints/Qwen3.8-Flash-Next-12layer-sft-metamath-hf/`。
- **命令**：

  ```bash
  SFT_STAGE=metamath bash examples/small_for_large/run-qwen3.8-flash-next-12layer-npu-sft.sh
  ```

- 其余参数与③相同（同一脚本，仅 `SFT_CKPT`/`SFT_DATA` 随 stage 切换）。

### ⑤ RL 验证：`run-qwen3.8-flash-next-12layer-npu.sh`

- **目的**：加载④产出的权重做 GSM8K GRPO，验证减层模型在 vime 上 RL 有效。
- **验收标准**：raw_reward 正常（非零、随训练推进变化）、actor/ref logprob diff 正常、GSM8K eval 曲线随训练步数上升。
- **输入**：权重 `${DATA_ROOT}/checkpoints/Qwen3.8-Flash-Next-12layer-sft-metamath-hf`（④的 `--save-hf` 产物；`--hf-checkpoint`/`--load`/`--ref-load` 三处同值）；数据 `${DATA_ROOT}/datasets/gsm8k/train.parquet`（训练）、`${DATA_ROOT}/datasets/gsm8k/test.parquet@[0:250]`（eval）。
- **输出**：`${DATA_ROOT}/checkpoints/Qwen3.8-Flash-Next-12layer_vime_npu_hf/`（`--save-interval 25`），日志 `${DATA_ROOT}/vime_qwen38_flash_next_npu_12layer.log`。
- **命令**（直接加载④的 `--save-hf` 产物 `${DATA_ROOT}/checkpoints/Qwen3.8-Flash-Next-12layer-sft-metamath-hf/`）：

  ```bash
  bash examples/small_for_large/run-qwen3.8-flash-next-12layer-npu.sh
  ```
- **关键参数**：
  - rollout：`--rm-type math`、`--n-samples-per-prompt 8`、`--rollout-batch-size 32`、`--global-batch-size 256`、`--num-rollout 200`、`--rollout-max-response-len 2048`、`--rollout-temperature 1`、`--use-rollout-routing-replay`（MoE 路由重放）；
  - eval：`--eval-interval 50`、`--n-samples-per-eval-prompt 16`、`--eval-max-response-len 16384`；
  - GRPO：`--eps-clip 0.2 --eps-clip-high 0.28`、`--disable-grpo-std-normalization`、KL/entropy 系数 0；
  - 优化器：adam lr 1e-6 constant + cpu offload + precision-aware；
  - 推理引擎：`--rollout-num-gpus 8 --rollout-num-gpus-per-engine 8`、`--vllm-enable-expert-parallel --vllm-data-parallel-size 2`（rollout 共 8 卡、单引擎组 + DP=2，即每副本 TP=4；另 8 卡用于训练）、`--vllm-gpu-memory-utilization 0.5`、cudagraph 捕获尺寸 `1 2 4 8 $(seq 16 8 256)`、`--vllm-additional-config '{"weight_nz_mode":0}'`；
  - 训练侧与③④相同的 GDN/并行骨架（`fused_tp` + `fla_npu`、TP2/SP/PP2/EP4 等）。

## 一键复现

```bash
export DATA_ROOT="${DATA_ROOT:-${HF_HOME:-/root}}"

# ① 全量模型采集 MetaMathQA（8 卡）
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
python examples/small_for_large/generate_metamath_data.py \
    --model ${DATA_ROOT}/models/Qwen3.8-Flash-Next \
    --dataset ${DATA_ROOT}/datasets/MetaMathQA \
    --output-dir ${DATA_ROOT}/datasets/metamath_qwen38 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
    --max-num-seqs 1024 \
    --cudagraph-capture-sizes 1,2,4,8,16,24,32,48,64,96,128,192,256,512,1024

# ② 减层（在全量 checkpoint 所在环境）
python3 examples/small_for_large/trim_safetensor_layers.py \
    --model_dir ${DATA_ROOT}/models/Qwen3.8-Flash-Next \
    --out_dir  ${DATA_ROOT}/models/Qwen3.8-Flash-Next-12layer-ple-mtp \
    --keep-layers "0,1,2,3,40-47" \
    --write_skipped

# ③ 第一轮 SFT（乱码 → 通顺语言）
SFT_STAGE=openhermes bash examples/small_for_large/run-qwen3.8-flash-next-12layer-npu-sft.sh

# ④ 第二轮 SFT（通顺语言 → 会解数学题）
SFT_STAGE=metamath bash examples/small_for_large/run-qwen3.8-flash-next-12layer-npu-sft.sh

# ⑤ RL 验证（直接加载④的 ${DATA_ROOT}/checkpoints/Qwen3.8-Flash-Next-12layer-sft-metamath-hf 产物）
bash examples/small_for_large/run-qwen3.8-flash-next-12layer-npu.sh
```
