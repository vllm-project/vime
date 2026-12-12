# Delta 权重同步

Delta 权重同步只发送两次同步之间发生变化的字节，而不是每次都写一份完整 checkpoint，以此让非 colocate 的 rollout engine 保持最新。它面向大模型、跨集群或跨数据中心的训推解耦场景——这种场景下每次都写整份 actor 权重是主要开销。

它支持两条传输路径：`disk` 面向跨集群共享存储，`sparse` 通过 Accelerator 选择在线传输后端：
CUDA/ROCm GPU 使用 sparse NCCL，Ascend NPU 使用 sparse HCCL。训练端和 rollout 端
必须使用同一类 Accelerator；这不是 CUDA 与 NPU 间的异构直连。稀疏传输在建立基准时发送全部 checkpoint 坐标。
只要该基准仍然有效，每次更新就只发送变化的坐标。

对于 disk transport，训练端把每次同步发布为一份 canonical HF checkpoint 目录；engine 的 `pull_weights` worker RPC（随 vime 的 vllm patch 提供）把 apply 扇出到 **engine 覆盖的每一个 host** 并校验，随后 engine 通过 `update_weights_from_disk` 适配接口调用原生 reload RPC，加载打过补丁的本地 checkpoint。vime 对每个 engine 只与一个端点通信，所以多节点 serving 和外部 rollout engine 在 vime 侧都不需要任何额外支持。

## 配置

稀疏传输（GPU 与 NPU）：

稀疏传输 **暂不支持** PPO critic 训练（`--advantage-estimator ppo` 会自动启用 critic 和训练 offload）。

GPU 使用 vLLM 的 sparse NCCL 引擎，NPU 使用 vLLM-Ascend 的 sparse HCCL 引擎。
共享 updater 通过 Accelerator 选择训练端初始化信息与 rollout 接收后端，GPU 路径不会导入 Ascend runtime。
VIME 将权重导出为 HF checkpoint
坐标，维护分片快照，按一致顺序汇聚变化项，并管理更新版本。全量导出和稀疏坐标转换
使用相同的 `convert_to_hf()` 规则。

坐标转换需要稠密临时缓冲和输出扫描，临时内存可能随 TP 大小增长。支持未量化的浮点权重，
转换需保持元素值不变；不支持 draft/MTP 权重。新增模型布局时，应验证稀疏重建与全量
导出的结果一致。

```bash
--update-weight-mode delta
--update-weight-transport sparse
--update-weight-delta-batch-diff 32
--update-weight-delta-batch-gather 32
```

两个平台都使用 `sparse`。Accelerator 自动探测平台，也可以通过 `VIME_ACCELERATOR=cuda`
或 `VIME_ACCELERATOR=npu` 显式指定。旧脚本仍可在 GPU 上传入 `sparse_nccl`，在 NPU 上传入
`sparse_hccl`。CLI 会检查名称是否匹配当前平台，匹配后统一转换为 `sparse`。
使用 `--vllm-config` 时，建议省略各服务组的 `weight_transfer_config`。
如果显式指定，`backend` 必须与 Accelerator 选择的后端一致，否则启动前会报错。

vLLM 依赖需包含 `SparseNCCLTrainerInitInfo`、`SparseNCCLTrainerWeightTransferEngine.send_weight_chunk`
及 sparse checkpoint loader；NPU 还需对应的 vLLM-Ascend 引擎。

该路径要求非 colocate、未量化浮点 rollout 权重（NPU 为 ND 格式）、关闭 EPLB，
以及推理 PP=1、prefill-context-parallel size=1；
设置 `--vllm-pipeline-parallel-size 1`。接收端支持 TP/DP/EP，推理 PP>1
在建组前明确拒绝。训练侧仍支持 PP/TP/EP 权重导出。

脚本 `scripts/run-qwen3-30B-A3B-sparse-hccl.sh` 使用训练 TP2/PP2/EP2、
推理 TP2/PP1/EP2，四张训练卡加两张推理卡。设置 `DATA_ROOT` 指向包含
`weights/` 和 `datasets/` 的目录，运行前加载 NPU 环境。VIME 将索引和值移到通信设备，
使其在内存中连续，并在调用原生训练端引擎前校验补丁。

磁盘传输配置：

```bash
--update-weight-mode delta
--update-weight-transport disk
--update-weight-disk-dir /shared/fs/delta-updates
--update-weight-local-checkpoint-dir /local/nvme/rollout-ckpt
--update-weight-delta-encoding xor          # 或: overwrite
--update-weight-delta-checksum xxh3-128     # 或: blake3, adler32
```

表 1：磁盘 delta 传输参数及其作用。

| 参数 | 作用 |
|---|---|
| `--update-weight-disk-dir` | 训练端发布 delta、rollout host 读取 delta 的共享文件系统目录。 |
| `--update-weight-local-checkpoint-dir` | host 本地（如 NVMe）的完整 HF checkpoint，由 `pull_weights` 保持同步。首次完整发布建立基准，后续 delta 原地 apply，新的完整发布则整份替换。 |
| `--update-weight-delta-encoding` | 磁盘上的 delta 编码：`xor`（默认）或 `overwrite`。 |
| `--update-weight-delta-checksum` | 逐 tensor 完整性 checksum：`xxh3-128`（默认）、`blake3` 或 `adler32`。 |

delta 始终用 zstd（level 1）压缩；profiling 显示对这类数据它在 wire 大小和解压速度上都优于 lz4 / gzip / snappy / brotli，所以不做成可配置项。

## 工作原理

### 稀疏传输

首次更新执行 Seed，后续更新在基准有效时执行 Diff。
重连时，只有显式挂起时保存了有效基准、rollout 引擎的 actor ID 及顺序均未变化，
且训练端和每个引擎的权重版本仍与保存的版本一致，VIME 才会复用基准并继续执行 Diff。
若任一条件不满足，或无法读取某个引擎的版本，下一次更新就执行全量 Seed。
如果一次更新可能只应用了部分权重，也必须重新执行全量 Seed。Seed 和 Diff 共用 Publish 和 Apply 两步。

1. **Seed。** 将当前所有训练权重导出为 HF 格式。Publish 和 Apply 使用全部 checkpoint 坐标
   及目标值覆盖每个 worker 的全部权重。发送 Seed 后，保存本地分片快照，作为后续差分的基准。
2. **Diff。** 后续更新对当前训练分片与 snapshot 做 bitwise diff，使用与全量导出相同的转换规则，
   将变化位置及其值转换为 HF checkpoint 坐标和值。
3. **Publish。** 对 Diff 生成的变化项，先按一致目录执行变长 gather，聚合到 rank0。
   rank0 对 Seed 或 Diff 的 payload 检查边界、重复索引和 NaN，转到通信设备并连续化，按字节预算分片。
   sender 通过 `send_weight_chunk` 发布 metadata，并发启动接收 RPC 与 NCCL/HCCL broadcast。
4. **Apply。** rollout worker 通过 NCCL/HCCL 接收 Publish 阶段广播的 checkpoint 坐标与目标值。
   checkpoint 加载路径调用模型原生 loader，将这些更新映射到各 worker 的 TP 分片与本地专家，
   再用收到的目标值原地覆盖对应权重，零值也会写入。

wire 索引使用 int32，单个 checkpoint tensor 的元素数必须小于 `2**31`。
接收端需要完整形状的 NaN staging；首轮 Seed 同时传输索引和值，wire 大于仅发送值的 dense 传输。

gather 字节预算限制所有训练 rank 的接收缓冲区总量，超大 slot 按元素范围分块。
调用方 delta 缓冲区、返回的合并结果、本地转换探针及接收端 staging 不计入此预算；
它不是整个权重更新过程的峰值内存上限。

### 磁盘传输

1. **Seed。** 首次同步，以及训练端恢复或替换 engine 后的首次同步，会从训练端当前权重发布完整 HF checkpoint，并从同一批 tensor 捕获 CPU snapshot。所有 engine 加载成功后才恢复生成。版本号高于目录中所有已有版本，包括已经写盘但丢失应答的更新；重启不会删除旧版本流。
2. **Publish。** 之后每次同步，训练端把每个 gather 出的 HF tensor 与 snapshot 做 diff，编码、压缩，写到 `--update-weight-disk-dir` 下的新版本目录 `weight_v{N:06d}/`。该目录是一份 canonical HF checkpoint——`model-NNNNN.safetensors` 文件装着压缩后的 diff tensor，外加 `model.safetensors.index.json`（tensor 名 → 文件）承载 apply 元数据——所以这个产物是可移植的，不绑定训练端的并行 layout。随后 snapshot 推进到新值，供下次 diff。
3. **Pull。** 训练端对每个 engine 调用 `pull_weights`。engine 内部把请求广播到每个节点的每个 rank；每个 host 把新版本的 delta 原地 apply 进它的本地 checkpoint（host 级文件锁把同 host 的多个 rank 合并成一次 apply）。apply 在 tensor 之间并行，并逐 tensor 校验（见"完整性"）；只有**每一个 host** 都持有校验通过的 checkpoint，该调用才报告成功。

   `pull_weights` 并不绑定 delta：每个发布的版本是自描述的。若某个版本是一份普通的完整 HF
   checkpoint（index 中没有 delta 元数据），pull 就直接整份拷贝——同时重置链条，因此晚加入的
   新 host 从最近的完整版本 seed，而不必回放全部 delta，旧的 delta 也可以被清理。vime 的
   full 模式 disk 同步在设置了 `--update-weight-local-checkpoint-dir` 时正是走这条路径。
4. **Reload。** engine 通过原生 `update_weights_from_disk` 路径 reload 打过补丁的本地 checkpoint——权重加载代码从不接触 delta 格式。

snapshot 与 engine 都以同一份已发布的 HF 字节为基准，即使训练端恢复的是比 `--hf-checkpoint` 更新的模型也成立。因此，Megatron→HF 转换中的差异（例如 embedding / LM head 被裁掉的 vocab padding 行）不会破坏下一次 delta。

## 编码

两种编码都是字节级、与 dtype 无关的，所以量化 checkpoint 也走同一条路径。engine 从每个版本的 index 元数据读取所用编码。

- **`xor`**（默认）：写 `new ^ old`。wire 最小、apply 最快（顺序访问、对 cache 友好；未变化的字节是 0，被压缩器压到极小）。它是一个对合（involution），所以必须**恰好对正确的 base apply 一次**——apply 两次会还原。
- **`overwrite`**：写变化的位置及其新的绝对值。wire 更大、apply 是对 cache 不友好的分散写，但**幂等**：重复 apply（或把部分 apply 的 delta 补完）无论执行多少次都收敛到同一状态。当“可重复 apply”比 wire 大小更重要时用它。

## 完整性

训练端把每个 tensor 新状态的逐 tensor checksum 存进版本里。apply 之后每个 host 重新计算 checksum，**任何不匹配都会 raise**——失败会通过 `pull_weights` 的响应传回，所以损坏的 delta 或错误的 base 会直接报错失败，而不会把坏权重提供出去。apply 还拒绝乱序执行：一个版本只会在它声明的 base 版本之上 apply。

`--update-weight-delta-checksum` 选择算法。checksum 不是 apply 的瓶颈（apply 受解压 + XOR 限制），所以这是一个 digest 属性的选择，而非速度选择：`xxh3-128`（默认）是最宽的快速非加密 digest；`blake3` 是加密 digest，用于不可信存储；`adler32` 用于与期望它的系统互操作。

## 共享文件系统可见性 hook

在 POSIX 共享文件系统（NFS、Lustre……）上不需要额外步骤。对于需要显式 commit/refresh 才能让写入跨 host 可见的对象存储挂载，可以提供两个可选 hook（通过 import 路径加载——vime 和 vllm 里都不存在任何厂商特定代码）：

- `--custom-update-weight-post-write-path`（vime，训练端）：在一个版本的文件写完之后、通知 engine 读取之前调用（例如把待写入数据上传到底层对象存储）。签名：`hook(args, version_dir, rollout_engines)`。
- `--vllm-custom-pull-weights-pre-read-hook`（vllm server 参数，engine 端）：在每个 host 上、`pull_weights` 读取 delta 目录之前于 engine 内部调用（例如刷新挂载视图）。签名：`hook(delta_dir, target_version)`。
