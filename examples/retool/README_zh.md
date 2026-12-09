# Retool：从 SFT 到 RL
本示例 **(Retool)** 演示了如何使用 retool 功能进行带工具调用的语言模型生成。

## 概述
Retool 示例提供了：

- 带时间和内存限制的 Python 代码执行
- 工具注册表，用于管理可用工具
- 与语言模型生成的集成
- 工具使用的奖励计算

执行器仅提供有限的代码检查和子进程资源限制；这些检查可以被绕过，不能隔离恶意代码。执行不可信代码需要独立的操作系统级沙箱，privileged NPU 容器不能视为安全沙箱。

## 文件说明
- `generate_with_retool.py`：主生成函数，支持工具调用
- `tool_sandbox.py`：工具执行与安全管理
- `sft_data_processing.py`：处理 SFT 数据集
- `rl_data_preprocess.py`：将 DAPO RL 数据集转换为 prompt/label JSONL
- `retool_qwen3_4b_sft.sh`：启动 SFT 训练
- `retool_qwen3_4b_rl.sh`：启动 RL 训练
- `requirements.txt`：本示例的额外依赖

## 奖励设计
RL 奖励函数（`generate_with_retool.reward_func`）在数学正确性奖励的基础上采用了**工具感知的奖励塑形**策略：

| 答案 | 是否使用工具 | 奖励值 | 说明 |
|------|-------------|--------|------|
| ✅ 正确 | 否 | 1.0 | 纯推理——理想情况 |
| ✅ 正确 | 是 | 1.0 + min(0.2, 轮次 × 0.05) | 有效工具使用的额外奖励（上限 0.2） |
| ❌ 错误 | 否 | 0.0 | 中性——模型未尝试使用工具 |
| ❌ 错误 | 是 | min(0.1, 轮次 × 0.02) | 小额正奖励以鼓励探索 |

该设计鼓励模型在 RL 训练早期**探索工具调用**，同时避免模型通过偏好工具调用而非正确答案来进行奖励投机。随着训练推进和准确率提升，正确性奖励将占主导，工具奖励变为辅助项。

## 使用方法
### 1. 环境搭建
```bash
git clone -b main https://github.com/vllm-project/vime.git
cd vime
docker build -f docker/Dockerfile.npu -t vime-ascend:latest .
```

```bash
# 更新 vime 镜像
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

进入容器后，从仓库根目录安装本示例的额外依赖：

```bash
cd /root/vime
pip install -r examples/retool/requirements.txt
```

### 2. 下载
```bash
# SFT 部分，你也可以直接使用后续模型进行 RL 而跳过 SFT。
hf download --repo-type dataset JoeYing/ReTool-SFT  --local-dir /path/to/ReTool-SFT
hf download Qwen/Qwen3-4B-Instruct-2507 --local-dir /path/to/Qwen3-4B-Instruct-2507

# RL 部分
hf download --repo-type dataset zhuzilin/dapo-math-17k --local-dir /path/to/dapo-math-17k
hf download --repo-type dataset zhuzilin/aime-2024  --local-dir /path/to/aime-2024
# 如果你想跳过 SFT，可下载我们的 SFT 模型
hf download font-info/qwen3-4b-sft-SGLang-RL --local-dir /path/to/qwen3-4b-sft
```

### 3. 数据预处理
```bash
cd /root/vime
DATASET_PATH=/path/to/ReTool-SFT python3 examples/retool/sft_data_processing.py
```

### 4. SFT
在空闲的 16 张 NPU 上，从仓库根目录运行。通过环境变量指定路径；
`OUTPUT_DIR` 下分别保存 `torch_dist/` 和 `hf/`。
```bash
cd /root/vime
MODEL_PATH=/path/to/Qwen3-4B-Instruct-2507 \
DATASET_PATH=/path/to/ReTool-SFT OUTPUT_DIR=/path/to/retool-sft \
bash examples/retool/retool_qwen3_4b_sft.sh
```

### 5. RL

ReTool 自行渲染工具模板，需要未格式化的输入。启动脚本不启用 `--apply-chat-template`；若全局已启用该选项，在评估数据集配置中设置 `apply_chat_template: false`。输入支持纯文本或 user/assistant 消息列表，可包含一条开头的 system 消息。

```bash
cd /root/vime
MODEL_PATH=/path/to/retool-sft/hf \
DATASET_PATH=/path/to/dapo-math-17k EVAL_DATA_PATH=/path/to/aime-2024/aime-2024.jsonl \
OUTPUT_DIR=/path/to/retool-rl \
bash examples/retool/retool_qwen3_4b_rl.sh
```
