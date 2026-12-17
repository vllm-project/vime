# GCU (燧原)

⚠️ 在燧原 GCU 上运行 vime 遇到问题时，欢迎在
[vllm-project/vime](https://github.com/vllm-project/vime/issues) 提交 issue。

## 简介

vime 内置 `gcu` 加速器后端，用于燧原 GCU 设备。GCU 运行时（`torch_gcu`）把设备挂在
`torch.cuda` 命名空间下，因此设备字符串（`cuda:0` 等）以及 Megatron 训练与 vLLM
rollout 的代码路径都与 CUDA 后端共用。

只有与 NVIDIA 主机不同的部分被覆写：集合通信走 ECCL 而不是 NCCL，设备通过
`TOPS_VISIBLE_DEVICES` 选择，CUDA 专属的可选算子与 NVML 亲和性关闭。

## 环境要求

* 燧原 GCU 主机，已安装驱动与配套的 `torch_gcu` 运行时（支持 GCU 的 PyTorch 加
  `torch_gcu`、ECCL、`triton_gcu`）。
* 支持 GCU 的 Megatron-LM / TransformerEngine 训练栈。这些库的厂商适配层在 vime 之外
  安装；vime 侧无需打补丁。
* 用于训练 actor 与 rollout engine 的 `ray`。

## 环境变量

GCU 软件栈通过环境变量激活。启动训练前设置；它们属于设备运行时，不属于 vime。

| 变量 | 取值 | 不设置时的后果 |
| --- | --- | --- |
| `VIME_ACCELERATOR` | `gcu` | 可省略：能看到 GCU 设备时会自动选中；建议在运行脚本里显式设置 |
| `TOPS_VISIBLE_DEVICES` | 可见 GCU 编号，如 `0,1,2,3,4,5,6,7` | 与 GPU 主机上不设可见性变量时的默认行为相同 |
| `ENFLAME_ENABLE_AUTO_MIGRATION` | `1` | 厂商对 Megatron / TransformerEngine 的适配层不加载，`import megatron.core` 失败 |
| `TORCHGCU_INDUCTOR_ENABLE` | `1` | Megatron 的 `jit_fuser`（`torch.compile`）在第一个被编译的算子上报 `InductorError: AssertionError: Device gcu not supported` |
| `ECCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME` | 节点的 RDMA / 主机网口 | 进程组建不起来 |

## 后端选择

```bash
export VIME_ACCELERATOR=gcu
```

该环境变量可省略：能看到 GCU 设备且 `torch_gcu` 可导入时会自动选中。

选中后 `vime.utils.accelerator.get_accelerator()` 返回 `GCUAccelerator`:

```python
from vime.utils import accelerator

accelerator.get_accelerator().name                 # "gcu"
accelerator.device_type()                          # "cuda"
accelerator.process_group_backend()                # "eccl"
accelerator.weight_update_backend()                # "eccl"
accelerator.visible_devices_env_key()              # "TOPS_VISIBLE_DEVICES"
```

## 与 CUDA 后端的差异

* 集合通信走 ECCL 而不是 NCCL，包括 colocate 下 actor→rollout 的权重更新进程组。
* 设备通过 `TOPS_VISIBLE_DEVICES` 选择。serving 子进程的可见性变量会被同步替换，
  使 engine 及其 worker 与 trainer 看到同一组卡。
* 无 NVML，`supports("nvml_affinity")` 返回 `False`（与其它非 CUDA 后端一样，该能力
  目前只声明，vime 里还没有读取它的调用点）。
* 分布式权重传输后端命名为 `eccl`（与它走的集合通信一致），其 trainer init info
  取自 GCU 侧 vLLM 包里的 `vllm.distributed.weight_transfer.eccl_engine`；colocate 的
  `ipc` 传输与 CUDA 侧相同。
* CUDA 专属的可选算子由 GCU 栈不提供，`supports(...)` 返回 `False`:
  `triton_kernels`、`vllm_fp8_utils`、`cuda_int4_extension`、`strict_fp32_logits`。
* 参数直接在设备上初始化（`requires_cpu_initialization` 为 `False`）。

## 训练

模型定义、并行切分、权重转换都与 CUDA 侧相同。导出上面的环境变量，然后按可见 GCU 数量
启动 Ray、照 GPU 主机的方式运行 `train.py`；现有的 Qwen3-4B 启动脚本
（`scripts/run-qwen3-4B.sh`）与 GCU 的差别只在这些环境变量和设备可见性上。

```bash
export VIME_ACCELERATOR=gcu
export TOPS_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
```

GCU 平台沿用 Ray 原生的 GPU 资源名，因此 `ray start --num-gpus` 传的是设备数量，
而不是自定义资源名。

## 状态

后端选择、ECCL 进程组、`TOPS_VISIBLE_DEVICES` 映射与 capability 取值由
`tests/test_accelerator.py` 与 `tests/utils/test_gcu_backend.py` 中的 CPU 单元测试覆盖，
并在 8× 燧原 L600 主机上（`torch 2.13.0+cpu` + `torch_gcu`）做过核对。GCU 上的 GRPO
启动脚本与完整训练暂不在本次改动范围内。
