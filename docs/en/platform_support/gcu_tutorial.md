# GCU (Enflame)

⚠️ If you encounter problems running vime on Enflame GCU, feel free to open an
issue on [vllm-project/vime](https://github.com/vllm-project/vime/issues).

## Introduction

vime ships a built-in `gcu` accelerator backend for Enflame GCU devices. The
GCU runtime (`torch_gcu`) exposes devices through the `torch.cuda` namespace,
so device strings (`cuda:0`, ...) and the Megatron training and vLLM rollout
code paths are shared with the CUDA backend.

Only the parts that differ from an NVIDIA host are overridden: collectives run
over ECCL instead of NCCL, devices are selected with `TOPS_VISIBLE_DEVICES`,
and the CUDA-only optional kernels and NVML affinity are disabled.

## Requirements

* An Enflame GCU host with the driver and the matching `torch_gcu` runtime
  (GCU-enabled PyTorch plus `torch_gcu`, ECCL, `triton_gcu`).
* A GCU-enabled Megatron-LM / TransformerEngine stack for training. The vendor
  adaptation layer for those libraries is installed outside vime; no vime-side
  patch is required.
* `ray` for the training actors and rollout engines.

## Environment variables

The GCU software stack is activated through environment variables. Set them
before launching training; they belong to the device runtime, not to vime.

| Variable | Value | Effect when unset |
| --- | --- | --- |
| `VIME_ACCELERATOR` | `gcu` | Optional: auto-detection selects the backend when a GCU device is visible. Set it explicitly in a run script |
| `TOPS_VISIBLE_DEVICES` | visible GCU indices, e.g. `0,1,2,3,4,5,6,7` | Same default as an unset CUDA visibility variable on a GPU host |
| `ENFLAME_ENABLE_AUTO_MIGRATION` | `1` | The vendor adaptation layer for Megatron / TransformerEngine is not loaded, `import megatron.core` fails |
| `TORCHGCU_INDUCTOR_ENABLE` | `1` | Megatron's `jit_fuser` (`torch.compile`) raises `InductorError: AssertionError: Device gcu not supported` at the first compiled op |
| `ECCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME` | the node's RDMA / host interface | Process groups cannot be created |

## Selecting the backend

```bash
export VIME_ACCELERATOR=gcu
```

The variable is optional: when a GCU device is visible and `torch_gcu` is
importable, auto-detection selects the backend as well.

`vime.utils.accelerator.get_accelerator()` then returns `GCUAccelerator`:

```python
from vime.utils import accelerator

accelerator.get_accelerator().name                 # "gcu"
accelerator.device_type()                          # "cuda"
accelerator.process_group_backend()                # "eccl"
accelerator.weight_update_backend()                # "eccl"
accelerator.visible_devices_env_key()              # "TOPS_VISIBLE_DEVICES"
```

## Differences from the CUDA backend

* Collectives use ECCL instead of NCCL, including the process group used by
  the colocated actor-to-rollout weight update.
* Devices are selected through `TOPS_VISIBLE_DEVICES`. The visibility variable
  of a serving subprocess is replaced accordingly, so the engine and its
  workers see the same card set as the trainer.
* NVML based affinity queries are unavailable, so `supports("nvml_affinity")`
  answers `False` (the capability is declared but, as for the other non-CUDA
  backends, not yet read by any vime call site).
* The distributed weight transfer is named `eccl`, matching the collective it
  runs over, and its trainer init info comes from
  `vllm.distributed.weight_transfer.eccl_engine` in the GCU vLLM
  distribution; the colocated `ipc` transfer is unchanged from CUDA.
* CUDA-only optional kernels are not provided by the GCU stack and report
  `supports(...) is False`: `triton_kernels`, `vllm_fp8_utils`,
  `cuda_int4_extension`, `strict_fp32_logits`.
* Parameters are initialized on the device (`requires_cpu_initialization` is
  `False`).

## Training

The model definition, the parallel layout and the weight conversion are the
same as on CUDA. Export the environment variables above, then start Ray with
the visible GCU device count and run `train.py` the same way as on a GPU host;
the existing Qwen3-4B launcher (`scripts/run-qwen3-4B.sh`) only differs in
those variables and in the device mask.

```bash
export VIME_ACCELERATOR=gcu
export TOPS_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
```

The GCU platform keeps Ray's native GPU resource name, so `ray start --num-gpus`
takes the device count rather than a custom resource.

## Status

Backend selection, the ECCL process groups, the `TOPS_VISIBLE_DEVICES`
mapping and the capability answers are covered by the CPU unit tests in
`tests/test_accelerator.py` and `tests/utils/test_gcu_backend.py`, and were
checked on an 8x Enflame L600 host running `torch 2.13.0+cpu` with
`torch_gcu`. A GRPO launcher and a full training run on GCU are not part of
this change yet.
