# vime CI on Buildkite

Buildkite runs the always-on CPU jobs and the manual GPU-suite gate for vime.

The always-on steps live in [`pipeline.yml`](./pipeline.yml) and run on every
admitted CUDA build (PRs labeled `ready` and configured branch builds):

| Step | Purpose | Queue (machine) |
|---|---|---|
| `pre-commit` | pre-commit gate | `small_cpu_queue_premerge` (r6in.large) |
| `plugin-contracts` | plugin contracts and CPU tests (27 files) | `medium_cpu_queue_premerge` (r6in.4xlarge) |
| `agent-adapter` | agent adapter tests (4 files) | `small_cpu_queue_premerge` |
| `upstream-sync-cpu` | mechanically synchronized upstream CPU tests | `medium_cpu_queue_premerge` |
| `utils` | utils tests (`pytest tests/utils`) | `medium_cpu_queue_premerge` |

The four test steps depend on the pre-commit gate. Each suite runs its files
sequentially inside one step because these queues boot a fresh EC2 instance
per job — a per-file matrix would be mostly boot + pip-install time.
Most always-on CPU steps use the standard `python:3.11` image and install their
lightweight dependencies at runtime. `upstream-sync-cpu` uses `VIME_CI_IMAGE`
(defaulting to `vllm/vime:latest`) because the synchronized GLM and checkpoint
tests import the image-pinned Megatron stack even though they do not allocate a GPU.

## Setting up Buildkite

Use the [platform setup](README-PR-CI.md) for native label triggers and suite
selection. `ready` starts CUDA, `amd-test` starts AMD, and `npu-test` starts
NPU. Each platform keeps its own checks; labels stay on the PR across pushes.

## GPU suites

The GPU suites are behind a **block step** (`:rocket: Run GPU test suites?`):
click it in the Buildkite UI, multi-select the suites (`short`,
`vllm-config`, `megatron`, `vime-customized`, `precision`, `ckpt`), and the follow-up step
generates one job per test via [`gpu_suites.py`](./gpu_suites.py) — the same
`gpu_lock_exec.py` + `docker run` invocations used by the GPU jobs, including
the per-test `VIME_TEST_USE_DEEPEP` / `VIME_TEST_USE_FP8_ROLLOUT` /
`VIME_TEST_ENABLE_EVAL` combos.

The block uses `blocked_state: passed`, so a build whose CPU steps are green
reports a passing commit status even if nobody unblocks the GPU gate.

For sync validation, always select all six suites.  The REST unblock payload
wraps the selection in `fields`, for example `{"fields": {"gpu-suites": "short\nvllm-config\nmegatron\nvime-customized\nprecision\nckpt"}}`.

GPU jobs run on the shared **`mithril-h100-pool`** queue, following the same
pattern vllm-omni uses for it: each job is a Kubernetes pod (agent-stack-k8s
`kubernetes` plugin) on an H100 SXM node, with GPUs allocated via
`nvidia.com/gpu` limits (1 to 8), a memory-backed `/dev/shm`, and the node's
`/mnt/hf-cache` mounted as `HF_HOME`. vime tests `hf download` their models at
startup, so a warm HF cache is all they need. `WANDB_API_KEY` is not wired up
yet; runs report without wandb until it's added (e.g. as a k8s secret in the
pod spec).

Set `VIME_CI_IMAGE` to an immutable candidate digest for image-backed jobs;
otherwise they use `vllm/vime:latest`. Do not update `latest` before merge.
For an explicitly scoped rerun, `VIME_CI_TESTS` selects space-separated exact test filenames within the selected suites, retaining every configuration of each file; unset runs the full selected suites.

## Keeping it in sync

The test lists live in `pipeline.yml` and `gpu_suites.py`; update both together
when adding or removing suites.
