# Delta Weight Sync

Delta weight sync keeps non-colocated rollout engines up to date by shipping only the bytes
that changed between two syncs, instead of a full checkpoint each time. It targets large-model
training/inference disaggregation across clusters or datacenters, where writing the whole actor
every sync is the dominant cost.

Two transports are available: `disk` for shared-storage and cross-cluster deployments, and
`sparse` for online transfer through the selected Accelerator: sparse NCCL on CUDA/ROCm
GPUs and sparse HCCL on Ascend NPUs. Both trainer and rollout must use the same
accelerator backend; this does not bridge CUDA trainers to NPU receivers.
Sparse transfer sends every checkpoint coordinate when establishing a baseline.
While that baseline is valid, each update sends only changed coordinates.

For disk transport, the trainer publishes each sync as a canonical HF checkpoint
directory; the engine's `pull_weights` worker RPC (shipped in vime's vllm patch) fans the
apply out to **every host the engine spans** and verifies it, then the engine reloads the
patched local checkpoint through the **ordinary** `update_weights_from_disk` adapter. vime
only ever talks to one endpoint per engine, so multi-node serving and external rollout engines
need nothing extra on the vime side.

## Configuration

Sparse transfer (GPU and NPU):

Sparse transfer **does not currently support** PPO critic training (`--advantage-estimator ppo` enables both the critic and training offload).

This path uses vLLM's sparse NCCL engine on GPU and vLLM-Ascend's sparse HCCL engine on NPU.
The shared updater selects trainer init info and the receiver backend through Accelerator;
CUDA processes do not import the Ascend runtime.
VIME exports weights into HF checkpoint coordinates, tracks shard snapshots,
gathers changed entries in a consistent order, and manages update versions.
Full export and sparse coordinate conversion use the same `convert_to_hf()` rules.

Coordinate conversion requires dense temporary buffers and output scans;
temporary memory can grow with TP size. Supported weights are unquantized
floating-point tensors with value-preserving conversion. Draft/MTP weights
are unsupported. Validate sparse reconstruction against full export when
adding a model layout.

```bash
--update-weight-mode delta
--update-weight-transport sparse
--update-weight-delta-batch-diff 32
--update-weight-delta-batch-gather 32
```

Use `sparse` on both platforms. Accelerator selects the vLLM backend and the
matching trainer init info. Set `VIME_ACCELERATOR=cuda` or `VIME_ACCELERATOR=npu`
to select the platform explicitly, or let Accelerator detect it.
For compatibility, the CLI accepts `sparse_nccl` on GPU and `sparse_hccl` on NPU.
It checks the platform and converts the name to `sparse` before training starts.
When using `--vllm-config`, omit `weight_transfer_config` from server group overrides
to use automatic selection. An explicit `backend` must match the one selected by
Accelerator or startup will fail.

The installed vLLM must provide `SparseNCCLTrainerInitInfo`,
`SparseNCCLTrainerWeightTransferEngine.send_weight_chunk`, and the sparse
checkpoint loader; NPU additionally requires the corresponding vLLM-Ascend engine.

This path requires non-colocated, unquantized floating-point rollout weights (ND format on NPU) and inference
PP=1 and prefill-context-parallel size 1, with EPLB disabled. Configure `--vllm-pipeline-parallel-size 1`.
The receiver handles TP/DP/EP loading; inference PP>1 is rejected before
communication initialization. Training-side PP/TP/EP export remains supported.

The script `scripts/run-qwen3-30B-A3B-sparse-hccl.sh` uses training
TP2/PP2/EP2 and rollout TP2/PP1/EP2, on four training plus two rollout NPUs.
Set `DATA_ROOT` to the directory containing `weights/` and `datasets/`, and load
the NPU environment before running the script.
VIME moves the indices and values to the communicator device, makes them contiguous,
and validates the patches before calling the native trainer engine.

Disk transport configuration:

```bash
--update-weight-mode delta
--update-weight-transport disk
--update-weight-disk-dir /shared/fs/delta-updates
--update-weight-local-checkpoint-dir /local/nvme/rollout-ckpt
--update-weight-delta-encoding xor          # or: overwrite
--update-weight-delta-checksum xxh3-128     # or: blake3, adler32
```

Table 1: Disk delta transport flags and their roles.

| Flag | Role |
|---|---|
| `--update-weight-disk-dir` | Shared filesystem directory the trainer publishes deltas to and the rollout hosts read from. |
| `--update-weight-local-checkpoint-dir` | Host-local (e.g. NVMe) full HF checkpoint that `pull_weights` keeps in sync. The initial full publication establishes its baseline; later deltas apply in place, and a new full publication replaces it. |
| `--update-weight-delta-encoding` | On-disk delta encoding: `xor` (default) or `overwrite`. |
| `--update-weight-delta-checksum` | Per-tensor integrity checksum: `xxh3-128` (default), `blake3`, or `adler32`. |

Deltas are always zstd-compressed (level 1); profiling showed it dominates lz4 / gzip / snappy / brotli on both wire size and decompress speed for this data, so it is not a knob.

## How it works

### Sparse transfer

The first update uses Seed, and subsequent updates use Diff while the baseline is valid.
On reconnection, VIME resumes Diff only if an explicit
suspension preserved a valid baseline, the rollout engines have the same actor IDs
in the same order, and the trainer and every engine still report the saved weight
version. If any check fails or an engine's version cannot be read, the next update
uses a full Seed. An update that may have applied only partially also requires a
full Seed. Both Seed and Diff use the same Publish and Apply steps.

1. **Seed.** Export all current training weights in HF format. Publish and Apply
   use the complete checkpoint coordinates and target values to overwrite all worker
   weights. After sending the seed, capture local shard snapshots as the baseline
   for later diffs.
2. **Diff.** On later updates, compare current training shards with their snapshots
   bitwise. Convert changed positions and values into HF checkpoint coordinates
   using the same conversion rules as full export.
3. **Publish.** For Diff entries, first gather variable-length payloads to rank zero
   in a consistent directory order. For either Seed or Diff, rank zero validates
   bounds, duplicate indices and NaNs, normalizes device and
   contiguity, and splits payloads by the byte budget. The sender publishes metadata
   through `send_weight_chunk` and runs receive RPCs and NCCL/HCCL broadcasts concurrently.
4. **Apply.** Rollout workers receive the checkpoint coordinates and target values
   broadcast through NCCL/HCCL in Publish. The checkpoint loading path uses the model's
   native loader to map these updates to each worker's TP shards and local experts,
   then overwrites the corresponding weights in place with the received values,
   including zeros.

Wire indices are int32; each checkpoint tensor must contain fewer than `2**31`
elements. The receiver requires full-shape NaN staging. Seed sends both indices
and values, so it uses more wire bytes than a dense values-only transfer.

The gather byte budget bounds aggregate receive scratch across trainer ranks.
Oversized slots are split into element ranges. Input delta buffers, merged return
values, local conversion probes and receiver staging are outside this budget;
it is not a bound on total weight-update peak memory.

### Disk transport

1. **Seed.** The first sync, including after trainer recovery or an engine replacement,
   publishes a full HF checkpoint from the trainer's current weights. It captures the CPU
   snapshot from those exact tensors and reloads every engine before generation resumes.
   The version exceeds every existing version directory, including an update whose reply
   was lost. Existing versions are retained; restarting does not delete the stream.
2. **Publish.** On every later sync the trainer diffs each gathered HF tensor against the
   snapshot, encodes and compresses the change, and writes a new version directory
   `weight_v{N:06d}/` under `--update-weight-disk-dir`. The directory is a canonical HF
   checkpoint — `model-NNNNN.safetensors` files holding the compressed diff tensors plus a
   `model.safetensors.index.json` (tensor name → file) carrying the apply metadata — so the
   artifact is portable, not tied to the trainer's parallelism layout. The snapshot is then
   advanced to the new values for the next diff.
3. **Pull.** The trainer calls `pull_weights` on each engine. Inside the engine the request is
   broadcast to every rank on every node; each host applies the new version's delta into its
   local checkpoint in place (a per-host file lock collapses co-located ranks to one apply).
   The apply is parallelized across tensors and verified per-tensor (see Integrity); the call
   only reports success once **every host** holds a checksum-verified checkpoint.

   `pull_weights` is not delta-specific: each published version is self-describing, and a
   version that is an ordinary full HF checkpoint (no delta metadata in its index) is pulled by
   copying it as-is — resetting the chain, so a fresh host joining late seeds from the newest
   full version instead of replaying every delta, and older deltas can be pruned. vime's
   full-mode disk sync uses exactly this when `--update-weight-local-checkpoint-dir` is set.
4. **Reload.** The engines reload the patched local checkpoint through the vanilla
   `update_weights_from_disk` path — the weight-loading code never sees the delta format.

The snapshot and the engines start from the same published HF bytes, including when the
trainer restored a newer model than `--hf-checkpoint`. Megatron→HF conversion differences
(such as trimmed embedding / LM-head padding) therefore do not corrupt the next delta.

## Encodings

Both encodings are byte-level and dtype-blind, so the same path works for quantized checkpoints.
The engine reads the choice from each version's index metadata.

- **`xor`** (default): writes `new ^ old`. Smallest wire and fastest to apply (sequential,
  cache-friendly; the unchanged bytes are zeros the compressor crushes). It is an involution,
  so it must be applied **exactly once** against the correct base — applying it twice reverts.
- **`overwrite`**: writes the changed positions and their new absolute values. Larger on the
  wire and a less cache-friendly scattered apply, but **idempotent**: re-applying it (or
  finishing a partially-applied delta) converges to the same state regardless of how many times
  it runs. Use it when re-applicability matters more than wire size.

## Integrity

The trainer stores a per-tensor checksum of each tensor's new state in the version. After
applying, every host recomputes the checksum and **raises on any mismatch** — the failure
propagates through the `pull_weights` response, so a corrupt delta or a wrong base fails loud
instead of serving bad weights. The apply also refuses to run out of order: a version only
applies on top of its declared base version.

`--update-weight-delta-checksum` selects the algorithm. The checksum is not the apply bottleneck
(the apply is decompress + XOR bound), so this is a digest-property choice, not a speed one:
`xxh3-128` (default) is the widest fast non-cryptographic digest; `blake3` is cryptographic, for
untrusted storage; `adler32` is for interop with systems that expect it.

## Shared-filesystem visibility hooks

On a POSIX shared filesystem (NFS, Lustre, …) no extra step is needed. Object-store-backed
mounts that need an explicit publish/refresh to make writes visible across hosts can supply two
optional hooks, loaded by import path — no vendor-specific code lives in vime or vllm:

- `--custom-update-weight-post-write-path` (vime, trainer side): called after a version's files are
  written, before the engines are told to read it (e.g. upload pending writes to the backing object store).
  Signature: `hook(args, version_dir, rollout_engines)`.
- `--vllm-custom-pull-weights-pre-read-hook` (vllm server arg, engine side): called on each host
  inside the engine before `pull_weights` reads the delta directory (e.g. refresh the mount's view).
  Signature: `hook(delta_dir, target_version)`.
