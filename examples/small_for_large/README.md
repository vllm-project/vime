# Small-for-Large Validation: Qwen3.8-Flash-Next Layer Trimming → Two-Stage SFT → RL Validation (Atlas A3 · Ascend NPU)

[English](https://github.com/vllm-project/vime/blob/main/examples/small_for_large/README.md) | [简体中文](https://github.com/vllm-project/vime/blob/main/examples/small_for_large/README_zh.md)

This directory is a complete walkthrough of the "validate on a small model, infer for the large one" approach applied to Qwen3.8-Flash-Next (GDN + QSA hybrid MoE): the full model does not fit on a single machine and cannot host cheap RL iteration, so we first trim it down to 12 layers (keeping the full PLE / MTP / QSA structure intact) and run the whole "data generation → layer trimming → two-stage SFT → RL" loop on a single 16-card Atlas A3 (Ascend NPU) machine. Because the trimmed model is isomorphic to the full model in both architecture and the training/inference path, end-to-end results on the small model serve as a leading indicator for full-model experiments.

## Preparation

### 1. Setup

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

### 2. Download

```bash
export DATA_ROOT="${DATA_ROOT:-${HF_HOME:-/root}}"

# (1) Full model (the training-start weights for ① inference and ② trimming;
#     the 12-layer model is ②'s output and needs no download)
hf download Qwen/Qwen3.8-Flash-Next --local-dir ${DATA_ROOT}/models/Qwen3.8-Flash-Next

# (2) Datasets
hf download --repo-type dataset teknium/OpenHermes-2.5 --local-dir ${DATA_ROOT}/datasets/OpenHermes-2.5
hf download --repo-type dataset meta-math/MetaMathQA --local-dir ${DATA_ROOT}/datasets/MetaMathQA
hf download --repo-type dataset zhuzilin/gsm8k --local-dir ${DATA_ROOT}/datasets/gsm8k
```

### 3. Data Conversion

③ expects OpenHermes-2.5 as a single `messages`-column (OpenAI message format) parquet at `${DATA_ROOT}/datasets/OpenHermes-2.5/openhermes2_5.parquet`; convert it with `convert_openhermes.py` (role mapping human→user, gpt→assistant, system→system, same as in [SFT Qwen3-4B-Base](https://github.com/vllm-project/vime/blob/main/docs/en/examples/qwen3-4b-base-openhermes.md)):

```bash
export DATA_ROOT="${DATA_ROOT:-${HF_HOME:-/root}}"
python examples/small_for_large/convert_openhermes.py \
    --dataset ${DATA_ROOT}/datasets/OpenHermes-2.5 \
    --output ${DATA_ROOT}/datasets/OpenHermes-2.5/openhermes2_5.parquet
```

## Directory Contents

| File | Purpose | Step |
| --- | --- | --- |
| `convert_openhermes.py` | Converts OpenHermes-2.5 into a `messages`-column parquet (③'s input) | Preparation |
| `generate_metamath_data.py` | Runs the full model over MetaMathQA, keeps only correctly answered samples, and writes an SFT parquet | ① Data generation |
| `trim_safetensor_layers.py` | Trims layers from an HF safetensors directory + streaming re-sharding (config surgery for layer_types / ple_layer_ids / MTP) | ② Layer trimming |
| `run-qwen3.8-flash-next-12layer-npu-sft.sh` | SFT on the trimmed model; `SFT_STAGE` switches between the openhermes / metamath rounds | ③④ Two-stage SFT |
| `run-qwen3.8-flash-next-12layer-npu.sh` | GSM8K GRPO on the trimmed model, validating that RL works | ⑤ RL validation |

Upstream dependencies (not in this directory):

- `scripts/models/qwen3.8-flash-next-12layer.sh`: MODEL_ARGS shared by both SFT rounds and RL (`MODEL_ARGS_NUM_LAYERS=12`, sourced from `scripts/models/qwen3.8-flash-next.sh`);
- `train.py` (repo root): both run scripts `cd` to the repo root and run it via `ray job submit`, so they locate the repo regardless of the directory they are launched from.

Path conventions: **`DATA_ROOT` defaults to `${HF_HOME:-/root}` — that is, `${HF_HOME}` when it is set, otherwise `/root`**. Under `${DATA_ROOT}`, `models/` holds training-start weights, `checkpoints/` holds training outputs, and `datasets/` holds datasets. The run scripts apply the same default, and the ①/② commands below include the matching `export DATA_ROOT="${DATA_ROOT:-${HF_HOME:-/root}}"`.

## Model (Full vs Trimmed)

| Item | Full | Trimmed (this example) |
| --- | --- | --- |
| Layers | 48 (`--num-layers` default 48) | 12 (including the PLE layer) |
| Structure | alternating GDN / QSA (`layer_types`); MoE: 512 experts topk 10 + shared experts, hidden 2560, 24-head GQA (2 KV groups), vocab 248320, rotary base 1e7 | same, only fewer layers; `layer_types` re-sliced to the kept layers |
| PLE | original layer index 1 (0-based) is the GDN+PLE layer carrying a ~102GB host n-gram table | kept (the table travels wholesale — the dominant disk/host-memory cost) |
| MTP | model-level `mtp.*` draft layers (1 QSA draft layer + hyper_connection_mixer) | kept as-is (only `--exclude-mtp` removes it) |

## Pipeline

The main line is the serial pipeline ①→②→③→④→⑤; ① uses the **full** model to prepare math-reasoning data for ④, and from ② on everything runs on the trimmed model.

| Step | Script | Input | Output | Effect |
| --- | --- | --- | --- | --- |
| ① Data generation | `generate_metamath_data.py` | full model + local MetaMathQA | `datasets/metamath_qwen38/train_sft_Qwen3.8-Flash-Next.parquet` | keep only samples the full model answers correctly |
| ② Layer trimming | `trim_safetensor_layers.py` | full HF checkpoint (48 layers) | `models/Qwen3.8-Flash-Next-12layer-ple-mtp` | 12-layer slice keeping the full PLE/MTP structure |
| ③ SFT round 1 | `run-qwen3.8-flash-next-12layer-npu-sft.sh` (`SFT_STAGE=openhermes`) | ② weights + `datasets/OpenHermes-2.5/openhermes2_5.parquet` | `checkpoints/Qwen3.8-Flash-Next-12layer-sft-openhermes-hf/` | garbled output → fluent language |
| ④ SFT round 2 | `run-qwen3.8-flash-next-12layer-npu-sft.sh` (`SFT_STAGE=metamath`) | ③ weights + ① data | `checkpoints/Qwen3.8-Flash-Next-12layer-sft-metamath-hf/` | fluent language → solves math problems |
| ⑤ RL validation | `run-qwen3.8-flash-next-12layer-npu.sh` (GSM8K GRPO) | ④ weights (`checkpoints/Qwen3.8-Flash-Next-12layer-sft-metamath-hf`) + `datasets/gsm8k/` | `checkpoints/Qwen3.8-Flash-Next-12layer_vime_npu_hf/` | raw_reward sane · logprob diff sane · eval curve rising |

(Paths in the table are relative to `${DATA_ROOT}`; full input/output paths for each step are in "Step Details" below.)

## Step Details

### ① SFT Data Generation: `generate_metamath_data.py` (with the full model)

- **Purpose**: the trimmed model cannot solve problems yet, so starting RL directly would be too low a baseline; run the **full** Qwen3.8-Flash-Next over MetaMathQA question by question, keep only correctly answered samples, and obtain math SFT data from within the model's true distribution.
- **Input**: full-model HF path + a local MetaMathQA dataset (a jsonl/json/parquet file or directory; loaded row by row in streaming fashion, no Hub network requests).
- **Output**: a single-column `messages` parquet (user = templated problem prompt; assistant = raw model output, with the think opening tag added if missing), by default written to `<output-dir>/train_sft_<model-dir-name>.parquet` (intermediate jsonl of the same name with a `.jsonl` extension) — exactly the name the SFT script in ④ reads.
- **Command** (8 cards, TP=8 + EP + MTP speculative decode, temperature 0):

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

- **Key parameters**:
  - Correctness: `math_verify` equivalence check (falls back to string normalization when not installed, which can misjudge mathematically equivalent forms as wrong and drop correct samples; install with `pip install math-verify`); gold taken from the `answer`/`response` fields, prediction extracted from `Answer: \boxed{}`;
  - Resumable: `--progress` (default `<output-dir>/train_progress.json`) + `--chunk` (default 1024) chunked inference with per-chunk flushing;
  - Parallelism: TP=8 and EP enabled by default (total devices = TP×PP×DP), one 8-card instance;
  - MTP speculative decode: `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'` speeds up decoding with the model's own MTP draft; with MTP enabled, too many ACL graphs easily triggers EE1023 (notify resources exhausted), so `--cudagraph-capture-sizes` must be limited explicitly and `--max-num-seqs` must cap concurrent sequences.
- **Dual-instance speedup (optional)**: a single TP=8 instance uses only 8 cards; on a 16-card A3 machine you can run two instances on disjoint sample ranges to use the whole machine, then merge the jsonl files and convert to parquet once without loading the model. MetaMathQA has ~395K samples: the first 200K go to instance A, the rest to instance B; the two instances use different `--output-dir`s, so their progress files do not interfere and each resumes independently; shard jsonl files need no separate conversion — the final `--convert-only` pass does it once:

  ```bash
  export DATA_ROOT="${DATA_ROOT:-${HF_HOME:-/root}}"

  # Instance A: cards 0-7, first 200000 samples
  ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  python examples/small_for_large/generate_metamath_data.py \
      --model ${DATA_ROOT}/models/Qwen3.8-Flash-Next \
      --dataset ${DATA_ROOT}/datasets/MetaMathQA \
      --end 200000 --skip-convert \
      --output-dir ${DATA_ROOT}/datasets/metamath_qwen38/shardA \
      --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
      --max-num-seqs 1024 \
      --cudagraph-capture-sizes 1,2,4,8,16,24,32,48,64,96,128,192,256,512,1024 &

  # Instance B: cards 8-15, samples 200000 to the end of the dataset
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

  # Merge jsonl (sample order A→B), convert to parquet without loading the model
  cat ${DATA_ROOT}/datasets/metamath_qwen38/shardA/train_sft_Qwen3.8-Flash-Next.jsonl \
      ${DATA_ROOT}/datasets/metamath_qwen38/shardB/train_sft_Qwen3.8-Flash-Next.jsonl \
      > ${DATA_ROOT}/datasets/metamath_qwen38/train_sft_Qwen3.8-Flash-Next.jsonl
  python examples/small_for_large/generate_metamath_data.py \
      --convert-only \
      --output ${DATA_ROOT}/datasets/metamath_qwen38/train_sft_Qwen3.8-Flash-Next.jsonl \
      --parquet-output ${DATA_ROOT}/datasets/metamath_qwen38/train_sft_Qwen3.8-Flash-Next.parquet
  ```

### ② Layer Trimming: `trim_safetensor_layers.py`

- **Purpose**: the full model is too large to validate on a single machine, so trim it to 12 layers while keeping PLE, MTP, and the alternating QSA structure intact, making the small model as faithful a miniature of the full model as possible.
- **Input**: full-model HF checkpoint directory (safetensors + config.json).
- **Output**: `${DATA_ROOT}/models/Qwen3.8-Flash-Next-12layer-ple-mtp`, a 12-layer HF checkpoint (weights remapped to contiguous 0..11, re-sharded, config surgery done) — the exact path the SFT script in ③ reads.
- **Command** (run in the environment holding the full checkpoint, from the repository root `vime/`):

  ```bash
  export DATA_ROOT="${DATA_ROOT:-${HF_HOME:-/root}}"
  python3 examples/small_for_large/trim_safetensor_layers.py \
      --model_dir ${DATA_ROOT}/models/Qwen3.8-Flash-Next \
      --out_dir  ${DATA_ROOT}/models/Qwen3.8-Flash-Next-12layer-ple-mtp \
      --keep-layers "0,1,2,3,40-47" \
      --write_skipped
  ```

- **Key parameters**:
  - `--keep-layers`: explicit list of original layer indices to keep (0-based), highest priority. The value used here, `"0,1,2,3,40-47"` = 4 front layers (including the PLE layer at original index 1) + 8 tail layers, 12 in total, matching `MODEL_ARGS_NUM_LAYERS=12`; the 48-layer model consists of 12 `[GDN,GDN,GDN,QSA]` 4-layer groups (QSA at the group end), and both `0-3` and `40-47` are intact whole groups (the tail also covers the output distribution lm_head expects);
  - `--write_skipped`: additionally writes `skipped_keys.txt` for auditing dropped tensors;
  - `--num_layers` + `--keep-strategy head|tail|even`: layer selection when no explicit list is given (tail best matches the distribution lm_head expects and recovers most easily in continued training);
  - `--keep-layer-type gdn|qsa`: restrict the candidate pool to that layer type;
  - `--exclude-mtp`: by default MTP is kept and validated (`mtp.layers.*` vs `mtp_num_hidden_layers`); pass this flag to drop it;
  - `--max_shard_size_gb`: streaming re-sharding limit; the ~102GB PLE table travels wholesale, so any shard containing it can never be fully assembled before re-sharding — streaming is mandatory.
- **Config surgery** (done automatically by the script): `num_hidden_layers` set to the kept count; `layer_types` re-sliced to remapped layer indices; 1-based `ple_layer_ids` remapped (when a PLE layer is dropped, its n-gram table is dropped too); tokenizer and other assets copied by whitelist.

### ③ SFT Round 1 (openhermes): `run-qwen3.8-flash-next-12layer-npu-sft.sh`

- **Purpose**: after trimming, the residual stream is misaligned and outputs are garbled; cold-start on OpenHermes-2.5 to restore fluent language.
- **Input**: weights `${DATA_ROOT}/models/Qwen3.8-Flash-Next-12layer-ple-mtp` (②'s artifact); data `${DATA_ROOT}/datasets/OpenHermes-2.5/openhermes2_5.parquet`.
- **Output**: `${DATA_ROOT}/checkpoints/Qwen3.8-Flash-Next-12layer-sft-openhermes-hf/` (`--save-hf` artifact, consumed by ④).
- **Command**:

  ```bash
  SFT_STAGE=openhermes bash examples/small_for_large/run-qwen3.8-flash-next-12layer-npu-sft.sh
  ```

- **Key parameters** (shared by both SFT rounds, switched by `SFT_STAGE`):
  - SFT semantics: `--rollout-function-path vime.rollout.sft_rollout.generate_rollout`, `--loss-type sft_loss --calculate-per-token-loss --loss-mask-type qwen3_5`, `--input-key messages`, `--disable-compute-advantages-and-returns --debug-train-only`;
  - Parallelism (16 cards): TP=2 + sequence-parallel, PP=2, EP=4, alltoall dispatcher, recompute full/uniform/1, `--micro-batch-size 1 --use-dynamic-batch-size --max-tokens-per-gpu 9216`, `--actor-num-gpus-per-node 16`;
  - Optimizer: adam lr 1e-5 cosine (min 1e-6, warmup 0.1), distributed optimizer + cpu offload + d2h/h2d overlap + precision-aware;
  - GDN (NPU): `--qwen-gdn-implementation fused_tp --qwen-gdn-backend fla_npu`, `--attention-backend flash`, `--model-name qwen4_exp`;
  - Saving: `--save-interval 10000 --no-save-optim --no-load-optim`;
  - Logging: `tee` to `${DATA_ROOT}/vime_qwen38_flash_next_npu_12layer_sft_${SFT_STAGE}.log`;
  - If `RAY_API_SERVER_ADDRESS` is unset, the script starts its own ray head (`--resources '{"NPU": 16}'`), then runs `train.py` at the repo root via `ray job submit`.

### ④ SFT Round 2 (metamath): same `run-qwen3.8-flash-next-12layer-npu-sft.sh`

- **Purpose**: building on the language ability restored in ③, continue training on ①'s correctly-answered samples so the model goes from "fluent language" to "solves math problems", giving RL a meaningful initial policy.
- **Input**: weights `${DATA_ROOT}/checkpoints/Qwen3.8-Flash-Next-12layer-sft-openhermes-hf` (③'s `--save-hf` output); data `${DATA_ROOT}/datasets/metamath_qwen38/train_sft_Qwen3.8-Flash-Next.parquet` (①'s artifact).
- **Output**: `${DATA_ROOT}/checkpoints/Qwen3.8-Flash-Next-12layer-sft-metamath-hf/`.
- **Command**:

  ```bash
  SFT_STAGE=metamath bash examples/small_for_large/run-qwen3.8-flash-next-12layer-npu-sft.sh
  ```

- All other parameters are identical to ③ (same script; only `SFT_CKPT`/`SFT_DATA` switch with the stage).

### ⑤ RL Validation: `run-qwen3.8-flash-next-12layer-npu.sh`

- **Purpose**: load ④'s weights for GSM8K GRPO, validating that RL works on the trimmed model with vime.
- **Acceptance criteria**: raw_reward sane (non-zero, changing as training progresses), actor/ref logprob diff sane, GSM8K eval curve rising with training steps.
- **Input**: weights `${DATA_ROOT}/checkpoints/Qwen3.8-Flash-Next-12layer-sft-metamath-hf` (④'s `--save-hf` output; `--hf-checkpoint`/`--load`/`--ref-load` all set to it); data `${DATA_ROOT}/datasets/gsm8k/train.parquet` (train), `${DATA_ROOT}/datasets/gsm8k/test.parquet@[0:250]` (eval).
- **Output**: `${DATA_ROOT}/checkpoints/Qwen3.8-Flash-Next-12layer_vime_npu_hf/` (`--save-interval 25`), log `${DATA_ROOT}/vime_qwen38_flash_next_npu_12layer.log`.
- **Command** (loads ④'s `--save-hf` artifact directly from `${DATA_ROOT}/checkpoints/Qwen3.8-Flash-Next-12layer-sft-metamath-hf/`):

  ```bash
  bash examples/small_for_large/run-qwen3.8-flash-next-12layer-npu.sh
  ```

- **Key parameters**:
  - rollout: `--rm-type math`, `--n-samples-per-prompt 8`, `--rollout-batch-size 32`, `--global-batch-size 256`, `--num-rollout 200`, `--rollout-max-response-len 2048`, `--rollout-temperature 1`, `--use-rollout-routing-replay` (MoE routing replay);
  - eval: `--eval-interval 50`, `--n-samples-per-eval-prompt 16`, `--eval-max-response-len 16384`;
  - GRPO: `--eps-clip 0.2 --eps-clip-high 0.28`, `--disable-grpo-std-normalization`, KL/entropy coefficients 0;
  - Optimizer: adam lr 1e-6 constant + cpu offload + precision-aware;
  - Inference engine: `--rollout-num-gpus 8 --rollout-num-gpus-per-engine 8`, `--vllm-enable-expert-parallel --vllm-data-parallel-size 2` (one 8-card engine group with DP=2, i.e. TP=4 per replica; the other 8 cards serve training), `--vllm-gpu-memory-utilization 0.5`, cudagraph capture sizes `1 2 4 8 $(seq 16 8 256)`, `--vllm-additional-config '{"weight_nz_mode":0}'`;
  - Training side shares the GDN/parallel skeleton of ③④ (`fused_tp` + `fla_npu`, TP2/SP/PP2/EP4, etc.).

## Quick Reproduction

```bash
export DATA_ROOT="${DATA_ROOT:-${HF_HOME:-/root}}"

# ① Generate MetaMathQA data with the full model (8 cards)
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
python examples/small_for_large/generate_metamath_data.py \
    --model ${DATA_ROOT}/models/Qwen3.8-Flash-Next \
    --dataset ${DATA_ROOT}/datasets/MetaMathQA \
    --output-dir ${DATA_ROOT}/datasets/metamath_qwen38 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
    --max-num-seqs 1024 \
    --cudagraph-capture-sizes 1,2,4,8,16,24,32,48,64,96,128,192,256,512,1024

# ② Trim layers (in the environment holding the full checkpoint)
python3 examples/small_for_large/trim_safetensor_layers.py \
    --model_dir ${DATA_ROOT}/models/Qwen3.8-Flash-Next \
    --out_dir  ${DATA_ROOT}/models/Qwen3.8-Flash-Next-12layer-ple-mtp \
    --keep-layers "0,1,2,3,40-47" \
    --write_skipped

# ③ SFT round 1 (garbled output → fluent language)
SFT_STAGE=openhermes bash examples/small_for_large/run-qwen3.8-flash-next-12layer-npu-sft.sh

# ④ SFT round 2 (fluent language → solves math problems)
SFT_STAGE=metamath bash examples/small_for_large/run-qwen3.8-flash-next-12layer-npu-sft.sh

# ⑤ RL validation (loads ④'s checkpoints/Qwen3.8-Flash-Next-12layer-sft-metamath-hf artifact)
bash examples/small_for_large/run-qwen3.8-flash-next-12layer-npu.sh
```
