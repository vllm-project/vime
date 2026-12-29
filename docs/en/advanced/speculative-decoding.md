# Speculative Decoding

Speculative decoding is a key optimization for speeding up rollouts. Instead of having the expensive target model decode token by token during inference, a lightweight draft model first decodes ahead to produce several tokens, and then the target model verifies them in a batch.

## Accelerating Inference with Speculative Decoding

For models with MTP layers (e.g., GLM-4.7, DeepSeek-V3/R1), simply add:

```bash
--vllm-speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```

If you want to use a separately trained draft model (e.g., one trained with [SpecForge](https://docs.sglang.ai/SpecForge/)), set `model` in the same JSON:

```bash
--vllm-speculative-config '{"method":"eagle","num_speculative_tokens":3,"model":"/your/draft/model/path"}'
```

For detailed parameter meanings and configuration, see vLLM’s speculative decoding [documentation](https://docs.vllm.ai/en/latest/features/speculative_decoding/).

## Configure EAGLE in the interactive builder

In the homepage's **Serving** step, enable **EAGLE · Speculative decoding**. Choose the checkpoint's built-in MTP head where supported, or **Separate EAGLE head** and enter its checkpoint directory or Hugging Face model ID. The separate head must be compatible with the target model; an arbitrary smaller language model is not an EAGLE head. Make its weights accessible to every serving host.

The builder exports one vLLM `SpeculativeConfig`: `method="mtp"` for a supported built-in head or `method="eagle"` with `model` for a separate EAGLE head. Drafting depth $\gamma$ maps to `num_speculative_tokens=γ`. The default depth is 3 (4 for the GLM-5.3 recipe). These are starting settings, not measured optimal values. Attention backend selection follows the model and vLLM configuration.

The **Your little RL world** diagram shows all eight PD / HiCache / EAGLE combinations. PD separates prefill and decode engine pools and adds cache transfer. HiCache adds a CPU cache tier; in this recipe, PD attaches it only to prefill. EAGLE adds a draft head, candidate tokens, target verification and committed output. With EAGLE off, the target decodes one token per step. **Play a round** highlights these stages in order; the acceptance example is illustrative.

Managed deployments receive `--vllm-speculative-config` arguments in `experiment.sh`. External deployments must apply the corresponding `--speculative-config` arguments from `serving-reference.sh` when launching their engines. Training-side flags also enable vime's speculation metrics; they cannot reconfigure a running external engine. The draft path is retained locally and in the downloaded configuration, but omitted from share links. Switching target models clears it so a head is not accidentally reused for another target.

The builder configures inference. It does not enable online MTP or separate-head training. As the target changes during RL, monitor `spec_accept_rate`, `spec_accept_length` and rollout latency. Extra draft weights, verification buffers and hybrid recurrent-state snapshots also consume memory.

## Why verification is needed

[EAGLE](https://arxiv.org/abs/2401.15077) uses a lightweight head to propose candidates using target-model features. The target then verifies them. The probability argument below is the standard single-path rejection-sampling construction from [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318); it describes the ideal sampler, not a claim that every backend uses identical kernels.

At a fixed prefix, let $p(a)$ be the target distribution and $q(a)$ the draft distribution. For a proposed $a\sim q$, accept with probability

$$\alpha(a)=\min\left(1,\frac{p(a)}{q(a)}\right).$$

The accepted probability mass for token $a$ is $q(a)\alpha(a)=\min(p(a),q(a))$. Total rejection probability is

$$Z=1-\sum_a\min(p(a),q(a))=\sum_a[p(a)-q(a)]_+.$$

After rejection, draw a correction from $r(a)=[p(a)-q(a)]_+/Z$. Combining accepted and corrected mass gives

$$\Pr(\text{output}=a)=\min(p(a),q(a))+Zr(a)=p(a).$$

When $Z=0$, rejection never occurs. Apply the construction at successive accepted prefixes; after the first rejection, discard the remaining candidates and continue from the corrected prefix. If all candidates pass, an additional target token can be emitted. Thus the diagram marks an accepted prefix and a correction, rather than training directly on unchecked draft tokens.

For a simple cost model, let $A$ be the number of accepted draft tokens, $t_d$ the per-step draft cost, $t_v$ the batched target verification cost, and $t_o$ cache/scheduling overhead. If an ordinary target step costs $t_t$,

$$\text{speedup}\approx\frac{(\mathbb E[A]+1)t_t}{\gamma t_d+t_v+t_o}.$$

More draft steps help only when the additional accepted tokens repay the extra work. This is why the builder exposes depth and acceptance metrics rather than promising a fixed speedup.

## Online SFT for the Draft Model

As RL progresses, the sampling distributions of the draft and target models can drift apart. Fewer draft tokens pass verification, and speculative decoding can even yield negative returns.

vime currently supports online training of the MTP layers during RL, updating the draft model in sync with training to consistently improve sampling speed. See the related rationale in this [blog](https://www.notion.so/jiajunli-guapisolo/Power-Up-Speculative-Decoding-In-Reinforcement-Learning-2a92d24a293b802d9c73dbae429e581e). Use it as follows:

```bash
--mtp-num-layers 1
--enable-mtp-training
--mtp-loss-scaling-factor 0.2
```

And note that this requires a torch dist checkpoint with the MTP weight, you need to add `--mtp-num-layers 1` during the checkpoint conversion from huggingface to torch dist.

## Training an External Draft Model

vime can train a separately exported speculative draft model online while RL runs, so the draft follows the moving Target instead of staying at the checkpoint it was trained on. The pipeline is algorithm-agnostic; `--draft-algorithm` currently supports `eagle3`, `dspark`, and `dflash2`.

During collection the Actor captures selected Target layer hidden states, the final hidden state entering the LM Head, tokens, positions and the loss mask in the same forward pass that computes reference log-probs, using forward hooks. Samples are versioned by Target weight version, moved to Actor rank 0, and trained with a short optimizer loop between rollouts. After each update the Draft weights are published into the running rollout engines through the draft weight-update session; engines are not restarted.

```text
rollout engines ──tokens / logprobs──► Actor reference-logprob forward
                                             │ forward hooks (selected Target layers)
                                             ▼
                                     DraftFeatureCollector
                                             │ DraftFeatureSample
                                             │ + target_weight_version
                                             ▼
                           VersionedFeatureQueue (Actor rank 0)
                                             │ take(batch)
                                             ▼
                         ExternalDraftTrainer (collate → loss → step)
                                             │ draft_version
                                             ▼
                         prepare_publish_snapshot() (filter + sort)
                                             │
                                             ▼
               draft weight-update session ──► live rollout engines
```

| Stage | Trigger | Input | Output / side effect |
|---|---|---|---|
| Collect | every `--draft-collect-interval` rollouts | hidden states from the reference forward, tokens, mask | versioned samples enter the Actor-rank-0 queue |
| Train | every `--draft-train-interval` rollouts, if this round collected | queued samples of the current Target version | N optimizer steps; `draft_version` increments |
| Publish | every `--draft-publish-interval` rollouts, if training succeeded | the result of `prepare_publish_snapshot()` | atomic Draft replacement inside the engines |
| Save | every `--draft-save-interval` rollouts or the last round | model / optimizer / scheduler state | `draft_latest.pt`, restored automatically on the next start |

Target-owned Draft weights follow the collected Target version. At collection time the Actor exports the pre-update Target LM Head and, when input and output embeddings are not tied, the Target input embedding. The trainer refreshes the frozen `lm_head` / `verifier_lm_head` heads (EAGLE3 only refreshes `verifier_lm_head`) and the frozen `embed_tokens` from that same snapshot. For tied targets such as Qwen3-4B, the LM Head snapshot is also the input embedding and is reused without a second export. Reduced-vocabulary DSpark applies `t2d` row selection only to the heads; `embed_tokens` always receives the full Target embedding.

Training logs report two acceptance-length estimates under `draft/train_*`: `expected_accept_length` comes from Speculators' `accept_len_sum/_total` (the unary analytical TV-overlap estimate), and `greedy_accept_length` comes from `eal_sum/_total` (greedy accepted length, including the verifier's bonus token). For DSpark, `eal` is the unary top-1 greedy acceptance; for DFlash2, Speculators replaces it with the candidate selector's greedy acceptance, counting only positions whose target is in the unary top-k candidate set, so it tracks the selector alongside the unary estimate. Both are training-time proxies, not rollout acceptance.

### Quick start

```bash
--enable-external-draft-training
--draft-algorithm dflash2
--draft-model-path /path/to/draft
--draft-checkpoint-path /path/to/draft-checkpoints
--vllm-speculative-config '{"method":"dflash","model":"/path/to/draft","num_speculative_tokens":7}'
--update-weight-mode full
--update-weight-transport nccl
```

- `--draft-model-path` and the `model` field in `--vllm-speculative-config` must identify the same checkpoint: training reads config and weights from the former, the engines load the Draft from the latter.
- the speculative method must be the serving implementation of the algorithm: `eagle` / `eagle3`, `dspark`, `dflash`. A mismatch fails fast at startup.
- disaggregated rollout only (`--colocate` is rejected), Megatron training backend, `PP=CP=VPP=1`;
- lossless speculative acceptance (typical / top-k samplers are rejected), otherwise the Draft learns from a biased Target;
- Draft training currently runs on Actor rank 0 only; sharded / multi-rank Draft training is a separate follow-up;
- mutually exclusive with inline MTP training (`--enable-mtp-training`), `--keep-old-actor`, `--release-train`, and routing replay.

### Parameter reference

#### Switches and model

| Parameter | Default | Applies to | Meaning |
|---|---|---|---|
| `--enable-external-draft-training` | off | all | master switch; requires `--draft-model-path` and `--vllm-speculative-config` |
| `--draft-algorithm` | `eagle3` | all | `eagle3` / `dspark` / `dflash2` |
| `--draft-model-path` | required | all | initial Draft checkpoint, local directory or HF ID; must equal the speculative config's `model` |
| `--draft-model-factory-path` | empty | custom | import path of `callable(args, device)`; not needed by built-in algorithms |
| `--draft-target-embedding-path` | `--hf-checkpoint` | all | Target checkpoint used to initialize the Draft embedding; frozen embeddings are re-synced to each Target version during collection |
| `--draft-target-embedding-key` | `model.embed_tokens.weight` | all | key read from the Target checkpoint for the embedding |
| `--draft-vocab-mapping-path` | empty | reduced vocab | `t2d` / `d2t` mapping file; DFlash2 requires the full vocabulary and does not need it |
| `--draft-freeze-embeddings` | frozen | all | pass `--no-draft-freeze-embeddings` to train the embedding; a trainable embedding is no longer overwritten by the per-version Target sync |
| `--draft-num-nodes` | 1 | compatibility | deprecated and ignored |
| `--draft-num-gpus-per-node` | 1 | compatibility | deprecated and ignored |

#### Feature collection

| Parameter | Default | Applies to | Meaning |
|---|---|---|---|
| `--draft-feature-layer-ids` | inferred from the checkpoint | all | vLLM capture layer ids, comma-separated or JSON: `0` is the embedding output and `k` is the output after the k-th Target decoder block; negative values count from the end. eagle3 must match the checkpoint's `eagle_aux_hidden_state_layer_ids`; dspark / dflash2 read `aux_hidden_state_layer_ids` or `target_layer_ids` |
| `--draft-collect-interval` | 1 | all | collect every N rollouts, decided by `(rollout_id + 1) % N == 0` |
| `--draft-collection-sample-rate` | 1.0 | all | per-sample inclusion probability, deterministic hash, in `(0, 1]` |
| `--draft-max-samples-per-rollout-per-dp` | 16 | all | sample cap per rollout and per DP rank |
| `--draft-max-tokens-per-rollout-per-dp` | 16384 | all | token cap per rollout and per DP rank |
| `--draft-hidden-window-mode` | `front` | all | `front` starts the window at the end of the prompt; `random` picks the offset by hash |
| `--draft-hidden-window-tokens` | 512 | all | window row cap per sample |
| `--draft-random-seed` | 1234 | all | hash seed for sampling and window offsets |

#### Training schedule and optimizer

| Parameter | Default | Applies to | Meaning |
|---|---|---|---|
| `--draft-train-interval` | 1 | all | run training every N rollouts |
| `--draft-train-steps-per-trigger` | 10 | all | optimizer steps per training trigger |
| `--draft-batch-size-per-gpu` | 4 | all | samples per step; the queue is cycled when there are fewer |
| `--draft-learning-rate` | 1e-5 | all | AdamW learning rate |
| `--draft-weight-decay` | 0.0 | all | AdamW weight decay |
| `--draft-lr-scheduler-type` | `constant` | all | `constant` / `cosine` |
| `--draft-lr-warmup-steps` | 0 | all | linear warmup steps |
| `--draft-lr-total-steps` | 0 | cosine | total steps; 0 estimates it as `num_rollout / train_interval * steps_per_trigger` |
| `--draft-max-grad-norm` | 1.0 | all | gradient clipping threshold |
| `--draft-queue-max-samples` | 2048 | all | versioned queue capacity; older versions are dropped when the Target changes |
| `--draft-temporal-decay` | 0.8 | eagle3 only | per-TTT-step loss decay |
| `--draft-ttt-length` | 1 | eagle3 only | number of TTT steps, also used as the proposal speculative token count |

#### Algorithm-specific parameters

| Parameter | Default | Applies to | Meaning |
|---|---|---|---|
| `--draft-eagle3-loss-fn` | `kl_div` | eagle3 | loss name passed to Speculators |
| `--draft-dspark-block-size` | inferred from the checkpoint | dspark | block size; required when the checkpoint does not declare it |
| `--draft-dspark-max-anchors` | 64 | dspark | anchor cap sampled per forward |
| `--draft-dspark-loss-fn` | `{"ce":0.1,"tv":0.9}` | dspark | loss terms and weights |
| `--draft-dspark-decay-gamma` | 4.0 | dspark | positional decay factor |
| `--draft-dspark-confidence-head-alpha` | 1.0 | dspark | confidence-head loss weight |
| `--draft-dspark-per-position-loss-weight` | `fixed-exp-decay` | dspark | `fixed-exp-decay` / `dpace` |
| `--draft-dspark-dpace-alpha` | 0.5 | dspark | `dpace` alpha |
| `--draft-dflash2-block-size` | inferred from the checkpoint | dflash2 | block size; required when the checkpoint does not declare it |
| `--draft-dflash2-max-anchors` | 64 | dflash2 | anchor cap sampled per forward |
| `--draft-dflash2-loss-fn` | `{"ce":0.1,"tv":0.9}` | dflash2 | loss terms and weights |
| `--draft-dflash2-decay-gamma` | 4.0 | dflash2 | positional decay factor |
| `--draft-dflash2-selector-loss-alpha` | 0.1 | dflash2 | candidate-selector loss weight |
| `--draft-dflash2-per-position-loss-weight` | `fixed-exp-decay` | dflash2 | `fixed-exp-decay` / `dpace` |
| `--draft-dflash2-dpace-alpha` | 0.5 | dflash2 | `dpace` alpha |

#### Publishing and saving

| Parameter | Default | Applies to | Meaning |
|---|---|---|---|
| `--draft-publish-interval` | 1 | all | publish every N rollouts |
| `--draft-publish-dtype` | `bf16` | all | `bf16` / `fp16` / `fp32`; integer tensors keep their dtype |
| `--draft-checkpoint-path` | empty | all | directory for `draft_latest.pt`; restored automatically when present |
| `--draft-save-interval` | follows the Actor | all | save every N rollouts; when unset, follows the Actor save cadence and always saves the last round |
| `--draft-save-hf` | empty | dspark only | HF directory template supporting `{rollout_id}`; must not equal `--draft-model-path` or the Actor `--save-hf`. Under `method=dspark` it also enables external draft training automatically and infers `--draft-model-path` from the speculative config |

#### Required companion parameters

| Parameter | Default | Meaning |
|---|---|---|
| `--vllm-speculative-config` | none | required; `method` must match the algorithm (`eagle`/`eagle3`, `dspark`, `dflash`) and `model` must equal `--draft-model-path` |
| `--update-weight-mode` | `full` | only `full` is supported |
| `--update-weight-transport` | `nccl` | only `nccl` is supported (HCCL on NPU) |

### Integrating a new draft algorithm

This section is for the case where vLLM can already serve a draft architecture but vime has no training backend for it. There are two kinds of integration:

- **A. Speculators already has a training implementation** (`DSparkDraftModel`, `DFlash2DraftModel`, and similar): wire the seven points below and reuse `backends/common.py`. The DFlash2 integration works as the template.
- **B. Only a HuggingFace checkpoint or custom training code exists**: provide `build_model(args, device)` through `--draft-model-factory-path`, then implement collate / loss adapters against the same interface; the rest of the wiring is identical to A.

#### Understand the interface contract first

The trainer does not know the algorithm internals. It only requires:

1. collate turns a list of `DraftFeatureSample` into the batch your model expects;
2. `model(**batch, **train_kwargs)` returns `(_, loss, raw_metrics)`; the first value is unused;
3. `compute_<algo>_loss` normalizes `raw_metrics` into the trainer's metrics, which must contain at least `loss_sum`, `token_count`, `top1_correct`, `top5_correct`.

Common batch fields for block-parallel algorithms:

| Field | Shape | Meaning |
|---|---|---|
| `input_ids` | `[1, rows]` int64 | packed token stream |
| `hidden_states` | `[1, rows, aux_width]` bf16 | concatenated captured-layer hidden states, `aux_width = len(layer_ids) * hidden` |
| `loss_mask` | `[1, rows]` fp32 | 1 trains the row, 0 masks it |
| `verifier_last_hidden_states` | `[1, rows, hidden]` bf16 | final hidden entering the Target LM Head, already normalized |
| `document_ids` | `[1, rows]` int64 | document id per row, preventing cross-document pairing |
| `position_ids` | `[1, rows]` int64 | contiguous position ids |

`verifier_last_hidden_states` is already normalized, so the factory must replace the verifier norm with `Identity`; otherwise RMSNorm is applied twice.

Optional interfaces:

- `get_trainer_kwargs()`: resolve CLI options into the kwargs the model loss needs;
- `load_embedding(path, embedding_key=...)` / `load_vocab_mapping(path)`: custom embedding and `t2d` / `d2t` loading;
- `export_for_vllm(dtype=..., device="cpu")`: custom publication snapshot; without it the trainer walks `named_parameters()`.

#### Step 1: register CLI arguments

File: `vime/utils/arguments.py`, function `add_external_draft_training_arguments`.

```python
group.add_argument("--draft-algorithm", choices=["eagle3", "dspark", "dflash2", "foo"], default="eagle3")
group.add_argument("--draft-foo-block-size", type=int, default=None)  # only for block-parallel algorithms
group.add_argument("--draft-foo-loss-fn", type=str, default='{"ce": 0.1, "tv": 0.9}')
```

Prefix new options with `--draft-<algorithm>-`. `feature_collector.py` reads `args.draft_<algorithm>_block_size` directly and `config.py` registers parameters under the same name, so following the convention avoids extra branches.

#### Step 2: register the sample algorithm name

File: `vime/backends/speculative_training/feature_schema.py`.

```python
_ALGORITHMS = {"eagle3", "dspark", "dflash2", "foo"}
```

Every `DraftFeatureSample` carries `algorithm`, validated on enqueue and deserialization; without the name it fails with `Unsupported Draft feature algorithm`.

#### Step 3: resolve configuration and fail early

File: `vime/backends/speculative_training/config.py`.

Add three pieces in `validate_external_draft_args`:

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

Model the block-size resolver on `resolve_dflash2_block_size`:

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

If the algorithm does not support `--draft-save-hf`, reject it here as well; for a block-parallel algorithm, add `--draft-foo-max-anchors` to `positive_names`. If the checkpoint declares capture layers under a new key, add it to `_DRAFT_CAPTURE_LAYER_ID_KEYS`, or parse it in a dedicated branch like `dspark` / `dflash2` in `resolve_feature_layer_ids`. Validate at startup so the error names the offending parameter.

#### Step 4: update the collection window rules

File: `vime/backends/speculative_training/feature_collector.py`, `_maybe_collect_sample`.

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

The length checks above only establish **anchor eligibility**: at least one response row must fall outside the trailing `block_size` rows that the collator masks, which requires at least `block_size + 2` rows and a response of at least `block_size + 1` rows. **Token supervision is a separate condition.** `_has_supervised_block()` mirrors the collator tail mask and Speculators' anchor selection: DSpark supervises the anchor slot itself, while DFlash2 zeroes slot 0 and therefore needs a second supervised row inside the same block (with a contiguous front window, DFlash2 needs at least `block_size + 3` rows and `block_size + 2` response rows). Without this check, a `block_size + 2` window passes collection but yields `token_count = 0`, so the trainer skips the step. Forgetting either rule does not raise: short samples are silently dropped (`collect accepted=0`), or zero-supervision samples cause `no_valid_optimizer_step`. Sequence-level algorithms such as eagle3 do not need either rule.

#### Step 5: wire the trainer dispatch

File: `vime/backends/speculative_training/draft_trainer.py`. Five places:

```python
from .backends.foo import collate_foo_samples, compute_foo_loss, foo_trainer_kwargs

# 1) built-in factory table, _load_draft_model
"foo": "vime.backends.speculative_training.factories.speculators_foo.build_model",

# 2) trainer kwargs, ExternalDraftTrainer.__init__
elif self.algorithm == "foo":
    self.algorithm_train_kwargs = foo_trainer_kwargs(raw_model, args)

# 3) collate dispatch, ExternalDraftTrainer.train
elif self.algorithm == "foo":
    batch = collate_foo_samples(samples, self.device, block_size=int(self.args.draft_foo_block_size))

# 4) loss dispatch, ExternalDraftTrainer.train
loss, metrics = compute_foo_loss(self.model, batch, self.algorithm_train_kwargs)

# 5) extra loss metric names, ExternalDraftTrainer.train
loss_config = self.algorithm_train_kwargs.get("loss_config", {})
loss_metric_names = tuple(sorted(f"{name}_loss" for name in loss_config))
```

Two more places depend on algorithm semantics:

- `_training_only_tensor()`: filter verifier heads, the training-only `t2d` mask, and DFlash2 tensors shared with the Target (embedding, LM head) out of the publication snapshot; the `d2t` mapping required by reduced-vocabulary DSpark serving is retained;
- `prepare_publish_snapshot()`: for block-parallel algorithms whose engine rebuilds fused KV buffers, put all `.self_attn.` tensors first.

#### Step 6: implement the data and loss adapters

File: `vime/backends/speculative_training/backends/foo.py`.

A block-parallel algorithm can reuse `common.py`; the DFlash2 backend is only 50 lines:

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

Also add `"foo": "Foo"` to `_LABELS` in `common.py` and export the new functions from `backends/__init__.py`.

A sequence-level algorithm (eagle3, for example) implements its own token alignment and metric normalization: `align_eagle3_sample` shows the p / p+1 / p+2 alignment, and `compute_eagle3_loss` shows how to convert Speculators' `full_acc_*` metrics into the trainer's `loss_sum` / `token_count`.

#### Step 7: provide the model factory

File: `vime/backends/speculative_training/factories/speculators_foo.py`, signature `build_model(args, device)`.

```python
def build_model(args, device):
    config = FooSpeculatorConfig.from_dict(...)  # translate the checkpoint config
    model, info = FooDraftModel.from_pretrained(
        args.draft_model_path,
        config=config,
        output_loading_info=True,
    )
    if info.get("missing_keys") or info.get("mismatched_keys"):
        raise ValueError(...)
    model.verifier_norm = torch.nn.Identity()  # the Actor already captured the normalized tensor
    model = model.to(device=device, dtype=torch.bfloat16)
    return model
```

Validate at least: hidden size matches the Target, capture layers and block size match the checkpoint declaration, and the checkpoint weights are complete. The DFlash2 factory also enforces dense Qwen3, the full vocabulary, `selector_top_k`, and `conv_group_size`; copy its structure.

If you do not want a factory, point `--draft-model-factory-path` at any `callable(args, device)`. The trainer checks that the returned module's `forward` accepts the common batch fields.

#### DFlash2 as a complete example

| Integration point | Actual DFlash2 code |
|---|---|
| CLI options | the seven `--draft-dflash2-*` flags in `vime/utils/arguments.py` |
| Sample algorithm name | `feature_schema.py::_ALGORITHMS` |
| Config and block size | `config.py::resolve_dflash2_block_size`, `validate_external_draft_args` |
| Collection window | the block-parallel branch in `feature_collector.py` |
| Trainer dispatch | the dflash2 branches and publication filtering/sorting in `draft_trainer.py` |
| Data / loss | `backends/dflash2.py`, reusing `backends/common.py` |
| Model factory | `factories/speculators_dflash2.py` |
| Tests | `tests/speculative_training/test_dflash2_backend.py`, `tests/test_qwen3_4B_dflash2_npu.py` |

#### Validation checklist

1. **Unit tests**: collate (cross-document tail masking, foreign-algorithm rejection, short-window rejection), loss / metric normalization, publish filtering and sorting.
2. **One-round smoke**: collect logs `accepted > 0`, train logs `trained=1`, `draft_latest.pt` is written, and every publish session returns 200.
3. **Three-round E2E**: run `tests/draft_update_checks.py` and confirm `draft_version` increments, every publish session returns 200, each round's `spec_accept_length` stays above the floor, and the last round keeps at least 70% of the first (the DFlash2 floor is 2.0). For DFlash2 the checker also matches the trainer's published-snapshot fingerprint against the live engine draft-model fingerprint (TP-sharded weights summed across ranks, replicated weights checked per rank, fused-KV derived buffers in sync) and verifies the updated fingerprint persists through the next rollout; the smoke enables this through `--vllm-worker-cls`.
4. Confirm the engines never restart and the next rollout serves the new `draft_version` (for DFlash2 this is the engine-fingerprint check above, not just the publish HTTP status).

#### Common pitfalls

- **Mismatched capture layers**: an eagle3 checkpoint must declare `eagle_aux_hidden_state_layer_ids`; dspark / dflash2 prefer the checkpoint declaration. Without it vLLM silently falls back to its own layers and training no longer matches serving.
- **Missing block tail mask**: block-parallel anchors must not cross documents. `common.collate_block_samples` clears the trailing `block_size` rows of every document; do not omit this in a custom collator.
- **Publishing shared tensors**: never publish the embedding, LM head, verifier heads, or training-only `t2d`; they overwrite the Target or flip the engine's weight-ownership flags. Even though they are not published, frozen Draft `embed_tokens`, `lm_head`, and `verifier_lm_head` are refreshed from the collected Target version so training matches the Target used for feature collection. Reduced-vocabulary DSpark checkpoints must publish their own `lm_head` and `d2t` mapping so sampled draft ids can be converted back to target ids; DFlash2 requires the full vocabulary and has no `d2t`.
- **`self_attn` ordering**: packed weight sync chunks at 1 GiB and the engine rebuilds fused KV buffers at the end of every chunk; `.self_attn.` must come first or the rebuild fails on meta-device tensors.
- **Fused loss on NPU**: Triton kernels do not run on Ascend; force `loss_implementation="eager"` in the factory and confirm the installed Speculators provides an explicit `tv_loss_fn`.
- **Changing the sample format without a version bump**: `FEATURE_SCHEMA_VERSION` rejects incompatible cached and queued samples; increment it when field shapes change.
