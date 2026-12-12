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

During every collection interval the Actor captures selected Target layer hidden states, the final normalized hidden state, tokens, positions and the loss mask in the same forward pass that computes reference log-probs. Samples are versioned by Target weight version, moved to Actor rank 0, and trained with a short optimizer loop between rollouts. After each update the Draft weights are published into the running rollout engines through the draft weight-update session; engines are not restarted.

```bash
--enable-external-draft-training
--draft-algorithm eagle3            # or dspark, dflash2
--draft-model-path /path/to/draft
--draft-checkpoint-path /path/to/draft-checkpoints
--vllm-speculative-config '{"method":"eagle","model":"/path/to/draft","num_speculative_tokens":3}'
--update-weight-mode full
--update-weight-transport nccl
```

Requirements and constraints:

- disaggregated rollout only (`--colocate` is rejected), Megatron training backend, PP=CP=VPP=1;
- the speculative method must match the backend (`eagle`/`eagle3`, `dspark`, `dflash2`);
- `--update-weight-mode full` and `--update-weight-transport nccl`;
- lossless speculative acceptance (typical/top-k samplers are rejected), otherwise the draft learns from a biased target;
- draft training currently runs on Actor rank 0 only; sharded / multi-rank draft training is a separate follow-up.

### Integrating a new draft algorithm

Adding an algorithm means filling five registration points; no engine change is required when vLLM already serves the algorithm.

| # | Where | What to provide |
|---|---|---|
| 1 | `vime/utils/arguments.py` | add the name to `--draft-algorithm` choices and any algorithm-specific flags |
| 2 | `speculative_training/feature_schema.py` | add the name to `_ALGORITHMS` |
| 3 | `speculative_training/config.py` | resolve capture layers and block size, and validate method/checkpoint consistency |
| 4 | `speculative_training/draft_trainer.py` | dispatch collate / loss / trainer kwargs, and define which tensors are published |
| 5 | `backends/<algo>.py` + `factories/speculators_<algo>.py` | the model factory and the data/loss adapters |

Model interface. A built-in backend is created by its factory as `build_model(args, device)`. For custom factories, the returned module must:

- implement `forward(input_ids=..., hidden_states=..., loss_mask=..., ...)` and return `(_, loss, metrics)`;
- expose `get_trainer_kwargs()` when the loss needs resolved options;
- optionally implement `load_embedding()` / `load_vocab_mapping()`.

`metrics` must contain `loss_sum`, `token_count`, `top1_correct`, `top5_correct`; extra terms are logged when present as `<term>_loss_sum` / `<term>_loss_total` pairs.

Data hooks. `collate_<algo>_samples(samples, device, ...)` packs the versioned feature samples into the model's expected batch. A block-parallel algorithm must also clear the trailing `block_size` rows of each document so an anchor cannot cross a document boundary.

Loss hooks. `compute_<algo>_loss(model, batch, train_kwargs)` returns the loss and the normalized metrics above. VIME divides the accumulated loss by the global valid-token count, so the adapter's `token_count` defines that unit.

Publish expectations. `prepare_publish_snapshot()` publishes exactly the tensors the engine's draft module owns:

- publish only trainable / backend-owned tensors, in the engine's draft module namespace;
- never publish tensors the engine shares with the Target (embeddings, LM head) or training-only tensors (verifier heads, vocab mappings) — writing them corrupts the Target or flips the engine's weight-ownership flags;
- keep all `self_attn` tensors first: packed weight sync chunks the payload, and the engine rebuilds fused KV buffers at the end of every chunk, so a chunk that materializes only part of the layers fails on meta-device tensors;
- the snapshot carries `draft_version`, `trained_against_target_version`, `architecture_fingerprint`, and `algorithm`; the engine applies it atomically inside `start_draft_weight_update` / `update_weights` / `finish_weight_update`.

Self-check before sending a backend for review: unit tests for collate / loss / publish filtering, one NPU smoke round (collection, training, save, publish), then a 3-round E2E with `tests/draft_update_checks.py`, and confirm that acceptance does not collapse and engines are never restarted.
