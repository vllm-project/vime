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

## Online external draft training (EAGLE3 / DSpark)

vime now supports online training of an external draft model alongside RL, for
EAGLE3 and DSpark. Both collect target hidden states from the Actor, are updated
by a separate draft trainer, and are published for the next vLLM rollout. This
trains a model other than the target model's built-in MTP layers and cannot be
combined with online MTP training.

Use the previous section if the target already has MTP layers and you only need
online MTP training. Choose this section only for a separate draft trainer.
EAGLE3 and DSpark have different model requirements:

### EAGLE3

**When to use:** You already have an EAGLE3 draft checkpoint that matches the
target and want to update and publish it independently during RL. The current
implementation requires a `llama` draft checkpoint and matching target/draft
hidden sizes; the Qwen3-4B example is the AngelSlim EAGLE3 checkpoint.

**How it works:** EAGLE3 uses an autoregressive draft head: it takes target
hidden states from selected layers as features, predicts candidate tokens one at
a time, and is distilled from the target model's output distribution.

Key parameters:

- `--draft-algorithm eagle3`: select EAGLE3.
- `--draft-model-path <path>`: EAGLE3 draft checkpoint; must match `model` in
  `--vllm-speculative-config`.
- `--draft-feature-layer-ids <ids>`: optional feature-layer override; defaults
  to the checkpoint's `eagle_aux_hidden_state_layer_ids`. The checkpoint must
  declare that field, and the override must agree with it. For AngelSlim
  Qwen3-4B they are `[1,17,32]`.
- `--draft-ttt-length <n>`: number of autoregressive steps during training;
  default 1.
- `--draft-temporal-decay <float>`: loss decay for later TTT steps; default 0.8.
- `--draft-eagle3-loss-fn kl_div`: loss against the target distribution; default
  `kl_div`.
- `--vllm-speculative-config '{"method":"eagle3","model":"<path>","num_speculative_tokens":3}'`:
  serve with EAGLE3; `method` may also be `eagle`.

### DSpark

**When to use:** The target is dense Qwen3 and you have a matching DSpark
checkpoint (for example the Qwen3-4B block7 checkpoint), and you want a
semi-autoregressive draft that predicts blocks in parallel. The current
implementation supports only dense Qwen3 with `markov_head_type=vanilla`; the
target and draft hidden sizes must also match.

**How it works:** DSpark takes features from several target layers and predicts
a block of multiple tokens in parallel, starting from anchor positions. The
checkpoint config determines the block size and feature layers.

Key parameters:

- `--draft-algorithm dspark`: select DSpark.
- `--draft-model-path <path>`: DSpark draft checkpoint; must match the serving
  `model`.
- `--draft-feature-layer-ids <ids>`: optional feature-layer override; must match
  the checkpoint configuration, or be inferred from it when omitted.
- `--draft-dspark-block-size <n>`: number of tokens predicted in parallel per
  block; inferred from the checkpoint when omitted and must match it (for
  example, Qwen3-4B block7 uses 7).
- `--draft-dspark-max-anchors <n>`: upper bound on anchors used during training,
  trading coverage against memory; default 64; Qwen3-4B examples use 512 on CUDA
  and 64 on NPU.
- `--draft-dspark-loss-fn '{"ce":0.1,"tv":0.9}'`: weighted CE and TV losses.
- `--draft-dspark-per-position-loss-weight fixed-exp-decay`: per-position loss
  weighting (`fixed-exp-decay` or `dpace`); `--draft-dspark-decay-gamma`
  controls decay and `--draft-dspark-dpace-alpha` controls DPACE strength.
- `--draft-dspark-confidence-head-alpha <float>`: auxiliary confidence-head loss
  weight; default 1.0.
- `--vllm-speculative-config '{"method":"dspark","model":"<path>","num_speculative_tokens":7}'`:
  serve with DSpark.

### Passing the parameters

Training parameters are ordinary command-line flags; external draft training
needs at least:

```bash
--enable-external-draft-training \
--draft-algorithm eagle3 \
--draft-model-path /path/to/draft \
--vllm-speculative-config '{"method":"eagle3","model":"/path/to/draft","num_speculative_tokens":3}'
```

This is the EAGLE3 form; for DSpark change `eagle3` to `dspark` and update
`method` and `num_speculative_tokens` in the JSON accordingly.
Algorithm-specific parameters use the same flag names directly, for example
`--draft-dspark-block-size 7` and `--draft-dspark-max-anchors 64`. Serving
parameters go into the `--vllm-speculative-config` JSON: `method` must match the
algorithm and `model` must identify the same checkpoint as
`--draft-model-path`. External draft training currently requires separate Actor
and rollout devices and publishes with
`--update-weight-mode full --update-weight-transport nccl`.
