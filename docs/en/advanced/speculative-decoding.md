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

## Online training for external draft models (EAGLE3 / DSpark)

If you have an EAGLE3 or DSpark draft that matches the target model and run the Actor and rollout on separate devices, you can update the draft during RL training.

vime trains the draft on target model hidden states collected by the Actor and publishes the updated weights to vLLM. During the next rollout, vLLM uses the updated draft to propose candidate tokens, which the target model verifies in a batch. Online training helps the draft adapt to policy changes and maintain or improve its acceptance rate.

vime currently supports EAGLE3 and DSpark for online training of external draft models. EAGLE3 generates each candidate autoregressively based on the previous prediction, while DSpark predicts multiple candidates in a block in parallel.

| Algorithm | Parameter | Description |
| --- | --- | --- |
| EAGLE3 | `--draft-ttt-length` | Autoregressive steps per training unroll. Defaults to 1. |
| EAGLE3 | `--draft-temporal-decay` | Loss decay factor for later steps in an unroll. Defaults to 0.8. |
| EAGLE3 | `--draft-eagle3-loss-fn` | Loss for matching the target distribution. Defaults to `kl_div`. |
| DSpark | `--draft-dspark-block-size` | Training block size. Inferred from the draft checkpoint by default. |
| DSpark | `--draft-dspark-max-anchors` | Maximum number of training anchors. The framework default is 64. |
| DSpark | `--draft-dspark-loss-fn` | Weights for cross-entropy and total variation distance. Defaults to `{"ce":0.1,"tv":0.9}`. |
| DSpark | `--draft-dspark-per-position-loss-weight` | Loss weighting within a block. Defaults to `fixed-exp-decay`. Also accepts `dpace`. |
| DSpark | `--draft-dspark-decay-gamma` | Decay parameter for `fixed-exp-decay`. Defaults to 4.0. |
| DSpark | `--draft-dspark-dpace-alpha` | Weighting parameter for `dpace`. Defaults to 0.5. |
| DSpark | `--draft-dspark-confidence-head-alpha` | Auxiliary loss weight for the confidence head. Defaults to 1.0. |

For EAGLE3, add the following flags to your training command (for DSpark, set both `--draft-algorithm` and `method` to `dspark`):

```bash
--enable-external-draft-training \
--draft-algorithm eagle3 \
--draft-model-path /path/to/draft \
--vllm-speculative-config '{"method":"eagle3","model":"/path/to/draft","num_speculative_tokens":3}'
```
