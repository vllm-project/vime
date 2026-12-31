# Online training for external draft models

This package trains a separate draft model during VIME's reinforcement learning
(RL) loop. The Actor collects features from the current policy (the target
model). The draft learns from those features and the target's predictions. VIME
then publishes the updated draft to vLLM for subsequent rollouts. The package
currently supports DSpark and EAGLE3.

## Directory guide

| Question | Source | Responsibility |
|---|---|---|
| Which configurations are supported? | [config.py](config.py) | Resolves target feature layers and algorithm settings, and checks compatibility with the serving method. |
| What does the Actor pass to the trainer? | [feature_schema.py](feature_schema.py), [feature_collector.py](feature_collector.py) | Define the sample format and collect and filter training samples. |
| When does the draft train, save, or publish? | [draft_group.py](draft_group.py) | `DraftTrainingLoop` schedules these operations. `ExternalDraftTrainGroup` forwards them to the Actor. |
| Who updates the draft parameters? | [draft_trainer.py](draft_trainer.py) | Runs the training loop and manages the optimizer, learning-rate scheduler, checkpoints, and snapshots for publication. |
| Where are the model and loss defined? | [factories/](factories/), [backends/](backends/) | Factories construct and load the training model. Algorithm modules collate samples, compute loss, and specify how to export weights. |
| How do weights reach the rollout engine? | [Weight update modules](../backends/megatron_utils/update_weight/) | Send snapshots through the existing weight transfer sessions. The serving model's loader maps the received tensors into its parameters. |

To trace one update, start in [train.py](../../train.py). Follow feature
collection, draft training, snapshot preparation, and weight publication. An
optimizer step updates the training model. The serving version is committed after
publication succeeds, so the next rollout can use the new weights.

## Overlapping draft training with weight publication

Set `VIME_DRAFT_OVERLAP=1` on the training driver to opt in. When collection,
training and publication coincide, Actor rank zero trains the draft on a
separate accelerator stream while the Actor ranks publish the target. The
snapshot stays on the accelerator until transfer, which requires additional
device memory. Generation resumes only after both transfers succeed.
Checkpoint rounds (including the final rollout), pending snapshots and
training offload use serial publication. Leave the variable unset for serial
publication throughout.

Feature collection can reuse a single-step Actor training forward independently
of this flag. The collector closes each microbatch before backward recomputation.
When training cannot safely supply the features, the Actor uses a separate
forward pass, reusing the log-probability pass when available.

## Adding an algorithm

1. **Identify what the serving model expects.** Confirm that the inference
   backend supports the proposer and can reload its weights. Identify the serving
   method, target feature layers, token and hidden-state alignment, and the names,
   shapes, and dtypes accepted by the serving loader.
2. **Implement and register the algorithm.** Follow [dspark.py](backends/dspark.py)
   or [eagle3.py](backends/eagle3.py) and export a
   [DraftAlgorithm](backends/base.py) instance. Supply `name`, `train_kwargs`,
   `collate`, and `compute_loss`. The loss hook returns a differentiable scalar
   loss and a metrics dictionary. Add the instance to the
   [algorithm registry](backends/__init__.py). Use the optional hooks if
   publishing requires renaming, filtering, casting, or reordering tensors, or if
   supervision requires a different set of synchronized LM heads.
3. **Provide a model factory.** A custom factory supplied via
   `--draft-model-factory-path` takes `args` and `device` and returns the training
   model. For a built-in factory, add the implementation under
   [factories/](factories/) and update the factory selection in
   [draft_trainer.py](draft_trainer.py). Check that the model's forward signature
   matches the algorithm's inputs.
4. **Expose and validate the configuration.** Add the name to the
   `--draft-algorithm` choices in the [CLI](../utils/arguments.py). Update the
   supported algorithms, serving-method mapping, and algorithm-specific checks in
   [config.py](config.py). Review the trainer's collation arguments and the
   collector's minimum sample length. Both currently contain algorithm-specific
   logic. Extend the feature schema and Actor collection path only if the
   algorithm requires additional data.
5. **Test training and serving.** Add
   [CPU tests](../../tests/speculative_training/) for token, position, and mask
   alignment, gradient isolation from the target, published tensor names and
   shapes, and checkpoint resume. If the algorithm supports Hugging Face export,
   compare outputs before export and after reload with zero intervening training
   steps. On the target device, publish at least two consecutive updates and check
   the draft version and acceptance length on the rollout following each update.

Reuse the existing scheduling and Actor integration in `DraftTrainingLoop` and
`ExternalDraftTrainGroup`, the optimizer and checkpoint lifecycle in
`ExternalDraftTrainer`, the feature queue, weight transfer, and the
[Accelerator](../utils/accelerator/). Keep algorithm-specific input preparation
and loss in the algorithm module. Device-specific communication and memory
operations belong in the existing device layer.

## FAQ

**Does an external draft need a dedicated device?**

"External" describes how training is organized. The draft has its own trainer and
optimizer. The current implementation runs external draft training on global
Actor rank 0. The Actor and rollout resource layout is configured separately.

**Where does Integrated DSpark live, and which path does EAGLE3 use?**

[Integrated DSpark](../backends/megatron_utils/dspark/) retains its Megatron
training path. This package implements External DSpark and External EAGLE3. Both
training strategies reuse the surrounding Actor and weight publication
infrastructure. A rollout can also use a fixed draft for speculative decoding.
Enable online training separately with `--enable-external-draft-training`.

**Which resource layouts and publication modes does this package support?**

External training currently requires separate Actor and rollout devices and full
weight publication. Configuration validation checks the collective transport
(NCCL on CUDA, HCCL on Ascend). See [config.py](config.py) for the supported
combinations. Integrated training has its own configuration rules.

**Why does this package have a `backends` directory?**

Here, `backends/` contains draft algorithm implementations. The algorithm registry
selects the training logic. The Accelerator and the training and inference
backends handle device-specific behavior.
