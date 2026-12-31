import logging

import ray

from vime.data.checkpoint import save_checkpoint
from vime.observability.logging_utils import configure_logger, finish_tracking, init_tracking
from vime.ray.placement_group import create_rollout_manager, create_training_models
from vime.speculative_training.draft_group import DraftTrainingLoop, create_draft_model
from vime.utils.arguments import parse_args
from vime.utils.cleanup import Cleanup
from vime.utils.misc import should_run_periodic_action


def train(args, pgs, rollout_manager, num_rollout_per_epoch, restore_plan, *, weight_check_prepared=False):
    release_train = args.release_train

    actor_model, critic_model = create_training_models(args, pgs, rollout_manager)
    draft_model = create_draft_model(args, actor_model)
    draft_loop = DraftTrainingLoop(args, draft_model) if draft_model is not None else None

    if args.offload_rollout and not release_train:
        ray.get(rollout_manager.onload_weights.remote())

    # A restart creates a fresh engine holding only the initial draft checkpoint,
    # while the trainer resumes at the last saved version. Re-publish that draft
    # together with the actor weights so the first rollout does not serve V0.
    if draft_loop is not None:
        draft_loop.resume_snapshot()
        draft_loop.attach(actor_model)

    # Keep generation paused until both the weights and the KV cache are ready.
    published = actor_model.update_weights(resume_generation=not (weight_check_prepared or args.offload_rollout))
    if published and draft_loop is not None:
        draft_loop.commit_publish(args.start_rollout_id)
    if weight_check_prepared:
        ray.get(rollout_manager.finish_weight_check.remote())
    if args.offload_rollout:
        ray.get(rollout_manager.onload_kv.remote())
    ray.get(rollout_manager.training_ready.remote(resume_offloaded_engines=args.offload_rollout))

    # special case for eval-only
    if args.num_rollout == 0 and args.eval_interval is not None:
        ray.get(rollout_manager.eval.remote(rollout_id=0))

    def offload_train(actor_trains_this_step):
        # Each model auto-offloads after train() when offload_train is set,
        # so we only need clear_memory for the non-offload case.
        if not args.offload_train:
            if not args.use_critic or actor_trains_this_step:
                actor_model.clear_memory()
            else:
                critic_model.clear_memory()

    # train loop.
    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        if args.eval_interval is not None and rollout_id == 0 and not args.skip_eval_before_train:
            ray.get(rollout_manager.eval.remote(rollout_id))

        rollout_data_ref = ray.get(rollout_manager.generate.remote(rollout_id))

        if args.offload_rollout:
            ray.get(rollout_manager.offload.remote())

        if release_train:
            actor_model.create()

        actor_trains = (not args.use_critic) or rollout_id >= args.num_critic_only_steps
        actor_save_due = should_run_periodic_action(
            rollout_id, args.save_interval, num_rollout_per_epoch, args.num_rollout
        )
        overlap = (
            actor_trains
            and draft_loop is not None
            and not release_train
            and draft_loop.can_overlap(rollout_id, actor_save_due)
        )
        options = {"local_draft": True} if overlap else {}
        actor_train_results = None
        if args.use_critic:
            value_refs = critic_model.async_train(rollout_id, rollout_data_ref)
            if actor_trains:
                actor_train_results = ray.get(
                    actor_model.async_train(rollout_id, rollout_data_ref, external_data=value_refs, **options)
                )
            else:
                ray.get(value_refs)
        else:
            actor_train_results = ray.get(actor_model.async_train(rollout_id, rollout_data_ref, **options))

        # Runtime completion releases queue capacity, without claiming that the
        # model/optimizer or this data progress have a durable joint checkpoint.
        ray.get(rollout_manager.training_completed.remote(rollout_id))

        if draft_loop is not None and actor_trains and actor_train_results is not None and not overlap:
            draft_loop.collect(rollout_id, actor_train_results)
            if draft_loop.should_train(rollout_id):
                draft_loop.train(rollout_id)
            if draft_loop.should_publish(rollout_id):
                draft_loop.prepare_snapshot()

        was_paused = ray.get(rollout_manager.pause_rollout_admission.remote())
        actor_saving = release_train or actor_save_due
        # Save the Draft BEFORE the Actor commits its checkpoint: a failed Draft
        # save aborts the process while no recoverable Actor checkpoint for this
        # round exists yet, so the pair cannot be left mismatched. Extra
        # Draft-only saves (its own interval, the last rollout) stay allowed.
        if draft_loop is not None and draft_loop.should_save(rollout_id, actor_saving):
            draft_loop.save(rollout_id)
        if actor_saving:
            save_checkpoint(
                args,
                rollout_id,
                actor_model,
                critic_model,
                rollout_manager,
                actor_trains=actor_trains,
            )

        offload_train(actor_trains)
        if args.offload_rollout and not release_train:
            ray.get(rollout_manager.onload_weights.remote())
        if overlap:
            draft_loop.publish_overlapped(actor_model, rollout_id, actor_train_results)
            published = True
        else:
            if draft_loop is not None:
                draft_loop.attach(actor_model)
            published = actor_model.update_weights()
        if published and draft_loop is not None:
            draft_loop.commit_publish(rollout_id)
        if draft_loop is not None:
            draft_loop.report(rollout_id)
        # Final evaluation uses the synchronized engines directly. Keep training
        # producers paused when no later rollout will consume their new work.
        if rollout_id + 1 < args.num_rollout:
            ray.get(rollout_manager.resume_rollout_admission.remote(was_paused))

        if args.offload_rollout:
            ray.get(rollout_manager.onload_kv.remote())

        if should_run_periodic_action(rollout_id, args.eval_interval, num_rollout_per_epoch):
            ray.get(rollout_manager.eval.remote(rollout_id))

    if draft_loop is not None:
        draft_loop.release()


def main(args, restore_plan):
    """Own the attempt's exit policy; actors only clean up their own resources."""
    with Cleanup() as cleanup:
        init_tracking(args)
        startup = None
        try:
            # Create or reattach rollout resources, then run this training attempt.
            startup = create_rollout_manager(args, restore_plan=restore_plan)
            train(
                startup.args,
                startup.placements,
                startup.manager,
                startup.num_rollout_per_epoch,
                startup.restore_plan,
                weight_check_prepared=startup.weight_check_prepared,
            )
        except BaseException:
            # Failures and interruptions retain serving and replay data for a manual
            # restart. Detach this driver's trainers instead of disposing the session.
            if startup is not None:
                try:
                    startup.close(failed=True)
                except Exception:
                    logging.getLogger(__name__).exception("Failed to clean up training attempt")
            raise
        else:
            startup.close(failed=False)
        finally:
            # Finish this driver's tracking on success, startup failure, or interruption.
            cleanup.run("finish driver tracking", finish_tracking, args)


if __name__ == "__main__":
    args, restore_plan = parse_args(return_restore_plan=True)
    configure_logger()
    main(args, restore_plan)
