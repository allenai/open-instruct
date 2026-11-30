"""Coordinate rollout collection, Core optimizer updates and policy publication for
one training attempt. The driver connects MILES actors to Open Instruct rewards,
records and evaluation, and places checkpoint and shutdown boundaries around work
that must be recoverable. It supports barrier, refresh and engine-drain publication
while leaving model execution and weight transport to the pinned runtime.
"""

import json
import os
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import ray
import wandb
from miles.backends.core_utils.publication.rolling_publication import RollingPublication
from miles.backends.core_utils.rollout import errors as rollout_errors
from miles.backends.core_utils.rollout import prepared_batch
from miles.ray import placement_group, wiring
from miles.ray.rollout.eval_dispatch import EvalDispatcher
from miles.utils import object_store
from miles.utils.compiler_cache import startup_cache
from miles.utils.data import remove_rollout_data_refs
from miles.utils.hf_utils.config import HF_EXPORT_COMPLETE_MARKER
from miles.utils.misc import should_run_periodic_action
from miles.utils.tracking_utils.tracking import define_step_key_metric_group, finish_tracking, init_tracking, log

from open_instruct import logger_utils
from open_instruct.miles.configuration import throughput
from open_instruct.miles.evaluation import evaluation as background_eval
from open_instruct.miles.execution import serving, shutdown, startup
from open_instruct.miles.execution.timing import evaluation_stage, stage
from open_instruct.miles.infrastructure import infra_timeouts
from open_instruct.miles.rewards import rewards
from open_instruct.miles.rollout import pool_metrics

logger = logger_utils.setup_logger(__name__)


def _has_named_stages(args) -> bool:
    mixture = getattr(getattr(args, "olmo_core", None), "prompt_mixture", None)
    if not mixture or not Path(mixture).is_file():
        return False
    try:
        manifest = json.loads(Path(mixture).read_text())
    except (OSError, ValueError):
        return False
    return bool((manifest.get("sampling") or {}).get("stages"))


def close_tracking(failed):
    try:
        # The pinned Miles finish_tracking() has no exit-code parameter.
        # Finish W&B's run explicitly on failure before generic backend teardown.
        if failed and wandb.run is not None:
            wandb.run.finish(exit_code=1)
    except Exception:
        logger.exception("Failed to mark W&B run as failed")
    finally:
        finish_tracking()


async def train(args, *, export_hf=None):
    if getattr(args, "cluster_backend", "ray") != "ray":
        raise ValueError("Core currently requires the Ray cluster backend")
    if getattr(args.olmo_core, "reward_config", None) and getattr(args, "custom_rm_path", None) in (
        "open_instruct.miles.rewards.rewards.registered_reward",
        "open_instruct.miles.rewards.rewards.rollout_reward",
    ):
        with stage(args, "reward_registry_validation"):
            rewards.validate_registry(args)
    pooled = getattr(args.olmo_core, "prompt_provider", "shuffle") == "pools"
    exhaustion_type = None
    if pooled:
        exhaustion_type = getattr(rollout_errors, "PromptPoolExhausted", None)
        supported = getattr(rollout_errors, "FINITE_POOL_PROVIDERS", ())
        if (
            exhaustion_type is None
            or args.olmo_core.prompt_provider not in supported
            or not getattr(rollout_errors, "EXPLICIT_DISCARD_FEEDBACK", False)
        ):
            raise RuntimeError("Named pools require the companion MILES runtime with trained-exposure callbacks")
    budget = getattr(args.olmo_core, "max_run_seconds", None)
    deadline = time.monotonic() + budget if budget is not None else None
    # A time stop saves and leaves the run open, like a debug exit: no final export
    # or final evaluation at the stopped update. max_run_final, or no save path,
    # makes it final.
    resumable = not getattr(args.olmo_core, "max_run_final", False) and bool(getattr(args, "save", None))
    stopped_for_time = final_stop = exhausted = False
    for warning in throughput.report(vars(args), args.olmo_core)["warnings"]:
        logger.warning("Throughput [%s]: %s", warning["code"], warning["message"])
    with stage(args, "startup_cache_prepare"):
        startup_cache.prepare(args, application_root=Path(__file__).resolve().parents[3])
    worker_manager = None
    manager = None
    inference = None
    learner = None
    rollouts_per_epoch = None
    failure = None
    completed = []
    last_saved_rollout = args.start_rollout_id - 1 if getattr(args, "load", None) else None
    last_eval_rollout = None
    staged_pools = pooled and _has_named_stages(args)
    rolling = None
    coordinator = None
    refresh = args.olmo_core.publication_mode == "refresh"
    overlap = prepared_batch.enabled(args)
    prefetched = False
    logger.info(
        "Prepared-batch overlap enabled: %s; %s",
        overlap,
        "eligible" if overlap else prepared_batch.disabled_reason(args),
    )
    try:
        # Start local Ray before W&B creates WANDB_SERVICE. Otherwise raylet
        # inherits the driver's service connection, and offline worker writers
        # collide with the primary run. Preserve an already connected cluster.
        with stage(args, "ray_readiness_wait"):
            await startup.wait_ready("ray")
        if not ray.is_initialized():
            ray.init(address=os.environ.get("RAY_ADDRESS") or "local")
        # Tracking assigns the run ID before Miles serializes args into worker
        # specs. Later mutations in the driver cannot reach those worker copies.
        init_tracking(args)
        define_step_key_metric_group("errors", "errors/elapsed_seconds")
        if pooled:
            define_step_key_metric_group("pool", "pool/update")
        with stage(args, "placement"):
            worker_manager = wiring.launch_worker_manager(args, transform_specs=partial(serving.configure_specs, args))
        object_store.init_instance(args, contribute_segment=False)
        # Colocated/offloaded models share memory; epoch-derived schedules need the
        # rollout dataset length before trainer initialization. Keep those sequential.
        parallel = not getattr(args, "colocate", True) and not args.offload_rollout and args.num_rollout is not None
        logger.info("Parallel trainer/inference startup enabled: %s", parallel)
        initialized = SimpleNamespace(inference=None, manager=None, rollouts_per_epoch=None, models=None)

        async def start_serving():
            with stage(args, "serving_startup"):
                (
                    initialized.inference,
                    initialized.manager,
                    initialized.rollouts_per_epoch,
                ) = await placement_group.create_rollout_components(args)

        async def start_trainer():
            with stage(args, "trainer_startup"):
                initialized.models = await placement_group.initialize_training_models(args)

        try:
            if parallel:
                await startup.join(start_serving(), start_trainer())
            else:
                await start_serving()
        finally:
            # Retain completed handles even if the sibling failed. The worker
            # manager owns actors whose initialization did not return a handle.
            inference, manager, rollouts_per_epoch = (
                initialized.inference,
                initialized.manager,
                initialized.rollouts_per_epoch,
            )
            models = initialized.models
            if models is not None:
                learner = models.actor.handle

        if parallel:
            with stage(args, "trainer_rollout_connection"):
                await placement_group.connect_training_models(args, models, manager)
        else:
            with stage(args, "trainer_startup"):
                learner, _ = await placement_group.create_training_models(args, manager)

        async def publish(rollout_id=None):
            # Refresh safety belongs to the engine pause/update/resume boundary.
            # Producer admission acknowledgments can queue behind response work;
            # existing requests already cross publication without this group gate.
            if args.fully_async and not refresh:
                await manager.core_publication_boundary(True)
            if args.offload_rollout:
                await inference.onload_weights()
            await infra_timeouts.wait_for(
                placement_group.update_weights(args, learner, manager, inference, rollout_id=rollout_id),
                timeout=args.olmo_core.engine_update_timeout if refresh else None,
                operation="Core weight publication",
            )
            interval = args.olmo_core.diagnostic_interval
            fresh_initial = rollout_id is None and args.start_rollout_id == 0
            diagnostic = interval > 0 and (rollout_id is None or (rollout_id + 1) % interval == 0)
            if args.check_weight_update_equal and (rollout_id is None or diagnostic):
                if not fresh_initial:
                    # The startup snapshot is the original HF checkpoint. It
                    # cannot validate trained/restored weights. Instead measure
                    # an exact current-state publication round trip, including
                    # reset so an omitted tensor cannot pass as unchanged.
                    await inference.check_weights(action="snapshot", selector=args.check_weight_update_selector)
                    await inference.check_weights(
                        action="reset_tensors",
                        selector=args.check_weight_update_selector,
                        skip_list=args.check_weight_update_skip_list,
                    )
                    await infra_timeouts.wait_for(
                        placement_group.update_weights(args, learner, manager, inference, rollout_id=rollout_id),
                        timeout=args.olmo_core.engine_update_timeout if refresh else None,
                        operation="Core weight publication",
                    )
                await inference.check_weights(
                    action="compare",
                    allow_quant_error=args.check_weight_update_allow_quant_error,
                    selector=args.check_weight_update_selector,
                    skip_list=args.check_weight_update_skip_list,
                )
            if args.offload_rollout:
                await inference.onload_kv()
            if args.fully_async and not refresh:
                await manager.core_publication_boundary(False)

        with stage(args, "initial_publication"):
            await publish()
        # No generation/evaluation may use a judge until its canaries pass. GPU
        # initialization and initial publication can finish while qualification runs.
        with stage(args, "judge_readiness_wait"):
            await startup.wait_ready("judges")
        if args.olmo_core.publication_mode == "engine_drain":
            rolling = RollingPublication(args, learner, manager, inference)
            with stage(args, "engine_drain_startup"):
                await rolling.initialize()
        background = getattr(args, "background_evaluation", None)
        evaluation = None if background else EvalDispatcher(args, learner, manager)
        coordinator = None
        collection_snapshots = []
        if background:
            tracking = {
                "id": getattr(args, "wandb_run_id", None),
                "entity": args.wandb_team,
                "project": args.wandb_project,
                "mode": args.wandb_mode,
            }
            if args.use_wandb and wandb.run is not None:
                tracking.update(
                    id=wandb.run.id,
                    entity=wandb.run.entity,
                    project=wandb.run.project,
                    mode="offline" if wandb.run.settings.mode in {"offline", "dryrun"} else "online",
                )
            coordinator = background_eval.Coordinator(
                background,
                {
                    "name": background["name"],
                    "root": background["root"],
                    "wandb": tracking,
                    "beaker_experiment_id": os.environ.get("BEAKER_EXPERIMENT_ID"),
                },
            )
            if args.start_rollout_id == 0 and background["initial"]:
                coordinator.dispatch(0, args.hf_checkpoint)
        if (
            evaluation is not None
            and args.eval_interval is not None
            and not args.skip_eval_before_train
            and args.start_rollout_id == 0
        ):
            with evaluation_stage(args, args.start_rollout_id, initial=True):
                await evaluation.dispatch(args.start_rollout_id, hf_dir=args.hf_checkpoint)
        for rollout_id in range(args.start_rollout_id, args.num_rollout):
            # A prefetched batch was filtered for this publication's version.
            # Its prompts remain outstanding until the executor accepts consumption.
            try:
                with stage(args, "generation_wait", rollout_id):
                    if rolling is None:
                        await inference.prepare_rollout(rollout_id)
                    if prefetched:
                        batch = await manager.core_get_prepared(rollout_id)
                        prefetched = False
                    else:
                        batch = await manager.get(rollout_id)
            except Exception as error:
                # Ray wraps application errors; preserve unrelated failures.
                unwrap = getattr(error, "as_instanceof_cause", None)
                cause = unwrap() if callable(unwrap) else error
                if not pooled or exhaustion_type is None or not isinstance(cause, exhaustion_type):
                    raise
                logger.info("Named prompt pools exhausted after %s completed collections", len(completed))
                exhausted = final_stop = True
                if completed and getattr(args, "save", None) and last_saved_rollout != completed[-1]:
                    with stage(args, "checkpoint", completed[-1]):
                        await manager.save(completed[-1])
                        await learner.save_model(completed[-1], force_sync=True)
                        await learner.finalize_checkpoint(completed[-1])
                        last_saved_rollout = completed[-1]
                break
            if args.offload_rollout:
                await inference.offload()
            try:
                has_next = rollout_id + 1 < args.num_rollout
                debug_stop = args.debug_exit_after_rollout
                has_next = has_next and (debug_stop is None or rollout_id - args.start_rollout_id + 1 < debug_stop)
                # Shared-engine evaluation temporarily changes buffer capacity
                # while it drains generation. Keep that boundary sequential.
                inline_eval_due = evaluation is not None and should_run_periodic_action(
                    rollout_id, args.eval_interval, rollouts_per_epoch, args.num_rollout
                )
                if overlap and has_next and not inline_eval_due:
                    # Starts one owned executor task and returns immediately. The
                    # reservation occupies existing completed-buffer capacity.
                    await manager.core_prefetch(rollout_id + 1)
                    prefetched = True
                with stage(args, "training", rollout_id):
                    await learner.train(rollout_id, batch)
                stage_ended = False
                if pooled:
                    exposure = await manager.core_commit_exposure(rollout_id)
                    if "rollout/pool_stage/index" in exposure:
                        staged_pools = True
                        stage_ended = bool(exposure.get("rollout/pool_stage/completed_in_update", 0))
                    log(args, pool_metrics.dashboard(exposure, rollout_id + 1), step_key="pool/update")
                completed.append(rollout_id)
                # Persist newly compiled kernels even when model checkpointing is
                # disabled. This schedules bounded background CPU work, not a save.
                startup_cache.publish_progress(args, rollout_id)
                if rolling is not None:
                    await rolling.optimizer_step_completed()
            finally:
                remove_rollout_data_refs(args, batch)
            if rolling is not None:
                # Publish the completed optimizer version before the next collection.
                with stage(args, "publication", rollout_id):
                    await rolling.publish()
            if refresh:
                with stage(args, "publication", rollout_id):
                    await publish(rollout_id)
            sentinel = args.save_trigger_sentinel and os.path.exists(args.save_trigger_sentinel)
            stopped_for_time = deadline is not None and time.monotonic() >= deadline
            if (
                (stopped_for_time and getattr(args, "save", None))
                or (stage_ended and getattr(args, "save", None))
                or sentinel
                or (getattr(args.olmo_core, "save_final_checkpoint", False) and rollout_id == args.num_rollout - 1)
                or should_run_periodic_action(rollout_id, args.save_interval, rollouts_per_epoch, args.num_rollout)
            ):
                # The async data source snapshots its cursor and pristine pending
                # prompt ledger under one lock. Completed-but-unused and in-flight
                # groups regenerate on resume; live inference need not finish or
                # pause. No new training batch is consumed until this save commits.
                # Like periodic evaluation milestones, native checkpoint commit runs
                # before background/inline evaluation dispatch: a crash in the narrow
                # window between checkpoint finalization and eval dispatch does not
                # re-dispatch on resume, and that milestone must be evaluated manually
                # from the committed checkpoint if it falls through the cracks.
                with stage(args, "checkpoint", rollout_id):
                    await manager.save(rollout_id)
                    await learner.save_model(rollout_id, force_sync=True)
                    await learner.finalize_checkpoint(rollout_id)
                    last_saved_rollout = rollout_id
                if sentinel:
                    os.remove(args.save_trigger_sentinel)
            if rolling is None and not refresh and (rollout_id + 1) % args.update_weights_interval == 0:
                with stage(args, "publication", rollout_id):
                    await publish(rollout_id)
            if (
                evaluation is not None
                and args.eval_interval is not None
                and (
                    stage_ended
                    or should_run_periodic_action(rollout_id, args.eval_interval, rollouts_per_epoch, args.num_rollout)
                )
            ):
                if prefetched:
                    await manager.core_cancel_prepared()
                    prefetched = False
                force_eval = stage_ended or rollout_id == args.num_rollout - 1
                with evaluation_stage(args, rollout_id):
                    await evaluation.dispatch(rollout_id, force=force_eval)
                if (
                    force_eval
                    or not getattr(args, "eval_uses_snapshots", False)
                    or any(item[0] == rollout_id for item in getattr(evaluation, "pending", ()))
                ):
                    last_eval_rollout = rollout_id
            if stopped_for_time:
                logger.info("Graceful wall-clock stop after completed rollout %s (budget=%ss)", rollout_id, budget)
            final_stop = stopped_for_time and not resumable
            if coordinator is not None and background is not None:
                per_rollout = background_eval.updates_per_rollout(args)
                end_update = (rollout_id + 1) * per_rollout
                # The optimizer hook handles mid-rollout snapshots. At the boundary
                # the native checkpoint has already committed if a save was due.
                boundary = (
                    str(background_eval.snapshot(background["root"], end_update))
                    if stage_ended
                    else background_eval.training_snapshot(args, end_update)
                )
                if boundary and not (final_stop and background["final"] and export_hf):
                    target = Path(boundary)
                    if not target.exists():
                        with stage(args, "evaluation_snapshot_export", rollout_id):
                            await learner.export_hf(rollout_id, boundary)
                        if (
                            args.fully_async
                            and getattr(args, "async_auto_jit_pacing", False)
                            and hasattr(manager, "core_pause_jit_pacer")
                        ):
                            await manager.core_pause_jit_pacer(skip_next_tighten=True)
                    elif not (target / HF_EXPORT_COMPLETE_MARKER).is_file():
                        logger.warning("BACKGROUND EVALUATION GAP: incomplete snapshot retained at %s", target)
                collection_snapshots = []
                for update in range(end_update - per_rollout + 1, end_update + 1):
                    target = background_eval.snapshot(background["root"], update)
                    if (target / HF_EXPORT_COMPLETE_MARKER).is_file():
                        collection_snapshots.append((update, target))
                if not (final_stop and background["final"]):
                    coordinator.dispatch_batch(
                        collection_snapshots,
                        stage_end=stage_ended,
                        stage_end_update=end_update if stage_ended else None,
                    )
                    collection_snapshots = []
            if stopped_for_time:
                break
            if (
                args.debug_exit_after_rollout is not None
                and rollout_id - args.start_rollout_id + 1 >= args.debug_exit_after_rollout
            ):
                break
        if prefetched:
            await manager.core_cancel_prepared()
            prefetched = False
        last_completed = (
            completed[-1] if completed else (args.start_rollout_id - 1 if args.start_rollout_id > 0 else None)
        )
        if evaluation is not None:
            if (
                exhausted
                and staged_pools
                and last_completed is not None
                and args.eval_interval is not None
                and last_eval_rollout != last_completed
            ):
                with evaluation_stage(args, last_completed):
                    await evaluation.dispatch(last_completed, force=True)
                    last_eval_rollout = last_completed
            await evaluation.drain()
        # A deliberate debug stop leaves a resumable workflow, not a final export.
        # Otherwise the first process creates the final directory and the resumed
        # process cannot export its newer weights there (the exporter is exclusive).
        reached_end = (completed[-1] + 1 if completed else args.start_rollout_id) == args.num_rollout
        # Finite exhaustion is successful even before the first update, but there
        # are no trained weights to export in that case. A resumed run has them.
        untrained_exhaustion = exhausted and last_completed is None
        if export_hf is not None and (reached_end or final_stop) and not untrained_exhaustion:
            if args.fully_async:
                await manager.core_publication_boundary(True)
            with stage(args, "final_hf_export"):
                await learner.export_hf(last_completed, export_hf)
        if (
            final_stop
            and last_completed is not None
            and coordinator is not None
            and background is not None
            and (background["final"] or (exhausted and staged_pools))
        ):
            update = (
                (last_completed + 1) * args.rollout_batch_size * args.n_samples_per_prompt // args.global_batch_size
            )
            target = export_hf or str(background_eval.snapshot(background["root"], update))
            if (
                export_hf is None
                and not (background_eval.snapshot(background["root"], update) / HF_EXPORT_COMPLETE_MARKER).is_file()
            ):
                with stage(args, "final_evaluation_export"):
                    await learner.export_hf(last_completed, target)
            # Merge the periodic and final task sets at this update before claiming receipts.
            collection_snapshots = [(step, path) for step, path in collection_snapshots if step != update]
            collection_snapshots.append((update, target))
            coordinator.dispatch_batch(
                collection_snapshots,
                final=background["final"],
                stage_end=exhausted and staged_pools,
                stage_end_update=update if (exhausted and staged_pools) else None,
            )
    except BaseException as error:
        failure = error
        raise
    finally:
        cleanup_error = None
        if rolling is not None:
            try:
                await rolling.close(failed=failure is not None)
            except BaseException as error:
                cleanup_error = error
                logger.exception("Engine drain cleanup failed")
        for component, operation, timeout, cleanup_stage in (
            # Join collection before stopping its producer; prepared-but-unused
            # prompts are still in the checkpoint ledger and regenerate on resume.
            (manager if overlap else None, lambda: manager.core_cancel_prepared(), 60, "prepared_batch_dispose"),
            # Async generation must stop, but the servers must remain alive while
            # both sides collectively destroy the weight-update NCCL group.
            (
                manager if args.fully_async else None,
                # Terminal refresh cleanup has no consumer for unfinished work.
                # Cancel it even on success; draining long responses here can
                # time out after every requested training update has completed.
                lambda: manager.core_publication_boundary(True, **({"abort": True} if refresh else {})),
                (
                    args.olmo_core.engine_drain_timeout + args.olmo_core.engine_update_timeout
                    if rolling or refresh
                    else 60
                ),
                "final_generation_drain",
            ),
            (learner, lambda: learner.execute_workers("close_weight_transport"), 60, "close_weight_transport"),
            (manager, lambda: manager.dispose(), 120, "rollout_dispose"),
            (learner, lambda: learner.dispose(), 60, "trainer_dispose"),
            (inference, lambda: inference.dispose(), 60, "inference_dispose"),
            (worker_manager, lambda: wiring.shutdown_worker_manager(worker_manager), 120, "worker_dispose"),
        ):
            if component is None:
                continue
            try:
                with stage(args, cleanup_stage):
                    await infra_timeouts.wait_for(operation(), timeout=timeout, operation=cleanup_stage)
            except BaseException as error:
                cleanup_error = cleanup_error or error
                logger.exception("Core RL cleanup %s failed (deadline=%ss)", cleanup_stage, timeout)
        try:
            await startup_cache.finish(args, success=failure is None and cleanup_error is None)
        except Exception:
            logger.exception("Optional compiler-cache finalization failed")
        # wandb.finish/teardown once hung the driver for an hour after every other
        # cleanup stage finished; bound it so the workflow can still record completion.
        # A timeout is recorded in shutdown.abandoned(); the CLI then forces the exit
        # with the run's success or failure code.
        shutdown.run_bounded(
            partial(close_tracking, failure is not None or cleanup_error is not None),
            "tracking close",
            timeout=shutdown.TRACKING_CLOSE_TIMEOUT,
        )
        if coordinator is not None and failure is None:
            try:
                coordinator.drain()
            except Exception:
                logger.exception("Final background evaluation drain failed")
        if failure is None and cleanup_error is not None:
            raise cleanup_error
    return {
        "completed_rollout_ids": completed,
        "num_rollout": args.num_rollout,
        "pools_exhausted": exhausted,
        "start_rollout_id": args.start_rollout_id,
        "export_hf": export_hf,
        "stopped_for_time": stopped_for_time,
        "time_stop_resumable": stopped_for_time and resumable,
    }
