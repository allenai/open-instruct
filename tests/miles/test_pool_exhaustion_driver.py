"""Driver finalization when finite pools cannot fill another collection."""

import asyncio
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from miles.backends.core_utils.rollout.errors import PromptPoolExhausted

from open_instruct.miles.execution import driver


@pytest.mark.parametrize("capability", ["FINITE_POOL_PROVIDERS", "EXPLICIT_DISCARD_FEEDBACK"])
def test_old_runtime_is_rejected_before_startup(monkeypatch, capability):
    monkeypatch.delattr(driver.rollout_errors, capability)
    args = SimpleNamespace(olmo_core=SimpleNamespace(prompt_provider="pools"))
    with pytest.raises(RuntimeError, match="companion MILES runtime"):
        asyncio.run(driver.train(args))


@pytest.mark.parametrize("saved", [True, False])
@pytest.mark.parametrize("completed_count,start", [(1, 0), (0, 0), (0, 2)])
def test_exhaustion_preserves_last_complete_checkpoint_without_duplicate_save(
    monkeypatch, saved, completed_count, start
):
    args = SimpleNamespace(
        olmo_core=SimpleNamespace(
            prompt_provider="pools",
            publication_mode="barrier",
            max_run_seconds=None,
            diagnostic_interval=0,
            engine_update_timeout=1,
            engine_drain_timeout=1,
        ),
        fully_async=True,
        offload_rollout=False,
        check_weight_update_equal=False,
        start_rollout_id=start,
        num_rollout=10,
        eval_interval=None,
        save_interval=1 if saved else None,
        save="checkpoint",
        save_trigger_sentinel=None,
        update_weights_interval=1,
        debug_exit_after_rollout=None,
    )
    manager = SimpleNamespace(
        get=AsyncMock(side_effect=[{}] * completed_count + [PromptPoolExhausted("empty")]),
        core_publication_boundary=AsyncMock(),
        core_commit_exposure=AsyncMock(return_value={"rollout/pool/math/trained": 1}),
        save=AsyncMock(),
        dispose=AsyncMock(),
    )
    learner = SimpleNamespace(
        train=AsyncMock(),
        execute_workers=AsyncMock(),
        dispose=AsyncMock(),
        save_model=AsyncMock(),
        finalize_checkpoint=AsyncMock(),
        export_hf=AsyncMock(),
    )
    inference = SimpleNamespace(prepare_rollout=AsyncMock(), dispose=AsyncMock())
    monkeypatch.setattr(driver.prepared_batch, "enabled", lambda _: False)
    monkeypatch.setattr(driver.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(driver.throughput, "report", lambda *_: {"warnings": []})
    monkeypatch.setattr(driver, "stage", lambda *_a, **_k: nullcontext())
    for name in (
        "init_tracking",
        "finish_tracking",
        "define_step_key_metric_group",
        "remove_rollout_data_refs",
        "log",
    ):
        monkeypatch.setattr(driver, name, Mock())
    monkeypatch.setattr(driver.wandb, "run", None)
    monkeypatch.setattr(driver.object_store, "init_instance", Mock())
    monkeypatch.setattr(driver.startup_cache, "prepare", Mock())
    monkeypatch.setattr(driver.startup_cache, "publish_progress", Mock())
    monkeypatch.setattr(driver.startup_cache, "finish", AsyncMock())
    monkeypatch.setattr(driver.wiring, "launch_worker_manager", Mock(return_value=object()))
    monkeypatch.setattr(driver.wiring, "shutdown_worker_manager", AsyncMock())
    monkeypatch.setattr(
        driver.placement_group, "create_rollout_components", AsyncMock(return_value=(inference, manager, 1))
    )
    monkeypatch.setattr(driver.placement_group, "create_training_models", AsyncMock(return_value=(learner, None)))
    monkeypatch.setattr(driver.placement_group, "update_weights", AsyncMock())
    monkeypatch.setattr(driver, "EvalDispatcher", lambda *_: SimpleNamespace(drain=AsyncMock(), dispatch=AsyncMock()))
    monkeypatch.setattr(driver, "should_run_periodic_action", lambda _i, interval, *_: interval is not None)
    result = asyncio.run(driver.train(args, export_hf="final"))
    assert result["pools_exhausted"] and result["completed_rollout_ids"] == list(range(start, start + completed_count))
    if not completed_count:
        learner.train.assert_not_awaited()
        manager.core_commit_exposure.assert_not_awaited()
        manager.save.assert_not_awaited()
        learner.save_model.assert_not_awaited()
        if start:
            learner.export_hf.assert_awaited_once_with(start - 1, "final")
        else:
            learner.export_hf.assert_not_awaited()
        return
    learner.train.assert_awaited_once()
    manager.core_commit_exposure.assert_awaited_once_with(0)
    driver.log.assert_called_once_with(args, {"pool/update": 1, "pool/trained/math": 1}, step_key="pool/update")
    driver.define_step_key_metric_group.assert_any_call("pool", "pool/update")
    manager.save.assert_awaited_once_with(0)
    learner.save_model.assert_awaited_once_with(0, force_sync=True)
    learner.finalize_checkpoint.assert_awaited_once_with(0)
    learner.export_hf.assert_awaited_once_with(0, "final")


def _patch_driver_runtime(monkeypatch, *, inference, manager, learner, eval_dispatcher=None):
    monkeypatch.setattr(driver.prepared_batch, "enabled", lambda _: False)
    monkeypatch.setattr(driver.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(driver.throughput, "report", lambda *_: {"warnings": []})
    monkeypatch.setattr(driver, "stage", lambda *_a, **_k: nullcontext())
    monkeypatch.setattr(driver, "evaluation_stage", lambda *_a, **_k: nullcontext())
    for name in (
        "init_tracking",
        "finish_tracking",
        "define_step_key_metric_group",
        "remove_rollout_data_refs",
        "log",
    ):
        monkeypatch.setattr(driver, name, Mock())
    monkeypatch.setattr(driver.wandb, "run", None)
    monkeypatch.setattr(driver.object_store, "init_instance", Mock())
    monkeypatch.setattr(driver.startup_cache, "prepare", Mock())
    monkeypatch.setattr(driver.startup_cache, "publish_progress", Mock())
    monkeypatch.setattr(driver.startup_cache, "finish", AsyncMock())
    monkeypatch.setattr(driver.wiring, "launch_worker_manager", Mock(return_value=object()))
    monkeypatch.setattr(driver.wiring, "shutdown_worker_manager", AsyncMock())
    monkeypatch.setattr(
        driver.placement_group, "create_rollout_components", AsyncMock(return_value=(inference, manager, 1))
    )
    monkeypatch.setattr(driver.placement_group, "create_training_models", AsyncMock(return_value=(learner, None)))
    monkeypatch.setattr(driver.placement_group, "update_weights", AsyncMock())
    monkeypatch.setattr(
        driver,
        "EvalDispatcher",
        lambda *_: eval_dispatcher or SimpleNamespace(drain=AsyncMock(), dispatch=AsyncMock()),
    )
    monkeypatch.setattr(driver, "should_run_periodic_action", lambda *_: False)


@pytest.mark.parametrize("save_checkpoints", [True, False])
def test_named_stage_end_checkpoints_and_dispatches_full_background_eval_mid_run(
    monkeypatch, tmp_path, save_checkpoints
):
    """Completing stage1 mid-run checkpoints and dispatches all background eval tasks without stopping stage2."""
    exported = []

    async def fake_export(rollout_id, target):
        path = Path(target)
        path.mkdir(parents=True, exist_ok=True)
        (path / driver.HF_EXPORT_COMPLETE_MARKER).write_text("ok")
        exported.append((rollout_id, str(path)))

    dispatched = []

    class FakeCoordinator:
        def __init__(self, *_a):
            pass

        def dispatch(self, *_a, **_k):
            pass

        def dispatch_batch(self, milestones, *, final=False, stage_end=False, stage_end_update=None):
            if milestones:
                dispatched.append(([(u, str(p)) for u, p in milestones], final, stage_end, stage_end_update))

        def drain(self):
            return True

    monkeypatch.setattr(driver.background_eval, "Coordinator", FakeCoordinator)
    bg = {
        "name": "staged-test",
        "root": str(tmp_path),
        "initial": False,
        "final": False,
        "total_updates": 10,
        "tasks": [{"task": "gsm8k", "interval": 0}],
    }
    args = SimpleNamespace(
        olmo_core=SimpleNamespace(
            prompt_provider="pools",
            save_checkpoints=save_checkpoints,
            publication_mode="barrier",
            max_run_seconds=None,
            diagnostic_interval=0,
            engine_update_timeout=1,
            engine_drain_timeout=1,
        ),
        background_evaluation=bg,
        fully_async=True,
        offload_rollout=False,
        check_weight_update_equal=False,
        use_wandb=False,
        wandb_team="team",
        wandb_project="proj",
        wandb_mode="offline",
        start_rollout_id=0,
        num_rollout=3,
        rollout_batch_size=2,
        n_samples_per_prompt=4,
        global_batch_size=8,
        eval_interval=None,
        save_interval=None,
        save="checkpoint",
        save_trigger_sentinel=None,
        update_weights_interval=1,
        debug_exit_after_rollout=None,
    )
    # Rollout 0: stage1 in progress; Rollout 1: stage1 finishes; Rollout 2: stage2 in progress.
    exposures = [
        {
            "rollout/pool_stage/index": 0,
            "rollout/pool_stage/completed": 0,
            "rollout/pool_stage/completed_in_update": 0,
        },
        {
            "rollout/pool_stage/index": 1,
            "rollout/pool_stage/completed": 1,
            "rollout/pool_stage/completed_in_update": 1,
        },
        {
            "rollout/pool_stage/index": 1,
            "rollout/pool_stage/completed": 1,
            "rollout/pool_stage/completed_in_update": 0,
        },
    ]
    manager = SimpleNamespace(
        get=AsyncMock(side_effect=[{}, {}, {}]),
        core_publication_boundary=AsyncMock(),
        core_commit_exposure=AsyncMock(side_effect=exposures),
        save=AsyncMock(),
        dispose=AsyncMock(),
    )
    learner = SimpleNamespace(
        train=AsyncMock(),
        execute_workers=AsyncMock(),
        dispose=AsyncMock(),
        save_model=AsyncMock(),
        finalize_checkpoint=AsyncMock(),
        export_hf=AsyncMock(side_effect=fake_export),
    )
    inference = SimpleNamespace(prepare_rollout=AsyncMock(), dispose=AsyncMock())
    _patch_driver_runtime(monkeypatch, inference=inference, manager=manager, learner=learner)

    result = asyncio.run(driver.train(args))
    assert result["completed_rollout_ids"] == [0, 1, 2]
    # Checkpoint saved exclusively at rollout 1 (the end of stage1).
    if save_checkpoints:
        manager.save.assert_awaited_once_with(1)
        learner.save_model.assert_awaited_once_with(1, force_sync=True)
        learner.finalize_checkpoint.assert_awaited_once_with(1)
    else:
        manager.save.assert_not_awaited()
        learner.save_model.assert_not_awaited()
        learner.finalize_checkpoint.assert_not_awaited()
    # Permanent HF eval snapshot exported and full stage_end eval dispatched at update 2 (rollout 1).
    expected_snapshot = str(driver.background_eval.snapshot(tmp_path, 2))
    assert exported == [(1, expected_snapshot)]
    assert dispatched == [([(2, expected_snapshot)], False, True, 2)]


@pytest.mark.parametrize("exact_boundary", [True, False])
@pytest.mark.parametrize("save_checkpoints", [True, False])
def test_single_named_stage_exhaustion_checkpoints_and_evals_once(
    monkeypatch, tmp_path, exact_boundary, save_checkpoints
):
    """A single named stage checkpoints and runs full evaluation once on exhaustion (exact or remainder)."""
    exported = []

    async def fake_export(rollout_id, target):
        path = Path(target)
        path.mkdir(parents=True, exist_ok=True)
        (path / driver.HF_EXPORT_COMPLETE_MARKER).write_text("ok")
        exported.append((rollout_id, str(path)))

    dispatched = []

    class FakeCoordinator:
        def __init__(self, *_a):
            pass

        def dispatch(self, *_a, **_k):
            pass

        def dispatch_batch(self, milestones, *, final=False, stage_end=False, stage_end_update=None):
            if milestones:
                dispatched.append(([(u, str(p)) for u, p in milestones], final, stage_end, stage_end_update))

        def drain(self):
            return True

    monkeypatch.setattr(driver.background_eval, "Coordinator", FakeCoordinator)
    bg = {
        "name": "single-stage",
        "root": str(tmp_path),
        "initial": False,
        "final": False,
        "total_updates": 10,
        "tasks": [{"task": "gsm8k", "interval": 0}],
    }
    args = SimpleNamespace(
        olmo_core=SimpleNamespace(
            prompt_provider="pools",
            save_checkpoints=save_checkpoints,
            publication_mode="barrier",
            max_run_seconds=None,
            diagnostic_interval=0,
            engine_update_timeout=1,
            engine_drain_timeout=1,
        ),
        background_evaluation=bg,
        fully_async=True,
        offload_rollout=False,
        check_weight_update_equal=False,
        use_wandb=False,
        wandb_team="team",
        wandb_project="proj",
        wandb_mode="offline",
        start_rollout_id=0,
        num_rollout=10,
        rollout_batch_size=2,
        n_samples_per_prompt=4,
        global_batch_size=8,
        eval_interval=None,
        save_interval=None,
        save="checkpoint",
        save_trigger_sentinel=None,
        update_weights_interval=1,
        debug_exit_after_rollout=None,
    )
    exposures = [
        {
            "rollout/pool_stage/index": 0,
            "rollout/pool_stage/completed": int(exact_boundary),
            "rollout/pool_stage/completed_in_update": int(exact_boundary),
        }
    ]
    manager = SimpleNamespace(
        get=AsyncMock(side_effect=[{}, PromptPoolExhausted("single stage done")]),
        core_publication_boundary=AsyncMock(),
        core_commit_exposure=AsyncMock(side_effect=exposures),
        save=AsyncMock(),
        dispose=AsyncMock(),
    )
    learner = SimpleNamespace(
        train=AsyncMock(),
        execute_workers=AsyncMock(),
        dispose=AsyncMock(),
        save_model=AsyncMock(),
        finalize_checkpoint=AsyncMock(),
        export_hf=AsyncMock(side_effect=fake_export),
    )
    inference = SimpleNamespace(prepare_rollout=AsyncMock(), dispose=AsyncMock())
    _patch_driver_runtime(monkeypatch, inference=inference, manager=manager, learner=learner)

    result = asyncio.run(driver.train(args))
    assert result["pools_exhausted"] and result["completed_rollout_ids"] == [0]
    # Native checkpoint saved exactly once at rollout 0 in both exact and remainder cases.
    if save_checkpoints:
        manager.save.assert_awaited_once_with(0)
        learner.save_model.assert_awaited_once_with(0, force_sync=True)
        learner.finalize_checkpoint.assert_awaited_once_with(0)
    else:
        manager.save.assert_not_awaited()
        learner.save_model.assert_not_awaited()
        learner.finalize_checkpoint.assert_not_awaited()
    # HF eval snapshot exported exactly once at update 1 (rollout 0), and stage_end eval dispatched.
    expected_snapshot = str(driver.background_eval.snapshot(tmp_path, 1))
    assert exported == [(0, expected_snapshot)]
    assert any(call == ([(1, expected_snapshot)], False, True, 1) for call in dispatched)


def test_named_stage_end_triggers_inline_eval_and_cancels_prefetch(monkeypatch):
    eval_dispatcher = SimpleNamespace(dispatch=AsyncMock(), drain=AsyncMock())
    args = SimpleNamespace(
        olmo_core=SimpleNamespace(
            prompt_provider="pools",
            publication_mode="barrier",
            max_run_seconds=None,
            diagnostic_interval=0,
            engine_update_timeout=1,
            engine_drain_timeout=1,
        ),
        fully_async=True,
        offload_rollout=False,
        check_weight_update_equal=False,
        start_rollout_id=0,
        num_rollout=2,
        eval_interval=50,
        skip_eval_before_train=True,
        save_interval=None,
        save=None,
        save_trigger_sentinel=None,
        update_weights_interval=1,
        debug_exit_after_rollout=None,
    )
    exposures = [
        {
            "rollout/pool_stage/index": 1,
            "rollout/pool_stage/completed": 1,
            "rollout/pool_stage/completed_in_update": 1,
        },
        {
            "rollout/pool_stage/index": 1,
            "rollout/pool_stage/completed": 1,
            "rollout/pool_stage/completed_in_update": 0,
        },
    ]
    manager = SimpleNamespace(
        get=AsyncMock(side_effect=[{}, {}]),
        core_get_prepared=AsyncMock(return_value={}),
        core_prefetch=AsyncMock(),
        core_cancel_prepared=AsyncMock(),
        core_publication_boundary=AsyncMock(),
        core_commit_exposure=AsyncMock(side_effect=exposures),
        save=AsyncMock(),
        dispose=AsyncMock(),
    )
    learner = SimpleNamespace(
        train=AsyncMock(),
        execute_workers=AsyncMock(),
        dispose=AsyncMock(),
        save_model=AsyncMock(),
        finalize_checkpoint=AsyncMock(),
        export_hf=AsyncMock(),
    )
    inference = SimpleNamespace(prepare_rollout=AsyncMock(), dispose=AsyncMock())
    _patch_driver_runtime(
        monkeypatch, inference=inference, manager=manager, learner=learner, eval_dispatcher=eval_dispatcher
    )
    monkeypatch.setattr(driver.prepared_batch, "enabled", lambda _: True)

    result = asyncio.run(driver.train(args))
    assert result["completed_rollout_ids"] == [0, 1]
    # Prefetch started before train on rollout 0 must be cancelled before inline stage-end eval runs.
    manager.core_prefetch.assert_awaited_once_with(1)
    assert manager.core_cancel_prepared.await_count >= 1
    eval_dispatcher.dispatch.assert_awaited_once_with(0, force=True)


def test_unstaged_pool_exhaustion_does_not_force_inline_eval(monkeypatch):
    eval_dispatcher = SimpleNamespace(dispatch=AsyncMock(), drain=AsyncMock())
    args = SimpleNamespace(
        olmo_core=SimpleNamespace(
            prompt_provider="pools",
            publication_mode="barrier",
            max_run_seconds=None,
            diagnostic_interval=0,
            engine_update_timeout=1,
            engine_drain_timeout=1,
        ),
        fully_async=True,
        offload_rollout=False,
        check_weight_update_equal=False,
        start_rollout_id=0,
        num_rollout=5,
        eval_interval=50,
        skip_eval_before_train=True,
        save_interval=None,
        save=None,
        save_trigger_sentinel=None,
        update_weights_interval=1,
        debug_exit_after_rollout=None,
    )
    manager = SimpleNamespace(
        get=AsyncMock(side_effect=[{}, PromptPoolExhausted("empty")]),
        core_publication_boundary=AsyncMock(),
        core_commit_exposure=AsyncMock(return_value={"rollout/pool/math/trained": 1}),
        save=AsyncMock(),
        dispose=AsyncMock(),
    )
    learner = SimpleNamespace(
        train=AsyncMock(),
        execute_workers=AsyncMock(),
        dispose=AsyncMock(),
        save_model=AsyncMock(),
        finalize_checkpoint=AsyncMock(),
        export_hf=AsyncMock(),
    )
    inference = SimpleNamespace(prepare_rollout=AsyncMock(), dispose=AsyncMock())
    _patch_driver_runtime(
        monkeypatch, inference=inference, manager=manager, learner=learner, eval_dispatcher=eval_dispatcher
    )

    result = asyncio.run(driver.train(args))
    assert result["pools_exhausted"] and result["completed_rollout_ids"] == [0]
    eval_dispatcher.dispatch.assert_not_awaited()
    eval_dispatcher.drain.assert_awaited_once()


def test_saturated_periodic_inline_eval_still_forces_stage_end_eval_on_exhaustion(monkeypatch):
    """If a periodic snapshot inline eval was skipped as busy, final-stage exhaustion still forces it."""
    calls = []

    class FakeEvalDispatcher:
        def __init__(self):
            self.pending = [(99, object(), None)]
            self.drain = AsyncMock()

        async def dispatch(self, rollout_id, hf_dir=None, force=False):
            calls.append((rollout_id, force))
            if not force:
                # Simulate eval_overflow_policy="skip" dropping the periodic dispatch when pending is full.
                return
            self.pending = [(rollout_id, object(), None)]

    eval_dispatcher = FakeEvalDispatcher()
    args = SimpleNamespace(
        olmo_core=SimpleNamespace(
            prompt_provider="pools",
            publication_mode="barrier",
            max_run_seconds=None,
            diagnostic_interval=0,
            engine_update_timeout=1,
            engine_drain_timeout=1,
        ),
        fully_async=True,
        offload_rollout=False,
        check_weight_update_equal=False,
        start_rollout_id=0,
        num_rollout=5,
        eval_interval=1,
        eval_uses_snapshots=True,
        skip_eval_before_train=True,
        save_interval=None,
        save=None,
        save_trigger_sentinel=None,
        update_weights_interval=1,
        debug_exit_after_rollout=None,
    )
    manager = SimpleNamespace(
        get=AsyncMock(side_effect=[{}, PromptPoolExhausted("final stage remainder")]),
        core_publication_boundary=AsyncMock(),
        core_commit_exposure=AsyncMock(
            return_value={
                "rollout/pool_stage/index": 0,
                "rollout/pool_stage/completed": 0,
                "rollout/pool_stage/completed_in_update": 0,
            }
        ),
        save=AsyncMock(),
        dispose=AsyncMock(),
    )
    learner = SimpleNamespace(
        train=AsyncMock(),
        execute_workers=AsyncMock(),
        dispose=AsyncMock(),
        save_model=AsyncMock(),
        finalize_checkpoint=AsyncMock(),
        export_hf=AsyncMock(),
    )
    inference = SimpleNamespace(prepare_rollout=AsyncMock(), dispose=AsyncMock())
    _patch_driver_runtime(
        monkeypatch, inference=inference, manager=manager, learner=learner, eval_dispatcher=eval_dispatcher
    )
    monkeypatch.setattr(driver, "should_run_periodic_action", lambda _i, interval, *_: interval is not None)

    result = asyncio.run(driver.train(args))
    assert result["pools_exhausted"] and result["completed_rollout_ids"] == [0]
    assert calls == [(0, False), (0, True)]
    eval_dispatcher.drain.assert_awaited_once()


@pytest.mark.parametrize("mode", ["background", "inline"])
def test_resumed_named_stage_exhausting_on_first_collection_dispatches_stage_end_eval(monkeypatch, tmp_path, mode):
    """Resuming a staged run that exhausts on its first collection still evaluates the restored checkpoint."""
    manifest_path = tmp_path / "mixture.json"
    manifest_path.write_text(
        '{"sampling": {"policy": "weighted", "stages": [{"name": "stage1", "weights": {"math": 1.0}}]}}'
    )
    exported = []

    async def fake_export(rollout_id, target):
        path = Path(target)
        path.mkdir(parents=True, exist_ok=True)
        (path / driver.HF_EXPORT_COMPLETE_MARKER).write_text("ok")
        exported.append((rollout_id, str(path)))

    dispatched = []

    class FakeCoordinator:
        def __init__(self, *_a):
            pass

        def dispatch(self, *_a, **_k):
            pass

        def dispatch_batch(self, milestones, *, final=False, stage_end=False, stage_end_update=None):
            if milestones:
                dispatched.append(([(u, str(p)) for u, p in milestones], final, stage_end, stage_end_update))

        def drain(self):
            return True

    if mode == "background":
        monkeypatch.setattr(driver.background_eval, "Coordinator", FakeCoordinator)
    eval_dispatcher = SimpleNamespace(dispatch=AsyncMock(), drain=AsyncMock())
    bg = (
        {
            "name": "resumed-stage",
            "root": str(tmp_path),
            "initial": False,
            "final": False,
            "total_updates": 10,
            "tasks": [{"task": "gsm8k", "interval": 0}],
        }
        if mode == "background"
        else None
    )
    args = SimpleNamespace(
        olmo_core=SimpleNamespace(
            prompt_provider="pools",
            prompt_mixture=str(manifest_path),
            publication_mode="barrier",
            max_run_seconds=None,
            diagnostic_interval=0,
            engine_update_timeout=1,
            engine_drain_timeout=1,
        ),
        background_evaluation=bg,
        fully_async=True,
        offload_rollout=False,
        check_weight_update_equal=False,
        use_wandb=False,
        wandb_team="team",
        wandb_project="proj",
        wandb_mode="offline",
        start_rollout_id=3,
        load="checkpoint",
        num_rollout=10,
        rollout_batch_size=2,
        n_samples_per_prompt=4,
        global_batch_size=8,
        eval_interval=50 if mode == "inline" else None,
        skip_eval_before_train=True,
        save_interval=None,
        save="checkpoint",
        save_trigger_sentinel=None,
        update_weights_interval=1,
        debug_exit_after_rollout=None,
    )
    manager = SimpleNamespace(
        get=AsyncMock(side_effect=[PromptPoolExhausted("exhausted on resume")]),
        core_publication_boundary=AsyncMock(),
        core_commit_exposure=AsyncMock(),
        save=AsyncMock(),
        dispose=AsyncMock(),
    )
    learner = SimpleNamespace(
        train=AsyncMock(),
        execute_workers=AsyncMock(),
        dispose=AsyncMock(),
        save_model=AsyncMock(),
        finalize_checkpoint=AsyncMock(),
        export_hf=AsyncMock(side_effect=fake_export),
    )
    inference = SimpleNamespace(prepare_rollout=AsyncMock(), dispose=AsyncMock())
    _patch_driver_runtime(
        monkeypatch, inference=inference, manager=manager, learner=learner, eval_dispatcher=eval_dispatcher
    )

    result = asyncio.run(driver.train(args))
    assert result["pools_exhausted"] and result["completed_rollout_ids"] == []
    # Restored checkpoint (rollout 2) is already saved; no duplicate save.
    manager.save.assert_not_awaited()
    learner.save_model.assert_not_awaited()
    if mode == "background":
        expected_snapshot = str(driver.background_eval.snapshot(tmp_path, 3))
        assert exported == [(2, expected_snapshot)]
        assert dispatched == [([(3, expected_snapshot)], False, True, 3)]
    else:
        eval_dispatcher.dispatch.assert_awaited_once_with(2, force=True)
        eval_dispatcher.drain.assert_awaited_once()
