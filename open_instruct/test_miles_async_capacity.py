"""CPU checks of fleet sizing, explicit overrides, and bounded discard accounting."""

import pytest

from open_instruct.miles.configuration import async_capacity, validation
from open_instruct.miles.configuration.run_spec import RunSpec


def configured(tmp_path, **sections):
    return RunSpec.from_dict(
        {
            "schema_version": 1,
            "name": "capacity-test",
            "model": {"source": "model", "format": "hf"},
            "output": {"root": str(tmp_path / "run")},
            "data": {"tasks": [{"task": "gsm8k", "train_count": 32, "eval_count": 16}]},
            "async": {"fully_async": True},
            **sections,
        },
        config_path=tmp_path / "run.toml",
    )


def test_scaling_engines_scales_producer_but_not_completed_buffer(tmp_path):
    small = configured(tmp_path, inference={"gpus": 2}).compile()
    big = configured(tmp_path, inference={"gpus": 32}).compile()
    tp = configured(tmp_path, inference={"gpus": 32, "rollout_tensor_parallel_size": 4}).compile()
    assert small.miles["async_max_concurrent_samples"] == 256
    assert big.miles["async_max_concurrent_samples"] == 4096
    assert tp.miles["async_max_concurrent_samples"] == 1024
    for config in (small, big, tp):
        assert config.plan()["async_capacity"]["completed_buffer_samples"] == 64
        assert "--async-max-concurrent-samples" in config.arguments()


def test_explicit_budget_is_preserved_and_warned(tmp_path):
    config = configured(tmp_path, inference={"gpus": 8}, miles={"async_max_concurrent_samples": 32}).compile()
    report = config.plan()["async_capacity"]
    assert report["producer_sample_budget"] == 32
    assert any("below 512" in warning for warning in report["warnings"])


@pytest.mark.parametrize("running", [16, 64, 128])
def test_http_headroom_tracks_engine_limit_without_growing_gpu_batches(tmp_path, running):
    config = configured(tmp_path, inference={"gpus": 12, "sglang_max_running_requests": running}).compile()
    report = config.plan()["async_capacity"]
    assert config.miles["sglang_max_running_requests"] == running
    assert report["requested_engine_slots"] == 12 * running
    assert report["global_http_slots"] == report["producer_sample_budget"] == 24 * running


@pytest.mark.parametrize(
    "http,producer,warn", [(32, 768, True), (64, 768, True), (64, 1536, False), (128, 768, True), (128, 1536, False)]
)
def test_one_wave_warning_covers_both_end_to_end_limits(tmp_path, http, producer, warn):
    config = configured(
        tmp_path,
        inference={"gpus": 12, "sglang_server_concurrency": http, "sglang_max_running_requests": 64},
        miles={"async_max_concurrent_samples": producer},
    ).compile()
    report = config.plan()["async_capacity"]
    assert report["global_http_slots"] == 12 * http
    assert report["producer_sample_budget"] == producer
    one_wave = [w for w in report["warnings"] if "Producer budget equals one wave" in w]
    assert bool(one_wave) is warn
    assert all("sglang_server_concurrency" not in w for w in one_wave)


def test_defaults_respect_http_limit_and_round_up_groups(tmp_path):
    config = configured(
        tmp_path, inference={"gpus": 3, "sglang_server_concurrency": 11, "sglang_max_running_requests": 64}
    ).compile()
    assert config.miles["async_max_concurrent_samples"] == 72
    assert any("global HTTP semaphore" in w for w in config.plan()["async_capacity"]["warnings"])


def test_sync_and_unresolved_raw_settings_are_not_sized():
    assert async_capacity.report({}, 1) == {"enabled": False, "warnings": []}
    assert async_capacity.report({"fully_async": True}, 1)["producer_sample_budget"] is None


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_producer_limits_fail_early(value):
    with pytest.raises(ValueError, match="async_max_concurrent_samples"):
        validation.runtime_values({"async_max_concurrent_samples": value})


def test_subgroup_buffer_fails_early():
    with pytest.raises(ValueError, match="whole prompt group"):
        validation.runtime_values(
            {"fully_async": True, "rollout_batch_size": 4, "async_data_buffer_capacity_factor": 0.1}
        )


def test_capacity_warning_uses_actual_group_rounding_and_batch_budget():
    report = async_capacity.report(
        {
            "fully_async": True,
            "rollout_batch_size": 4,
            "n_samples_per_prompt": 4,
            "global_batch_size": 8,
            "async_max_concurrent_samples": 7,
            "async_data_buffer_capacity_factor": 4,
        },
        1,
    )
    assert report["producer_sample_budget"] == 4
    assert any("whole groups" in w for w in report["warnings"])
    assert any("expire" in w for w in report["warnings"])


def test_producer_headroom_and_partial_groups_are_explained(tmp_path):
    config = configured(tmp_path, inference={"gpus": 32}, miles={"rollout_submission_granularity": "sample"}).compile()
    warnings = config.plan()["async_capacity"]["warnings"]
    assert any("not a predicted age" in w for w in warnings)
    assert any("retained siblings" in w for w in warnings)


def test_async_run_spec_keeps_auto_jit_pacing_opt_in_and_allows_explicit_enable(tmp_path):
    # Omitted field must stay off so older runs resumed on the new runtime do not silently change pacing.
    default_config = configured(tmp_path, inference={"gpus": 8}).compile()
    assert default_config.miles.get("async_auto_jit_pacing", False) is False
    assert "--async-auto-jit-pacing" not in default_config.arguments()
    default_report = default_config.plan()["async_capacity"]
    assert default_report["auto_jit_pacing"] is False
    assert default_report["jit_min_retained_batches"] is None

    enabled = configured(
        tmp_path, inference={"gpus": 8}, **{"async": {"fully_async": True, "async_auto_jit_pacing": True}}
    ).compile()
    assert enabled.miles["async_auto_jit_pacing"] is True
    assert "--async-auto-jit-pacing" in enabled.arguments()
    enabled_report = enabled.plan()["async_capacity"]
    assert enabled_report["auto_jit_pacing"] is True
    assert enabled_report["jit_min_retained_batches"] == 2.0
    assert enabled_report["jit_initial_retained_batches"] == 3.0
    assert not any("retained siblings" in w for w in enabled_report["warnings"])

    fixed_cap = configured(
        tmp_path, inference={"gpus": 8}, **{"async": {"fully_async": True, "async_max_retained_batches": 4.0}}
    ).compile()
    assert fixed_cap.miles["async_max_retained_batches"] == 4.0
    assert fixed_cap.miles.get("async_auto_jit_pacing", False) is False
    assert "--async-max-retained-batches" in fixed_cap.arguments()
    assert "--async-auto-jit-pacing" not in fixed_cap.arguments()
    fixed_report = fixed_cap.plan()["async_capacity"]
    assert fixed_report["max_retained_batches"] == 4.0
    assert fixed_report["jit_max_retained_batches"] is None

    capped_jit = configured(
        tmp_path,
        inference={"gpus": 8},
        **{"async": {"fully_async": True, "async_auto_jit_pacing": True, "async_max_retained_batches": 4.0}},
    ).compile()
    assert capped_jit.miles["async_max_retained_batches"] == 4.0
    assert capped_jit.miles["async_auto_jit_pacing"] is True
    assert "--async-max-retained-batches" in capped_jit.arguments()
    assert "--async-auto-jit-pacing" in capped_jit.arguments()
    capped_report = capped_jit.plan()["async_capacity"]
    assert capped_report["max_retained_batches"] == 4.0
    assert capped_report["jit_max_retained_batches"] == 4.0


@pytest.mark.parametrize("value", [0, 0.5, -1, float("nan"), float("inf"), True])
def test_invalid_retained_batches_fail_early(value):
    with pytest.raises(ValueError, match="async_max_retained_batches"):
        validation.runtime_values({"fully_async": True, "async_max_retained_batches": value})


def test_huge_finite_retained_batches_do_not_overflow_report():
    report = async_capacity.report(
        {
            "fully_async": True,
            "rollout_batch_size": 256,
            "n_samples_per_prompt": 8,
            "global_batch_size": 2048,
            "async_max_retained_batches": 1e308,
        },
        1,
    )
    assert report["max_retained_groups"] is None
    assert report["max_retained_samples"] is None


def test_retained_controls_require_fully_async():
    with pytest.raises(ValueError, match="fully_async"):
        validation.runtime_values({"fully_async": False, "async_max_retained_batches": 4.0})
    with pytest.raises(ValueError, match="fully_async"):
        validation.runtime_values({"fully_async": False, "async_auto_jit_pacing": True})


def test_combined_group_backlog_warns_even_when_each_limit_looks_small():
    options = dict(
        fully_async=True,
        n_samples_per_prompt=4,
        rollout_batch_size=8,
        global_batch_size=32,
        async_max_concurrent_samples=64,
        async_data_buffer_capacity_factor=1,
        rollout_submission_granularity="group",
    )
    report = async_capacity.report(options, 2)
    assert report["owned_plus_buffer_samples"] == 96
    assert any("retain 3 future" in warning for warning in report["warnings"])
    report = async_capacity.report(options | {"async_max_concurrent_samples": 32}, 2)
    assert report["owned_plus_buffer_samples"] == 64
    assert not any("future optimizer batches" in warning for warning in report["warnings"])
