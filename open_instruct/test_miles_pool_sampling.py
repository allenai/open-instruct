"""The same labeled inventory supports independent finite selection policies."""

import copy
import random
from collections import Counter
from types import SimpleNamespace

import pytest

from open_instruct import test_miles_pool_exposure, test_miles_prompt_replay, test_miles_run_spec
from open_instruct.miles.datasets import run_data
from open_instruct.miles.rollout import pool_provider, pool_sampling

POLICIES = ("shuffle", "uniform", "weighted", "exposure")


def make(policy, sizes=(80, 240), replay=None):
    samples = [
        SimpleNamespace(
            prompt=f"{name}-{i}",
            metadata={
                "sampling_pool": name,
                "pool_id": name,
                "mixture_source": "same-source",
                "verifiers": [{"name": "math", "target": "42"}],
            },
        )
        for name, count in zip(("math", "if"), sizes, strict=True)
        for i in range(count)
    ]
    sampling = {"policy": policy}
    if policy == "weighted":
        sampling["weights"] = {"math": 3, "if": 1, "empty": 9}
    return pool_provider.PoolPromptProvider(
        samples,
        pools={n: {"label": n} for n in ("math", "if", "empty")},
        seed=17,
        shuffle=True,
        identity="fixture",
        sampling=sampling,
        replay=replay,
    )


@pytest.mark.parametrize("policy", POLICIES)
def test_every_policy_exhausts_each_fresh_row_once_and_restores(policy):
    p = make(policy)
    first = p.next_samples(17)
    p.commit(0, [s.metadata["pool_selection_id"] for s in first[:8]])
    restored = make(policy)
    restored.load_state_dict(p.state_dict())
    tail = p.next_samples(303)
    assert tail == restored.next_samples(303)
    assert len({s.prompt for s in first + tail}) == 320
    assert p.proposed == {"math": 80, "if": 240}
    assert not p.available()
    with pytest.raises(StopIteration):
        p.next_samples(1)
    assert any(k.endswith("/target") for k in p.metrics()) == (policy == "exposure")


@pytest.mark.parametrize("policy,expected", [("shuffle", 0.25), ("uniform", 0.5), ("weighted", 0.75)])
def test_draw_policy_and_outcome_independence(policy, expected):
    p, other = make(policy, (5000, 15000)), make(policy, (5000, 15000))
    count = Counter()
    for i in range(2000):
        a, b = p.next_samples(1)[0], other.next_samples(1)[0]
        assert a == b
        count[a.metadata["sampling_pool"]] += 1
        p.commit(i, [a.metadata["pool_selection_id"]])
        test_miles_pool_exposure.discard(other, b)
    assert abs(count["math"] / 2000 - expected) < 0.04
    assert p.proposed["empty"] == 0


def test_global_shuffle_is_one_permutation_not_round_robin_pools():
    expected = [f"{name}-{i}" for name, count in [("math", 80), ("if", 240)] for i in range(count)]
    random.Random(17).shuffle(expected)
    assert [s.prompt for s in make("shuffle").next_samples(320)] == expected


@pytest.mark.parametrize("policy", POLICIES)
def test_policy_identity_and_atomic_selection_rollback(policy):
    p = make(policy)
    p.next_samples(5)
    snapshot = p.selection_state_dict()
    expected = p.next_samples(10)
    p.load_selection_state_dict(snapshot)
    assert p.next_samples(10) == expected
    other = make("uniform" if policy != "uniform" else "shuffle")
    with pytest.raises(ValueError, match="identity"):
        other.load_state_dict(p.state_dict())


@pytest.mark.parametrize("policy", POLICIES)
def test_selection_rollback_does_not_copy_or_replace_outstanding_metadata(policy):
    class DoNotCopy:
        def __deepcopy__(self, memo):
            raise AssertionError("Selection traversed outstanding prompt metadata")

    p = make(policy)
    p.next_samples(5)
    existing = dict(p.pending)
    for entry in existing.values():
        entry["metadata"]["large_target"] = DoNotCopy()
    # The bridge itself deep-copies the snapshot before attempting delivery.
    snapshot = copy.deepcopy(p.selection_state_dict())
    expected = p.next_samples(10)
    p.load_selection_state_dict(snapshot)
    assert p.pending.keys() == existing.keys()
    assert all(p.pending[key] is value for key, value in existing.items())
    assert p.next_samples(10) == expected


@pytest.mark.parametrize("policy", POLICIES)
def test_replay_is_optional_and_preserves_fresh_inventory(policy):
    replay = dict(fraction=0.5, window=1, max_successes=0, truncation="any", length_drop=0.1)
    p = make(policy, (12, 12), replay)
    baseline = make(policy, (12, 12))
    baseline_order = [s.prompt for s in baseline.next_samples(24)]
    fresh, reviews, candidates = [], [], set()
    for step in range(100):
        if not p.available():
            break
        sample = p.next_samples(1)[0]
        pool = sample.metadata["sampling_pool"]
        if sample.metadata["prompt_replay_review"]:
            reviews.append(sample)
            assert sample.prompt in candidates
            assert sample.metadata["verifiers"] == [{"name": "math", "target": "42"}]
            record = test_miles_prompt_replay.record(sample, rewards=(0, 1, 1, 1), tokens=30)
        else:
            fresh.append(sample.prompt)
            first = not any(prompt.startswith(pool + "-") for prompt in candidates)
            if first:
                candidates.add(sample.prompt)
            record = test_miles_prompt_replay.record(
                sample,
                rewards=(0, 0, 0, 0) if first else (0, 1, 1, 1),
                caps=4 if first else 0,
                tokens=100 if first else 50,
            )
        p.feedback([record])
        if record["filter_decision"] != "filtered":
            p.commit(step, [sample.metadata["pool_selection_id"]])
        if step == 5:
            restored = make(policy, (12, 12), replay)
            restored.load_state_dict(p.state_dict())
            assert restored.state_dict() == p.state_dict()
    assert not p.available()
    assert len(fresh) == len(set(fresh)) == 24
    assert reviews
    assert len(reviews) <= p.draws * 0.5
    if policy == "shuffle":
        assert fresh == baseline_order


@pytest.mark.parametrize(
    "sampling",
    [
        {"policy": "unknown"},
        {"policy": "uniform", "weights": {"math": 1}},
        {"policy": "weighted"},
        {"policy": "weighted", "weights": {"other": 1}},
        *[{"policy": "weighted", "weights": {"math": x}} for x in [0, -1, True, float("nan"), float("inf")]],
        {"policy": "shuffle", "typo": 1},
        {"policy": "uniform", "stages": [{"name": "s1", "weights": {"math": 1}}]},
        {"policy": "weighted", "weights": {"math": 1}, "stages": [{"name": "s1", "weights": {"math": 1}}]},
        {"policy": "weighted", "stages": []},
        {"policy": "weighted", "stages": [{"name": "", "weights": {"math": 1}}]},
        {"policy": "weighted", "stages": [{"name": " s1 ", "weights": {"math": 1}}]},
        {
            "policy": "weighted",
            "stages": [
                {"name": "s1", "weights": {"math": 1}, "transition": "on_exhaustion"},
                {"name": "s1", "weights": {"math": 1}},
            ],
        },
        {
            "policy": "weighted",
            "stages": [{"name": "s1", "weights": {"math": 1}}, {"name": "s2", "weights": {"math": 1}}],
        },
        {
            "policy": "weighted",
            "stages": [
                {"name": "s1", "weights": {"math": 1}, "transition": "after_updates"},
                {"name": "s2", "weights": {"math": 1}},
            ],
        },
        {
            "policy": "weighted",
            "stages": [
                {"name": "s1", "weights": {"math": 1}, "transition": "on_exhaustion"},
                {"name": "s2", "weights": {"math": 1}, "transition": "on_exhaustion"},
            ],
        },
        {"policy": "weighted", "stages": [{"name": "s1", "weights": {"math": 0}}]},
        {"policy": "weighted", "stages": [{"name": "s1", "weights": {"other": 1}}]},
        {"policy": "weighted", "stages": [{"name": "s1", "weights": {"math": 1}, "extra": True}]},
    ],
)
def test_invalid_sampling_is_rejected(sampling):
    with pytest.raises(ValueError):
        pool_sampling.validate(sampling, {"math": {"label": "math"}})


def test_zero_weight_pool_is_never_sampled_or_leaked():
    samples = [
        SimpleNamespace(prompt=f"{name}-{i}", metadata={"sampling_pool": name, "pool_id": name})
        for name, count in (("math", 12), ("hard_math", 20))
        for i in range(count)
    ]
    provider = pool_provider.PoolPromptProvider(
        samples,
        pools={"math": {"label": "math"}, "hard_math": {"label": "hard_math"}},
        seed=7,
        shuffle=True,
        identity="zero-weight",
        sampling={"policy": "weighted", "weights": {"math": 30.0, "hard_math": 0.0}},
    )
    drawn = provider.next_samples(12)
    assert all(s.metadata["sampling_pool"] == "math" for s in drawn)
    assert provider.proposed["hard_math"] == 0
    assert not provider.available()
    with pytest.raises(StopIteration):
        provider.next_samples(1)


def _staged_provider(sizes=(6, 10), *, seed=11, stages=None, replay=None):
    samples = [
        SimpleNamespace(
            prompt=f"{name}-{i}",
            metadata={
                "sampling_pool": name,
                "pool_id": name,
                "mixture_source": "same-source",
                "verifiers": [{"name": "math", "target": "42"}],
            },
        )
        for name, count in zip(("math", "hard_math"), sizes, strict=True)
        for i in range(count)
    ]
    if stages is None:
        stages = [
            {"name": "stage1", "weights": {"math": 30.0, "hard_math": 0.0}, "transition": "on_exhaustion"},
            {"name": "stage2", "weights": {"math": 0.0, "hard_math": 30.0}},
        ]
    return pool_provider.PoolPromptProvider(
        samples,
        pools={"math": {"label": "math"}, "hard_math": {"label": "hard_math"}},
        seed=seed,
        shuffle=True,
        identity="staged",
        sampling={"policy": "weighted", "stages": stages},
        replay=replay,
    )


def test_stages_transition_on_exhaustion_across_incomplete_batch():
    provider = _staged_provider(sizes=(6, 10))
    assert provider.active_stage() == "stage1"
    assert provider.metrics()["rollout/pool_stage/index"] == 0
    assert provider.metrics()["rollout/pool/hard_math/stage_weight"] == 0.0

    # Batch 0 draws strictly from stage1 (4 of 6 math rows).
    batch0 = provider.next_samples(4)
    assert all(s.metadata["sampling_pool"] == "math" for s in batch0)
    assert all(s.metadata["sampling_stage"] == "stage1" for s in batch0)
    assert provider.proposed["hard_math"] == 0
    provider.commit(0, [s.metadata["pool_selection_id"] for s in batch0])

    # Batch 1 requests 4 rows when stage1 only has 2 left: must NOT exhaust early;
    # carries the remaining 2 stage1 rows and opens stage2 for the remaining 2 slots.
    boundary = provider.next_samples(4)
    assert [s.metadata["sampling_pool"] for s in boundary] == ["math", "math", "hard_math", "hard_math"]
    assert [s.metadata["sampling_stage"] for s in boundary] == ["stage1", "stage1", "stage2", "stage2"]
    assert provider.active_stage() == "stage2"
    assert provider.metrics()["rollout/pool_stage/index"] == 1
    assert provider.metrics()["rollout/pool/math/stage_weight"] == 0.0
    assert provider.metrics()["rollout/pool/hard_math/stage_weight"] == 30.0
    assert provider.available()
    provider.commit(1, [s.metadata["pool_selection_id"] for s in boundary])

    # Remaining 8 rows come strictly from stage2, then full exhaustion fires.
    tail = provider.next_samples(8)
    assert all(s.metadata["sampling_pool"] == "hard_math" for s in tail)
    assert all(s.metadata["sampling_stage"] == "stage2" for s in tail)
    assert not provider.available()
    with pytest.raises(StopIteration, match="All named pools exhausted"):
        provider.next_samples(1)


@pytest.mark.parametrize("checkpoint_draws", [4, 6, 8])
def test_stages_checkpoint_and_restart_at_boundary(checkpoint_draws):
    """Restart before, exactly on, and immediately after the stage1->stage2 boundary."""
    baseline = _staged_provider(sizes=(6, 10))
    provider = _staged_provider(sizes=(6, 10))

    # Draw up to the checkpoint point (leaving the last 2 prompts pending in every case).
    drawn = provider.next_samples(checkpoint_draws)
    base_drawn = baseline.next_samples(checkpoint_draws)
    assert drawn == base_drawn

    # Commit all but the last 2 so pending work straddles or sits directly on the boundary.
    to_commit = [s.metadata["pool_selection_id"] for s in drawn[:-2]]
    if to_commit:
        provider.commit(0, to_commit)
        baseline.commit(0, to_commit)

    # At checkpoint_draws == 6, stage1 is completely empty yet stage_index is still 0;
    # available() must still report True because stage2 has rows waiting.
    assert provider.available()
    saved = provider.state_dict()
    assert saved["stage_index"] == (0 if checkpoint_draws <= 6 else 1)

    restored = _staged_provider(sizes=(6, 10))
    restored.load_state_dict(saved)
    assert restored.state_dict() == saved
    assert restored.available()

    # Commit the straddling pending prompts after restart; original pool/stage metadata is intact.
    pending_ids = [s.metadata["pool_selection_id"] for s in drawn[-2:]]
    restored.commit(1, pending_ids)
    baseline.commit(1, pending_ids)

    remaining = 16 - checkpoint_draws
    assert restored.next_samples(remaining) == baseline.next_samples(remaining)
    assert restored.active_stage() == "stage2"
    assert not restored.available()


def test_stages_skip_already_exhausted_intermediate_stage():
    stages = [
        {"name": "stage1", "weights": {"math": 1.0, "hard_math": 0.0}, "transition": "on_exhaustion"},
        {"name": "empty_middle", "weights": {"math": 1.0, "hard_math": 0.0}, "transition": "on_exhaustion"},
        {"name": "stage3", "weights": {"math": 0.0, "hard_math": 1.0}},
    ]
    provider = _staged_provider(sizes=(3, 5), stages=stages)
    drawn = provider.next_samples(8)
    assert [s.metadata["sampling_stage"] for s in drawn] == ["stage1"] * 3 + ["stage3"] * 5
    assert provider.active_stage() == "stage3"
    assert not provider.available()


def test_stages_selection_rollback_and_corrupt_stage_index():
    provider = _staged_provider(sizes=(2, 3))
    snapshot = copy.deepcopy(provider.selection_state_dict())
    assert snapshot["stage_index"] == 0

    # Drawing 6 exceeds total capacity (2 + 3 = 5) after crossing into stage2; rollback restores stage_index=0.
    with pytest.raises(StopIteration):
        provider.next_samples(6)
    assert provider.stage_index == 1
    provider.load_selection_state_dict(snapshot)
    assert provider.stage_index == 0
    assert provider.draws == 0
    assert provider.next_samples(5)[0].metadata["sampling_stage"] == "stage1"
    assert provider.stage_index == 1

    # Corrupt stage_index or completed_stages must fail load_state_dict without mutating provider state.
    good = provider.state_dict()
    for bad_index in (-1, 2, True, "1", None):
        broken = copy.deepcopy(good)
        broken["stage_index"] = bad_index
        with pytest.raises(ValueError, match="stage index"):
            provider.load_state_dict(broken)
    for bad_completed in (-1, 3, True, "1", None):
        broken = copy.deepcopy(good)
        broken["completed_stages"] = bad_completed
        with pytest.raises(ValueError, match="completed stages"):
            provider.load_state_dict(broken)
    assert provider.state_dict() == good


def test_stages_do_not_revert_after_late_stage1_feedback():
    replay = dict(fraction=1.0, window=1, max_successes=0, truncation="any", length_drop=0.1)
    provider = _staged_provider(sizes=(2, 4), replay=replay)
    # Exhaust stage1 and open stage2 while stage1 prompts are still pending.
    s1_a, s1_b, s2_a = provider.next_samples(3)
    assert provider.active_stage() == "stage2"
    # Deliver feedback that would otherwise unlock a replay candidate inside stage1's pool.
    provider.feedback([test_miles_prompt_replay.record(s1_a, rewards=(0, 0), caps=2, tokens=100)])
    provider.feedback(
        [test_miles_prompt_replay.record(s1_b, rewards=(0, 1), caps=0, tokens=20, filter_decision="passed")]
    )
    # Stage progression is monotonic: stage2 continues drawing from hard_math, never reverting to stage1.
    next_batch = provider.next_samples(3)
    assert all(s.metadata["sampling_pool"] == "hard_math" for s in next_batch)
    assert all(s.metadata["sampling_stage"] == "stage2" for s in next_batch)
    assert provider.completed_stages == 0
    # Once stage1's pending selections commit, stage1 completes despite the late replay candidate.
    provider.commit(0, [s1_b.metadata["pool_selection_id"], s2_a.metadata["pool_selection_id"]])
    assert provider.completed_stages == 1
    assert provider.last_commit_completed_stages == 1


def test_single_named_stage_samples_and_completes_cleanly(tmp_path):
    stages = [{"name": "stage1", "weights": {"math": 30.0, "hard_math": 0.0}}]
    provider = _staged_provider(sizes=(4, 6), stages=stages)
    assert provider.active_stage() == "stage1"
    assert provider.metrics()["rollout/pool_stage/index"] == 0
    assert provider.metrics()["rollout/pool_stage/completed"] == 0

    first = provider.next_samples(2)
    assert all(s.metadata["sampling_pool"] == "math" for s in first)
    assert all(s.metadata["sampling_stage"] == "stage1" for s in first)
    provider.commit(0, [s.metadata["pool_selection_id"] for s in first])
    assert provider.completed_stages == 0
    assert provider.last_commit_completed_stages == 0

    second = provider.next_samples(2)
    assert not provider.available()
    provider.commit(1, [s.metadata["pool_selection_id"] for s in second])
    assert provider.completed_stages == 1
    assert provider.last_commit_completed_stages == 1
    assert provider.proposed["hard_math"] == 0
    with pytest.raises(StopIteration, match="All named pools exhausted"):
        provider.next_samples(1)

    # Single named stage also compiles through RunSpec with no transition key.
    data = {
        "sources": [{"name": "one", "prompt_data": "/p.jsonl", "reward_config": "/r.json"}],
        "pools": {"math": {"label": "math"}, "hard_math": {"label": "hard_math"}},
        "sampling": {"policy": "weighted", "stages": stages},
    }
    spec = test_miles_run_spec.spec(
        tmp_path,
        data=data,
        records={"enabled": True, "root": "/records"},
        core={"prepared_batch_overlap": False},
        **{"async": {"fully_async": True}},
    )
    assert spec.compile().core.prompt_provider == "pools"
    assert spec.data["sampling"]["stages"] == stages


def test_zero_weight_and_stages_compile_through_run_spec(tmp_path):
    data = {
        "sources": [{"name": "one", "prompt_data": "/p.jsonl", "reward_config": "/r.json"}],
        "pools": {"math": {"label": "math"}, "hard_math": {"label": "hard_math"}},
        "sampling": {
            "policy": "weighted",
            "stages": [
                {"name": "stage1", "weights": {"math": 30.0, "hard_math": 0.0}, "transition": "on_exhaustion"},
                {"name": "stage2", "weights": {"math": 0.0, "hard_math": 30.0}},
            ],
        },
    }
    spec = test_miles_run_spec.spec(
        tmp_path,
        data=data,
        records={"enabled": True, "root": "/records"},
        core={"prepared_batch_overlap": False},
        **{"async": {"fully_async": True}},
    )
    assert spec.compile().core.prompt_provider == "pools"
    assert spec.data["sampling"]["stages"][1]["weights"]["hard_math"] == 30.0


@pytest.mark.parametrize("policy", POLICIES)
def test_policy_compiles_through_public_run_spec(policy, tmp_path):
    data = {
        "sources": [{"name": "one", "prompt_data": "/p.jsonl", "reward_config": "/r.json"}],
        "pools": {"math": {"label": "math"}},
        "sampling": {"policy": policy},
    }
    if policy == "weighted":
        data["sampling"]["weights"] = {"math": 3}
    spec = test_miles_run_spec.spec(
        tmp_path,
        data=data,
        records={"enabled": True, "root": "/records"},
        core={"prepared_batch_overlap": False},
        **{"async": {"fully_async": True}},
    )
    assert spec.compile().core.prompt_provider == "pools"
    assert spec.data["sampling"] == data["sampling"]
    bad = copy.deepcopy(data)
    bad.pop("pools")
    with pytest.raises(ValueError, match="requires data.pools"):
        run_data.validate_data(bad)
