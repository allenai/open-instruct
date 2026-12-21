"""Exercise the real registered reward path with a task-gated emoji policy."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from open_instruct import test_miles_grading as grading_tests
from open_instruct import test_miles_run_spec as run_spec_tests
from open_instruct.miles.configuration import constraints
from open_instruct.miles.configuration.config import CoreConfig, RunConfig
from open_instruct.miles.datasets import run_data
from open_instruct.miles.rewards import emoji_reward, rewards


@pytest.fixture
def registry_path(tmp_path):
    path = tmp_path / "registry.json"
    path.write_text(
        json.dumps(
            {
                "task": {"factory": "open_instruct.miles.rewards.task_verifiers.MultiplicationVerifier"},
                "wrapper": {"factory": "open_instruct.miles.rewards.task_verifiers.R1FormatVerifier"},
            }
        )
    )
    return path


def grade(path, text, policy=None, *, status="completed", penalty=0.5, unlabeled=False, enabled=True):
    core = CoreConfig(
        reward_config=str(path),
        reward_final_answer_only=True,
        emoji_reward={"task_verifiers": {"task": 1.0}, "neutral_penalty": penalty, "apply_to_unlabeled": unlabeled}
        if enabled
        else None,
    )
    sample = grading_tests.item(text, target="42", name="task", status=status)
    sample.metadata["verifiers"][0]["weight"] = 2.0
    sample.metadata["verifiers"].append({"name": "wrapper", "target": None})
    if policy is not None:
        sample.metadata["emoji_policy"] = policy
    score = asyncio.run(rewards.registered_reward(SimpleNamespace(olmo_core=core), sample))
    return score, sample


@pytest.mark.parametrize(
    ("answer", "policy", "expected"),
    [
        ("<answer>42</answer> ✅", {"mode": "neutral"}, 2.0),
        ("<answer>41</answer> ✅", {"mode": "neutral"}, 1.0),
        ("<answer>42</answer>", {"mode": "neutral"}, 3.0),
        ("<answer>42</answer> 🎉", {"mode": "forbid"}, 2.5),
        ("<answer>42</answer> 👩🏽‍💻", {"mode": "require_exact", "emoji": ["👩🏽‍💻"]}, 3.0),
        ("<answer>42</answer> 🧑‍💻", {"mode": "require_exact", "emoji": ["👩🏽‍💻"]}, 2.5),
        ("<answer>42</answer>", {"mode": "require_exact", "emoji": ["👩🏽‍💻"]}, 2.5),
        ("<answer>42</answer> 1️⃣ 🇺🇸", {"mode": "require_count", "count": 2}, 3.0),
        ("<answer>42</answer> 1️⃣", {"mode": "require_count", "count": 2}, 2.5),
        ("<answer>42</answer> 🎉", {"mode": "ignore"}, 3.0),
        ("<answer>42</answer> ☀︎ ©", {"mode": "neutral"}, 3.0),
    ],
)
def test_discount_is_gated_and_applies_only_to_configured_task(registry_path, answer, policy, expected):
    score, sample = grade(registry_path, f"Private reasoning 🌟</think>{answer}", policy)
    assert score == expected
    task, wrapper = sample.metadata["reward_components"]
    assert wrapper["score"] == 1.0
    assert sum(component["weight"] * component["score"] for component in (task, wrapper)) == score
    if "task_score" in task:
        assert task["task_score"] == 1.0
        assert sample.metadata["grading"]["emoji_reward"]["task_verifiers"] == ["task"]


def test_default_and_truncation_preserve_reward_contract(registry_path):
    response = "thinking</think><answer>42</answer> 🌟"
    assert grade(registry_path, response)[0] == 3.0
    assert grade(registry_path, response, unlabeled=True)[0] == 2.0
    assert grade(registry_path, response, {"mode": "neutral"}, status="truncated")[0] == 0.0
    assert grade(registry_path, "Unfinished reasoning 🌟", {"mode": "neutral"})[0] == 0.0
    score, sample = grade(registry_path, response, {"mode": "neutral"}, enabled=False)
    assert score == 3.0 and "emoji_reward" not in sample.metadata["grading"]


@pytest.mark.parametrize(
    ("name", "fragment"), [("unknown", "unregistered task verifier"), ("wrapper", "answer or composite")]
)
def test_registry_checks_reward_targets_before_training(registry_path, name, fragment):
    core = CoreConfig(
        reward_config=str(registry_path), reward_final_answer_only=True, emoji_reward={"task_verifiers": {name: 1.0}}
    )
    with pytest.raises(ValueError, match=fragment):
        rewards.validate_registry(SimpleNamespace(olmo_core=core))


def test_run_spec_serializes_opt_in_and_preserves_disabled_native_arguments(tmp_path):
    fields = {"task_verifiers": {"task": 1.0}, "neutral_penalty": 0.5}
    with pytest.raises(ValueError, match="requires core.reward_final_answer_only"):
        run_spec_tests.spec(tmp_path, core={"emoji_reward": fields}).compile()
    with pytest.raises(ValueError, match="Open Instruct reward adapter"):
        run_spec_tests.spec(
            tmp_path,
            core={"reward_final_answer_only": True, "emoji_reward": fields},
            miles={"custom_rm_path": "custom.module.bypass_reward"},
        ).compile()
    enabled = run_spec_tests.spec(tmp_path, core={"reward_final_answer_only": True, "emoji_reward": fields}).compile()
    disabled = run_spec_tests.spec(tmp_path).compile()
    assert enabled.plan()["core"]["emoji_reward"]["neutral_penalty"] == 0.5
    argv = enabled.arguments()
    assert json.loads(argv[argv.index("--olmo-core-config") + 1])["emoji_reward"]["task_verifiers"] == {"task": 1.0}
    assert "emoji_reward" not in disabled.plan()["core"]


def test_native_validation_forwards_custom_rm_path_for_emoji_reward(tmp_path, monkeypatch):
    fields = {"task_verifiers": {"task": 1.0}, "neutral_penalty": 0.5}
    enabled = run_spec_tests.spec(tmp_path, core={"reward_final_answer_only": True, "emoji_reward": fields}).compile()
    resolved = enabled.resolved_miles()
    native_args = SimpleNamespace(**resolved, rollout_external=False)
    forwarded = constraints.native_values(native_args, set())
    assert forwarded["custom_rm_path"] == "open_instruct.miles.rewards.rewards.rollout_reward"
    RunConfig(enabled.core, forwarded).validate()

    # Non-adapter custom_rm_path must still be rejected through the native validation boundary.
    bad_args = SimpleNamespace(**{**resolved, "custom_rm_path": "custom.module.bypass_reward"}, rollout_external=False)
    with pytest.raises(ValueError, match="Open Instruct reward adapter"):
        RunConfig(enabled.core, constraints.native_values(bad_args, set())).validate()

    # Planning catches any future omission from NATIVE_VALIDATION_OPTIONS on CPU before launch.
    monkeypatch.setattr(
        constraints, "NATIVE_VALIDATION_OPTIONS", constraints.NATIVE_VALIDATION_OPTIONS - {"custom_rm_path"}
    )
    with pytest.raises(ValueError, match="Open Instruct reward adapter.*got None"):
        enabled.plan()


def test_prepare_data_rejects_malformed_emoji_policy_before_training(tmp_path, monkeypatch):
    hf = tmp_path / "hf"
    hf.mkdir()
    (hf / "tokenizer_config.json").write_text('{"chat_template": "template"}')
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps({"task": {"factory": "open_instruct.miles.rewards.task_verifiers.MultiplicationVerifier"}})
    )
    prompt_file = tmp_path / "train.jsonl"
    prompt_file.write_text(
        json.dumps(
            {
                "input": "prompt text",
                "metadata": {
                    "verifiers": [{"name": "task", "target": "42"}],
                    "emoji_policy": {"mode": "require_count", "count": True},
                },
            }
        )
        + "\n"
    )
    tokenizer = SimpleNamespace(chat_template="template", encode=lambda text, add_special_tokens=False: [1, 2, 3])
    monkeypatch.setattr(run_data, "_tokenizer", lambda _path: tokenizer)
    with pytest.raises(ValueError, match=r"train row 1:.*integer"):
        run_data.prepare_data(
            {"prompt_data": str(prompt_file), "reward_config": str(registry)},
            hf,
            tmp_path / "prepared",
            max_prompt_length=16,
            seed=1,
            emoji_reward_config={"task_verifiers": {"task": 1.0}, "neutral_penalty": 0.5},
        )


def test_policy_rejects_unqualified_or_malformed_targets():
    config = emoji_reward.Config({"task": 1.0})
    with pytest.raises(ValueError, match="qualified emoji"):
        emoji_reward.resolve_policy(config, {"mode": "require_exact", "emoji": ["not emoji"]})
    with pytest.raises(ValueError, match="integer"):
        emoji_reward.resolve_policy(config, {"mode": "require_count", "count": True})


@pytest.mark.parametrize(
    ("raw_score", "threshold", "floor", "penalty", "expected"),
    [
        # Below threshold keeps partial credit unchanged.
        (0.75, 1.0, 0.75, 0.5, 0.75),
        # Passing score discounts only headroom above floor, staying strictly above 0.75.
        (1.0, 1.0, 0.75, 0.5, 0.875),
        # Continuous verifier: floor at pass threshold scales smoothly from zero.
        (0.82, 0.80, 0.80, 0.5, 0.81),
        (0.80, 0.80, 0.80, 0.5, 0.80),
    ],
)
def test_task_floor_discounts_headroom_only(raw_score, threshold, floor, penalty, expected):
    config = emoji_reward.Config.from_mapping(
        {"task_verifiers": {"partial": threshold}, "task_floors": {"partial": floor}, "neutral_penalty": penalty}
    )
    parts = SimpleNamespace(response="Clean answer 🌟", gate=None, completion_status="completed")
    metadata = {"grading": {"components": {"partial": {"gate": None}}}}
    components = [{"name": "partial", "score": raw_score, "weight": 1.0, "cost": 0.0}]
    emoji_reward.adjust_components(config, parts, metadata, components, ("neutral", None))
    assert components[0]["score"] == pytest.approx(expected)
    if raw_score >= threshold:
        assert components[0]["task_score"] == raw_score
    else:
        assert "task_score" not in components[0]


@pytest.mark.parametrize(
    ("answer", "mode", "expected_score", "expected_discount"),
    [
        ("<answer>42</answer>", "neutral", 3.0, 0.0),
        ("<answer>42</answer> 🌟", "neutral", 2.5, 0.25),
        ("<answer>42</answer> 🌟 🎉", "neutral", 2.0, 0.50),
        ("<answer>42</answer> 🌟 🎉 🚀", "neutral", 1.7, 0.65),
        ("<answer>42</answer> 🌟 🎉 🚀 🔥", "neutral", 1.7, 0.65),
        # Explicit forbid still uses explicit_penalty (default 0.25), not the neutral schedule.
        ("<answer>42</answer> 🌟 🎉 🚀", "forbid", 2.5, 0.25),
    ],
)
def test_neutral_severity_schedule(registry_path, answer, mode, expected_score, expected_discount):
    core = CoreConfig(
        reward_config=str(registry_path),
        reward_final_answer_only=True,
        emoji_reward={"task_verifiers": {"task": 1.0}, "neutral_severity_penalties": [0.25, 0.50, 0.65]},
    )
    sample = grading_tests.item(f"Private reasoning</think>{answer}", target="42", name="task", status="completed")
    sample.metadata["verifiers"][0]["weight"] = 2.0
    sample.metadata["verifiers"].append({"name": "wrapper", "target": None})
    sample.metadata["emoji_policy"] = {"mode": mode}
    score = asyncio.run(rewards.registered_reward(SimpleNamespace(olmo_core=core), sample))
    assert score == pytest.approx(expected_score)
    assert sample.metadata["grading"]["emoji_reward"]["discount"] == pytest.approx(expected_discount)


@pytest.mark.parametrize(
    ("fields", "fragment"),
    [
        ({"task_verifiers": {"task": 1.0}, "task_floors": {"other": 0.5}}, "must also appear in"),
        ({"task_verifiers": {"task": 0.8}, "task_floors": {"task": 0.9}}, "<= 0.8"),
        ({"task_verifiers": {"task": 1.0}, "neutral_severity_penalties": []}, "nonempty list"),
        ({"task_verifiers": {"task": 1.0}, "neutral_severity_penalties": [0.5, 0.25]}, "non-decreasing"),
        (
            {"task_verifiers": {"task": 1.0}, "neutral_penalty": 0.1, "neutral_severity_penalties": [0.25, 0.5]},
            "cannot be combined",
        ),
    ],
)
def test_config_rejects_invalid_floors_and_severity_schedules(fields, fragment):
    with pytest.raises(ValueError, match=fragment):
        emoji_reward.Config.from_mapping(fields)
