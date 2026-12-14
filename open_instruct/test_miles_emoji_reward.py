"""Exercise the real registered reward path with a task-gated emoji policy."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from open_instruct import test_miles_grading as grading_tests
from open_instruct import test_miles_run_spec as run_spec_tests
from open_instruct.miles.configuration.config import CoreConfig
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
    enabled = run_spec_tests.spec(tmp_path, core={"reward_final_answer_only": True, "emoji_reward": fields}).compile()
    disabled = run_spec_tests.spec(tmp_path).compile()
    assert enabled.plan()["core"]["emoji_reward"]["neutral_penalty"] == 0.5
    argv = enabled.arguments()
    assert json.loads(argv[argv.index("--olmo-core-config") + 1])["emoji_reward"]["task_verifiers"] == {"task": 1.0}
    assert "emoji_reward" not in disabled.plan()["core"]


def test_policy_rejects_unqualified_or_malformed_targets():
    config = emoji_reward.Config({"task": 1.0})
    with pytest.raises(ValueError, match="qualified emoji"):
        emoji_reward.resolve_policy(config, {"mode": "require_exact", "emoji": ["not emoji"]})
    with pytest.raises(ValueError, match="integer"):
        emoji_reward.resolve_policy(config, {"mode": "require_count", "count": True})
