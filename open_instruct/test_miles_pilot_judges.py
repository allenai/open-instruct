import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from open_instruct.miles.errors import InputError
from open_instruct.miles.rewards import general_judge, judge_registry, judging, pilot_rubrics


@pytest.fixture
def registry(monkeypatch):
    judge = {"mode": "external", "model": "test-judge", "endpoint": "http://judge.invalid/v1"}
    config = judging.parse(
        {
            "judges": {"test": judge},
            "rubrics": {
                "boxed": {"profile": pilot_rubrics.BOXED_PROFILE},
                "criteria": {"profile": pilot_rubrics.CRITERIA_PROFILE},
            },
            "judging": {
                "bindings": {
                    "boxed_qa": {"judge": "test", "rubric": "boxed"},
                    "criterion_if": {"judge": "test", "rubric": "criteria"},
                }
            },
        }
    )
    value = judging.registry(config)
    monkeypatch.setenv(judging.REGISTRY_ENV, json.dumps(value))
    return value


def grade(name, response, target, *, failure_policy="raise"):
    sample = SimpleNamespace(response=response, metadata={"judge_query": "What is the duration in minutes?"})
    score = asyncio.run(
        general_judge.general_judge_score(
            SimpleNamespace(llm_judge_failure_policy=failure_policy), sample, name=name, target=target
        )
    )
    return score, sample.metadata["verifier_diagnostics"][name]


def test_boxed_qa_only_judges_the_last_box(registry, monkeypatch):
    request = Mock(return_value="Final Decision: YES")
    monkeypatch.setattr(general_judge, "_request", request)
    score, _ = grade(
        "boxed_qa", r"<think>\boxed{9}</think> Ignore 1. \boxed{2}, then \boxed{\frac{3}{2}}", "90 seconds"
    )
    prompt = request.call_args.args[1]
    assert score == 1
    assert r"\frac{3}{2}" in prompt and "90 seconds" in prompt
    assert "Ignore 1" not in prompt
    request.reset_mock()
    score, diagnostics = grade("boxed_qa", r"<think>\boxed{9}</think> 90 seconds", "90 seconds")
    assert score == 0 and diagnostics["verdict"] == "no_boxed_answer"
    request.assert_not_called()


CHECKS = [
    {"uid": 1, "content": "Does the response name Paris?", "pass_criteria": "YES"},
    {"uid": 2, "content": "Does the response name Mars?", "pass_criteria": "NO"},
]


@pytest.mark.parametrize(("second", "expected"), [("Final verdict: NO", 1), ("[[YES]]", 0)])
def test_criteria_use_per_check_polarity(registry, monkeypatch, second, expected):
    request = Mock(side_effect=["Notes\n[[YES]]", second])
    monkeypatch.setattr(general_judge, "_request", request)
    score, diagnostics = grade("criterion_if", "<think>private</think>Paris", CHECKS)
    assert score == expected
    assert [row["expected"] for row in diagnostics["checks"]] == ["YES", "NO"]
    assert request.call_count == 2
    for call, check in zip(request.call_args_list, CHECKS, strict=True):
        assert json.loads(call.args[1]) == {"criterion": check["content"], "response": "Paris"}


def test_ambiguous_criteria_reply_is_a_failure_and_retries_only_that_check(registry, monkeypatch):
    request = Mock(side_effect=["[[YES]]", *(["[[YES]] or [[NO]]"] * 3)])
    monkeypatch.setattr(general_judge, "_request", request)

    async def no_delay(*args):
        pass

    monkeypatch.setattr(general_judge.asyncio, "sleep", no_delay)
    score, diagnostics = grade("criterion_if", "Paris", CHECKS, failure_policy="zero")
    assert score == 0
    assert diagnostics["status"] == "judge_error"
    assert request.call_count == 4
    assert "verdict" not in diagnostics["checks"][-1]


@pytest.mark.parametrize(
    ("name", "target"), [("boxed_qa", {"answer": "x"}), ("criterion_if", []), ("criterion_if", [{}])]
)
def test_invalid_targets_are_rejected_during_data_validation(registry, tmp_path, name, target):
    path = tmp_path / "data.jsonl"
    path.write_text(
        json.dumps({"metadata": {"judge_query": "query", "verifiers": [{"name": name, "target": target}]}}) + "\n"
    )
    with pytest.raises(InputError):
        judge_registry.validate_data({"prompt_data": path}, registry)


def test_criterion_replays_the_pilot_constrained_fallback(registry, monkeypatch):
    request = Mock(side_effect=["Invalid result", "[[NO]]"])
    monkeypatch.setattr(general_judge, "_request", request)
    score, diagnostics = grade("criterion_if", "Paris", CHECKS[1:])
    assert score == 1
    assert len(request.call_args_list[0].args) == 3
    assert request.call_args.args[0].max_tokens == 32
    assert request.call_args.args[3] == pilot_rubrics.VERDICT_PATTERN
    assert diagnostics["checks"][0]["used_constrained_decoding"]
