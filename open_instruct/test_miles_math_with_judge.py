"""Native extraction, symbolic fast-path, symmetric judge fallback, and bridge tests for math_with_judge."""

import asyncio
import hashlib
import io
import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from open_instruct.miles.configuration.config import CoreConfig
from open_instruct.miles.datasets import source_preparation
from open_instruct.miles.errors import InputError
from open_instruct.miles.rewards import abstention, general_judge, judge_registry, judging, math_with_judge, rewards

QUESTION = "Find all integers m such that m == 18 (mod 19) and m == 22 (mod 23)."
EXPECTED = r"\( m = 437k - 1 \) for any integer \( k \)"
STRUCTURED_TARGET = {"kind": math_with_judge.KIND, "question": QUESTION, "answer": EXPECTED}


@pytest.fixture
def binding(monkeypatch):
    document = {
        "judges": {"general": {"mode": "external", "model": "judge", "endpoint": "http://judge.invalid/v1"}},
        "rubrics": {
            "math_with_judge": {"profile": math_with_judge.PROFILE, "temperature": 0.0, "max_response_tokens": 256}
        },
        "judging": {"bindings": {"math_with_judge": {"judge": "general", "rubric": "math_with_judge"}}},
    }
    value = judging.registry(judging.parse(document))
    monkeypatch.setenv(judging.REGISTRY_ENV, json.dumps(value))

    async def no_delay(*args):
        pass

    monkeypatch.setattr(general_judge.asyncio, "sleep", no_delay)
    return value


def _score(response, *, target=EXPECTED, query=QUESTION, failure_policy=None):
    sample = SimpleNamespace(response=response, metadata={"judge_query": query})
    reward = asyncio.run(
        general_judge.general_judge_score(
            SimpleNamespace(llm_judge_failure_policy=failure_policy), sample, name="math_with_judge", target=target
        )
    )
    return reward, sample.metadata["verifier_diagnostics"]["math_with_judge"]


@pytest.mark.parametrize(
    "response",
    [
        "The answer is 42 without a box.",
        r"<think>\boxed{42}</think>The final answer is 42.",
        r"\boxed{   }",
        r"\boxed{unclosed",
    ],
)
def test_no_boxed_answer_short_circuits_without_symbolic_or_judge(monkeypatch, binding, response):
    symbolic = AsyncMock(side_effect=AssertionError("No boxed answer should skip symbolic verifier"))
    request = Mock(side_effect=AssertionError("No boxed answer should skip judge"))
    monkeypatch.setattr(math_with_judge, "symbolic_score", symbolic)
    monkeypatch.setattr(general_judge, "_request", request)
    reward, diag = _score(response)
    assert reward == 0.0
    assert diag["verdict"] == "no_boxed_answer"
    assert diag["judge_called"] is False and diag["judge_calls"] == 0
    symbolic.assert_not_called()
    request.assert_not_called()


def test_symbolic_match_short_circuits_without_calling_judge(monkeypatch, binding):
    symbolic = AsyncMock(return_value=(1.0, {"symbolic_timeouts": 0}))
    request = Mock(side_effect=AssertionError("Symbolic match should never call judge"))
    monkeypatch.setattr(math_with_judge, "symbolic_score", symbolic)
    monkeypatch.setattr(general_judge, "_request", request)
    reward, diag = _score(r"<think>2+2=4</think>Therefore \boxed{4}.", target="4", query="Compute 2+2.")
    assert reward == 1.0
    assert diag["verdict"] == "symbolic_match"
    assert diag["library_reward"] == 1.0
    assert diag["judge_called"] is False and diag["judge_calls"] == 0
    assert diag["extracted_answer"] == "4"
    request.assert_not_called()


def test_symmetric_judge_rescues_equivalent_answer_in_both_orders(monkeypatch, binding):
    symbolic = AsyncMock(return_value=(0.0, {"symbolic_timeouts": 0}))
    request = Mock(side_effect=["Both describe the same congruence class. [[A=B]]", "Equivalent. [[ A = B ]]"])
    monkeypatch.setattr(math_with_judge, "symbolic_score", symbolic)
    monkeypatch.setattr(general_judge, "_request", request)

    pred = r"Solving the CRT system gives \boxed{m = 437k - 1 \text{ for all } k \in \mathbb{Z}}."
    reward, diag = _score(pred)
    assert reward == 1.0
    assert diag["verdict"] == "judge_equal"
    assert diag["judge_called"] is True and diag["judge_calls"] == 2
    assert diag["forward_verdict"] == "[[A=B]]" and diag["reverse_verdict"] == "[[A=B]]"
    assert request.call_count == 2
    # Verify system prompt and swapped A/B positions across forward and reverse calls.
    fwd_prompt, fwd_sys = request.call_args_list[0].args[1], request.call_args_list[0].args[2]
    rev_prompt, rev_sys = request.call_args_list[1].args[1], request.call_args_list[1].args[2]
    assert fwd_sys == math_with_judge.JUDGE_SYSTEM_MESSAGE and rev_sys == math_with_judge.JUDGE_SYSTEM_MESSAGE
    assert f"<|Start of Assistant A's Answer|>\n{EXPECTED}" in fwd_prompt
    assert (
        r"<|Start of Assistant B's Answer|>" + "\n" + r"m = 437k - 1 \text{ for all } k \in \mathbb{Z}" in fwd_prompt
    )
    assert (
        r"<|Start of Assistant A's Answer|>" + "\n" + r"m = 437k - 1 \text{ for all } k \in \mathbb{Z}" in rev_prompt
    )
    assert f"<|Start of Assistant B's Answer|>\n{EXPECTED}" in rev_prompt


def test_forward_not_equal_short_circuits_at_one_call(monkeypatch, binding):
    symbolic = AsyncMock(return_value=(0.0, {"symbolic_timeouts": 0}))
    request = Mock(side_effect=["My final verdict is different [[A!=B]]"])
    monkeypatch.setattr(math_with_judge, "symbolic_score", symbolic)
    monkeypatch.setattr(general_judge, "_request", request)

    reward, diag = _score(r"\boxed{99}")
    assert reward == 0.0
    assert diag["verdict"] == "judge_not_equal_forward"
    assert diag["judge_called"] is True and diag["judge_calls"] == 1
    assert diag["forward_verdict"] == "[[A!=B]]" and diag["reverse_verdict"] is None
    assert request.call_count == 1


def test_reverse_disagreement_rejects_asymmetric_match(monkeypatch, binding):
    symbolic = AsyncMock(return_value=(0.0, {"symbolic_timeouts": 0}))
    request = Mock(side_effect=["Looks equal [[A=B]]", "Actually different [[ A != B ]]"])
    monkeypatch.setattr(math_with_judge, "symbolic_score", symbolic)
    monkeypatch.setattr(general_judge, "_request", request)

    reward, diag = _score(r"\boxed{437k + 1}")
    assert reward == 0.0
    assert diag["verdict"] == "judge_not_equal_reverse"
    assert diag["judge_called"] is True and diag["judge_calls"] == 2
    assert diag["forward_verdict"] == "[[A=B]]" and diag["reverse_verdict"] == "[[A!=B]]"


@pytest.mark.parametrize("bad_reply", ["", "<think>hmm</think>", "They might be equivalent."])
def test_unparseable_or_empty_judge_reply_surfaces_as_judge_error(monkeypatch, binding, bad_reply):
    symbolic = AsyncMock(return_value=(0.0, {"symbolic_timeouts": 0}))
    monkeypatch.setattr(math_with_judge, "symbolic_score", symbolic)
    monkeypatch.setattr(general_judge, "_request", lambda *args: bad_reply)

    reward, diag = _score(r"\boxed{99}")
    assert reward == 0.0
    assert diag["status"] == "judge_error"
    assert diag["kind"] == "general_judge"
    assert diag["rubric_profile"] == math_with_judge.PROFILE
    with pytest.raises(general_judge.JudgeResponseError):
        _score(r"\boxed{99}", failure_policy="raise")


def test_structured_target_and_json_chat_judge_query(monkeypatch, binding):
    symbolic = AsyncMock(return_value=(0.0, {"symbolic_timeouts": 0}))
    request = Mock(side_effect=["[[A=B]]", "[[A=B]]"])
    monkeypatch.setattr(math_with_judge, "symbolic_score", symbolic)
    monkeypatch.setattr(general_judge, "_request", request)

    chat_query = json.dumps([{"role": "system", "content": "You are Olmo."}, {"role": "user", "content": QUESTION}])
    reward, _ = _score(r"\boxed{437k-1}", target=EXPECTED, query=chat_query)
    assert reward == 1.0
    assert f"<|Problem|>\n{QUESTION}\n" in request.call_args_list[0].args[1]

    request2 = Mock(side_effect=["[[A=B]]", "[[A=B]]"])
    monkeypatch.setattr(general_judge, "_request", request2)
    reward2, _ = _score(r"\boxed{437k-1}", target=STRUCTURED_TARGET, query="ignored")
    assert reward2 == 1.0


def test_cross_rubric_mismatch_and_drift_rejected(monkeypatch, binding, tmp_path):
    # Structured math_with_judge target cannot use a generic rubric
    binding["rubrics"]["math_with_judge"]["profile"] = "open-instruct/general-quality_ref"
    monkeypatch.setenv(judging.REGISTRY_ENV, json.dumps(binding))
    with pytest.raises(ValueError, match="require.*nvidia/math-with-judge-v1"):
        judge_registry.resolve_request(SimpleNamespace(), "math_with_judge", QUESTION, r"\boxed{1}", STRUCTURED_TARGET)

    # Abstention target cannot use math_with_judge rubric
    binding["rubrics"]["math_with_judge"]["profile"] = math_with_judge.PROFILE
    monkeypatch.setenv(judging.REGISTRY_ENV, json.dumps(binding))
    abs_target = {"kind": abstention.KIND, "question": QUESTION, "answer": "4"}
    with pytest.raises(ValueError, match="nvidia/qa-abstention-v1"):
        judge_registry.resolve_request(SimpleNamespace(), "math_with_judge", QUESTION, r"\boxed{4}", abs_target)

    # Validate data rejects empty target on math_with_judge binding
    data_path = tmp_path / "train.jsonl"
    data_path.write_text(
        json.dumps(
            {
                "input": "x",
                "label": "",
                "metadata": {"judge_query": QUESTION, "verifiers": [{"name": "math_with_judge", "target": ""}]},
            }
        )
        + "\n"
    )
    with pytest.raises(InputError):
        judge_registry.validate_data({"prompt_data": str(data_path)}, binding)

    # Pinned rubric drift check
    assert (
        math_with_judge.rubric_digest()
        == hashlib.sha256(
            (math_with_judge.JUDGE_SYSTEM_MESSAGE + "\n" + math_with_judge.JUDGE_PROMPT_TEMPLATE).encode()
        ).hexdigest()
    )
    monkeypatch.setattr(math_with_judge, "JUDGE_SYSTEM_MESSAGE", "drifted")
    with pytest.raises(RuntimeError, match="rubric drift"):
        math_with_judge.build_prompt(QUESTION, "1", "1")


def test_probe_exercises_all_four_math_with_judge_controls(monkeypatch, binding, tmp_path):
    monkeypatch.setattr(
        judge_registry.request, "urlopen", lambda *a, **kw: nullcontext(io.BytesIO(b'{"data":[{"id":"judge"}]}'))
    )

    async def fake_symbolic(pred, expected):
        return (
            (1.0, {"symbolic_timeouts": 0})
            if expected == "4" and r"\boxed{4}" in pred
            else (0.0, {"symbolic_timeouts": 0})
        )

    monkeypatch.setattr(math_with_judge, "symbolic_score", fake_symbolic)
    request = Mock(side_effect=["[[A=B]]", "[[A=B]]", "[[A!=B]]"])
    monkeypatch.setattr(general_judge, "_request", request)

    result = asyncio.run(judge_registry.probe(tmp_path / "probe.json"))
    assert [r["score"] for r in result] == [1.0, 1.0, 0.0, 0.0]
    assert [r["diagnostics"]["math_with_judge"]["verdict"] for r in result] == [
        "symbolic_match",
        "judge_equal",
        "judge_not_equal_forward",
        "no_boxed_answer",
    ]
    assert request.call_count == 3


@pytest.mark.parametrize("training", [False, True])
def test_bridge_excludes_failed_math_judge_grades_in_training(monkeypatch, binding, tmp_path, training):
    config = tmp_path / "verifiers.json"
    config.write_text(
        json.dumps(
            {
                "math_with_judge": {
                    "factory": "open_instruct.miles.rewards.judge_registry.NamedJudgeVerifier",
                    "config": {"name": "math_with_judge"},
                }
            }
        )
    )
    monkeypatch.setattr(math_with_judge, "symbolic_score", AsyncMock(return_value=(0.0, {"symbolic_timeouts": 0})))
    monkeypatch.setattr(general_judge, "_request", lambda *args: "")
    sample = SimpleNamespace(
        response=r"\boxed{42}",
        prompt="Question",
        tokens=[1],
        response_length=1,
        status="completed",
        metadata={"judge_query": QUESTION, "verifiers": [{"name": "math_with_judge", "target": EXPECTED}]},
    )
    if training:
        sample.group_index = 0
    result = asyncio.run(
        rewards.rollout_reward(SimpleNamespace(olmo_core=CoreConfig(reward_config=str(config))), sample)
    )
    assert result is None if training else result == 0.0
    assert ("reward_omission" in sample.metadata) == training
    assert sample.metadata["verifier_diagnostics"]["math_with_judge"]["status"] == "judge_error"


def test_rollout_metrics_aggregates_math_with_judge_diagnostics():
    samples = [
        SimpleNamespace(
            metadata={
                "verifier_diagnostics": {
                    "mwj": {
                        "rubric_profile": math_with_judge.PROFILE,
                        "verdict": "symbolic_match",
                        "judge_called": False,
                        "judge_calls": 0,
                        "status": "ok",
                    }
                }
            }
        ),
        SimpleNamespace(
            metadata={
                "verifier_diagnostics": {
                    "mwj": {
                        "rubric_profile": math_with_judge.PROFILE,
                        "verdict": "judge_equal",
                        "judge_called": True,
                        "judge_calls": 2,
                        "status": "ok",
                    }
                }
            }
        ),
        SimpleNamespace(
            metadata={
                "verifier_diagnostics": {
                    "mwj": {
                        "rubric_profile": math_with_judge.PROFILE,
                        "verdict": "judge_not_equal_reverse",
                        "judge_called": True,
                        "judge_calls": 2,
                        "status": "ok",
                    }
                }
            }
        ),
        SimpleNamespace(
            metadata={
                "verifier_diagnostics": {
                    "mwj": {
                        "rubric_profile": math_with_judge.PROFILE,
                        "verdict": "no_boxed_answer",
                        "judge_called": False,
                        "judge_calls": 0,
                        "status": "ok",
                    }
                }
            }
        ),
    ]
    m = math_with_judge.summarize_metrics(samples)
    assert m["rollout/math_with_judge/samples"] == 4
    assert m["rollout/math_with_judge/symbolic_match_fraction"] == 0.25
    assert m["rollout/math_with_judge/no_boxed_fraction"] == 0.25
    assert m["rollout/math_with_judge/judge_called_fraction"] == 0.5
    assert m["rollout/math_with_judge/judge_rescued_fraction"] == 0.25
    assert m["rollout/math_with_judge/asymmetric_disagreement_fraction"] == 0.25
    assert m["rollout/math_with_judge/judge_calls_mean"] == 1.0
    assert m["rollout/math_with_judge/judge_error_fraction"] == 0.0


def test_source_preparation_nemo_math_with_judge_adapter():
    raw = {"responses_create_params": {"input": [{"role": "user", "content": QUESTION}]}, "expected_answer": EXPECTED}
    ms, target, name, stratum = source_preparation.adapt(raw, "nemo_math_with_judge_v1")
    assert ms == [{"role": "user", "content": QUESTION}]
    assert target == STRUCTURED_TARGET
    assert name == "math_with_judge"
    assert stratum == "nemo_math_with_judge_v1"
