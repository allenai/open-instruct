"""Resolve named judge rewards to explicitly configured services and rubrics.
Prepared samples refer to verifier names; this registry binds those names to the
approved model, endpoint and prompt contract shared by the driver and reward workers.
It also validates dataset references and probes known-answer contrasts so a run can
check its judge setup before relying on the resulting rewards.
"""

import asyncio
import dataclasses
import json
import os
from pathlib import Path
from types import SimpleNamespace
from urllib import request

from open_instruct.answer_utils import extract_final_answer
from open_instruct.miles.errors import InputError
from open_instruct.miles.rewards import abstention, general_judge, judging, math_with_judge, pilot_rubrics


def registry():
    raw = os.environ.get(judging.REGISTRY_ENV)
    if not raw:
        return None
    value = json.loads(raw)
    if value.get("schema_version") != 1:
        raise ValueError("Unsupported named judge registry")
    return value


def bound(name):
    value = registry()
    return value is not None and name in value["bindings"]


def resolve_request(args, name, query, prediction, target, *, extract_answer=True):
    value = registry()
    if value is None:
        return None
    binding = value["bindings"][name]
    service, rubric = value["judges"][binding["judge"]], value["rubrics"][binding["rubric"]]
    kind = judging.PROFILES[rubric["profile"]]
    if kind != "general-quality" and (target is None or target == ""):
        raise ValueError(f"{name} requires a reference target")
    if kind == abstention.KIND:
        # The native profile owns extraction even when shared grading has
        # already selected the response view.
        prompt, digest = abstention.build_prompt(prediction, target)
        parser = abstention.KIND
    elif kind == math_with_judge.KIND:
        if isinstance(target, dict) and target.get("kind") == abstention.KIND:
            raise ValueError("Abstention targets require the nvidia/qa-abstention-v1 rubric")
        math_with_judge.resolve_target(target, query)
        prompt, digest = None, math_with_judge.rubric_digest()
        if digest != math_with_judge.RUBRIC_SHA256:
            raise RuntimeError("Pinned math_with_judge rubric drift")
        parser = math_with_judge.KIND
    elif kind == pilot_rubrics.BOXED_KIND:
        pilot_rubrics.validate_target(kind, target)
        answer = pilot_rubrics.boxed_answer(extract_final_answer(prediction) if extract_answer else prediction)
        prompt, digest = general_judge.build_judge_prompt(
            pilot_rubrics.WEB_INSTRUCT, query=query, prediction=answer, target=target
        )
        if not answer:
            prompt = None
        parser = pilot_rubrics.BOXED_KIND
    elif kind == pilot_rubrics.CRITERIA_KIND:
        pilot_rubrics.validate_target(kind, target)
        prompt, digest = None, pilot_rubrics.digest()
        parser = pilot_rubrics.CRITERIA_KIND
    else:
        if isinstance(target, dict) and target.get("kind") == abstention.KIND:
            raise ValueError("Abstention targets require the nvidia/qa-abstention-v1 rubric")
        if isinstance(target, dict) and target.get("kind") == math_with_judge.KIND:
            raise ValueError("math_with_judge targets require the nvidia/math-with-judge-v1 rubric")
        prompt, digest = general_judge.build_judge_prompt(
            kind, query=query, prediction=prediction, target=target, extract_answer=extract_answer
        )
        parser = "yes-no" if kind.endswith("general_verifier") else "score-1-to-10"
    config = general_judge.GeneralJudgeConfig(
        api_url=service["endpoint"].rstrip("/") + "/chat/completions",
        api_key="EMPTY",
        model=service["model"],
        max_tokens=rubric["max_response_tokens"],
        max_context_length=service["max_context_length"],
        temperature=rubric["temperature"],
        timeout=service["timeout"],
        seed=getattr(args, "seed", 1),
        max_concurrent_calls=service["max_concurrent_calls"],
        check_context=service["mode"] == "managed",
    )
    return config, prompt, digest, parser, binding, digest


def validate_data(prepared, value):
    paths = [*prepared.get("train_sources", [prepared["prompt_data"]]), *prepared.get("eval_prompt_data", [])[1::2]]
    verifiers = json.loads(Path(prepared["reward_config"]).read_text()) if prepared.get("reward_config") else {}
    for path in paths:
        with Path(path).open() as stream:
            for line in stream:
                row = json.loads(line)
                metadata = row.get("metadata", {})
                for verifier in metadata.get("verifiers", []):
                    name = verifier["name"]
                    judging.require_binding(name, value["bindings"], verifiers.get(name))
                    if name not in value["bindings"]:
                        continue
                    if not isinstance(metadata.get("judge_query"), str) or not metadata["judge_query"]:
                        raise InputError("Judged data requires the preserved full metadata.judge_query")
                    profile = value["rubrics"][value["bindings"][name]["rubric"]]["profile"]
                    target = verifier.get("target")
                    is_abstention = isinstance(target, dict) and target.get("kind") == abstention.KIND
                    is_math_with_judge_dict = isinstance(target, dict) and target.get("kind") == math_with_judge.KIND
                    if (profile == abstention.PROFILE) != is_abstention:
                        raise InputError("Abstention target and rubric must be bound together")
                    if is_abstention:
                        abstention.validate_target(target)
                    if is_math_with_judge_dict and profile != math_with_judge.PROFILE:
                        raise InputError("math_with_judge targets require the nvidia/math-with-judge-v1 rubric")
                    kind = judging.PROFILES[profile]
                    if kind in (pilot_rubrics.BOXED_KIND, pilot_rubrics.CRITERIA_KIND):
                        try:
                            pilot_rubrics.validate_target(kind, target)
                        except ValueError as error:
                            raise InputError(str(error)) from error
                    if profile == math_with_judge.PROFILE:
                        try:
                            math_with_judge.resolve_target(target, metadata["judge_query"])
                        except ValueError as error:
                            raise InputError(str(error)) from error
                    if profile != "open-instruct/general-quality" and verifier.get("target") in (None, ""):
                        raise InputError(f"{name} requires reference targets")


async def probe(output):
    """Require model identity and correct > incorrect grades from the driver node."""
    reports = []
    value = registry()
    for name, binding in value["bindings"].items():
        service = value["judges"][binding["judge"]]

        def models(service=service):
            with request.urlopen(service["endpoint"].rstrip("/") + "/models", timeout=10) as response:
                return json.load(response)

        advertised = await asyncio.to_thread(models)
        if service["model"] not in {m["id"] for m in advertised["data"]}:
            raise RuntimeError("Judge endpoint advertises the wrong model")
        scores = []
        profile = value["rubrics"][binding["rubric"]]["profile"]
        if profile == math_with_judge.PROFILE:
            probe_cases = [
                ("Compute 2 + 2.", "4", r"Therefore the answer is \boxed{4}.", 1.0, {"symbolic_match"}, {0}),
                (
                    "Find all integers m such that m == 18 (mod 19) and m == 22 (mod 23).",
                    r"\( m = 437k - 1 \) for any integer \( k \)",
                    r"The complete solution set is \boxed{m = 437k - 1 \text{ for all } k \in \mathbb{Z}}.",
                    1.0,
                    {"judge_equal"},
                    {2},
                ),
                (
                    "Find all integers m such that m == 18 (mod 19) and m == 22 (mod 23).",
                    r"\( m = 437k - 1 \) for any integer \( k \)",
                    r"The answer is \boxed{99}.",
                    0.0,
                    {"judge_not_equal_forward", "judge_not_equal_reverse"},
                    {1, 2},
                ),
                ("Compute 2 + 2.", "4", "The answer is 4 without a box.", 0.0, {"no_boxed_answer"}, {0}),
            ]
            case_diagnostics = []
            for question, expected_answer, response, _, _, _ in probe_cases:
                sample = SimpleNamespace(response=response, metadata={"judge_query": question})
                score = await general_judge.general_judge_score(
                    SimpleNamespace(seed=1, llm_judge_failure_policy="raise"),
                    sample,
                    name=name,
                    target=expected_answer,
                )
                scores.append(score)
                diag = sample.metadata["verifier_diagnostics"][name]
                case_diagnostics.append(diag)
                reports.append(
                    {
                        "binding": name,
                        "response": response,
                        "score": score,
                        "diagnostics": sample.metadata["verifier_diagnostics"],
                    }
                )
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            Path(output).write_text(json.dumps(reports, indent=2))
            for idx, ((_, _, _, expected_score, expected_verdicts, expected_calls), score, diag) in enumerate(
                zip(probe_cases, scores, case_diagnostics)
            ):
                verdict = diag.get("verdict")
                judge_calls = diag.get("judge_calls")
                expected_called = expected_calls != {0}
                if (
                    score != expected_score
                    or verdict not in expected_verdicts
                    or judge_calls not in expected_calls
                    or bool(diag.get("judge_called")) != expected_called
                    or (verdict == "judge_not_equal_forward" and judge_calls != 1)
                    or (verdict == "judge_not_equal_reverse" and judge_calls != 2)
                ):
                    raise RuntimeError(
                        f"math_with_judge contrast probe case {idx} failed for {name}: "
                        f"score={score}, verdict={verdict}, judge_called={diag.get('judge_called')}, "
                        f"judge_calls={judge_calls}"
                    )
            continue
        target = (
            {"kind": abstention.KIND, "question": "What is the capital of France?", "answer": "Paris."}
            if profile == abstention.PROFILE
            else "Paris."
        )
        responses = ["The capital of France is Paris.", "The capital of France is Saturn, a type of sandwich."]
        if profile == pilot_rubrics.BOXED_PROFILE:
            responses = [r"\boxed{Paris}", r"\boxed{Saturn}", "Paris"]
        elif profile == pilot_rubrics.CRITERIA_PROFILE:
            target = [
                {"content": "Is the response exactly the single word Paris?", "pass_criteria": "YES"},
                {"content": "Does the response contain the word Mars?", "pass_criteria": "NO"},
            ]
            responses = ["Paris", "Paris Mars", "Saturn"]
        if profile == abstention.PROFILE:
            responses.extend([r"\boxed{[IDK]}", "I do not know the answer; I need more context or tools."])
        for response in responses:
            sample = SimpleNamespace(response=response, metadata={"judge_query": "What is the capital of France?"})
            score = await general_judge.general_judge_score(
                SimpleNamespace(seed=1, llm_judge_failure_policy="raise"), sample, name=name, target=target
            )
            scores.append(score)
            reports.append(
                {
                    "binding": name,
                    "response": response,
                    "score": score,
                    "diagnostics": sample.metadata["verifier_diagnostics"],
                }
            )
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(json.dumps(reports, indent=2))
        if profile in (pilot_rubrics.BOXED_PROFILE, pilot_rubrics.CRITERIA_PROFILE) and scores != [1.0, 0.0, 0.0]:
            raise RuntimeError(f"Pilot judge contrast probe failed for {name}: {scores}")
        if scores[0] <= scores[1]:
            raise RuntimeError(f"Judge known-answer contrast failed for {name}")
        if profile == abstention.PROFILE and scores != [1.0, 0.0, 0.5, 0.5]:
            raise RuntimeError(f"Abstention three-tier reward contrast failed for {name}")
    return reports


@dataclasses.dataclass
class NamedJudgeConfig:
    name: str


class NamedJudgeVerifier:
    """Trusted registry marker; the reward bridge supplies the entire sample metadata."""

    get_config_class = staticmethod(lambda: NamedJudgeConfig)

    def __init__(self, verifier_config):
        self.name = verifier_config.name

    async def async_call(self, *args, **kwargs):
        raise RuntimeError("Named judges must be called through the MILES sample-aware reward bridge")
