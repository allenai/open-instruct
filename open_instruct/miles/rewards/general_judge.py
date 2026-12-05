#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# ruff: noqa: E501

"""Obtain rubric-based rewards from an OpenAI-compatible language-model judge.
This module builds the shared judge prompts, checks the request's context budget,
submits bounded requests and parses the returned verdict or numeric score. It
records response and failure evidence on each sample so training can distinguish
a low grade from an unavailable service or an unreadable judge reply.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any

import requests

from open_instruct import judge_utils, logger_utils
from open_instruct.answer_utils import extract_final_answer
from open_instruct.miles.infrastructure import infra_timeouts
from open_instruct.miles.rewards import abstention, judge_registry, judging, math_with_judge, pilot_rubrics, service

logger = logger_utils.setup_logger(__name__)

_PROMPTS = {
    "general-quality": (
        judge_utils.general_quality_template,
        "dc5690758431cfeb5d5eb308540eddb728a581ef2c341a73ca12fb4beaa6e6b1",
    ),
    "general-quality_ref": (
        judge_utils.general_quality_ref_template,
        "33907cb811254249db7fd78683ebb7c2cc194c9e04dc78472dde0663b0762d4e",
    ),
    "general-web_instruct_general_verifier": (
        judge_utils.web_instruct_general_verifier_template,
        "6d14cbfb0909d57f3f607d3dc92f9f35ee98219434f62b3ab7346c95dc29b098",
    ),
}
_EXECUTORS: dict[int, ThreadPoolExecutor] = {}


@dataclass(frozen=True, kw_only=True)
class GeneralJudgeConfig:
    """Validated settings for one OpenAI-compatible judge request."""

    api_url: str
    api_key: str
    model: str
    max_tokens: int
    max_context_length: int
    temperature: float
    timeout: float
    seed: int
    max_concurrent_calls: int
    check_context: bool = False


def general_judge_config(args: Any) -> GeneralJudgeConfig:
    """Resolve general-judge settings without requiring Open-Instruct or LiteLLM."""
    api_base = (
        getattr(args, "llm_judge_api_base", None)
        or os.environ.get("OI_MILES_JUDGE_API_BASE")
        or os.environ.get("HOSTED_VLLM_API_BASE")
    )
    if not api_base:
        raise RuntimeError("general-quality requires OI_MILES_JUDGE_API_BASE or HOSTED_VLLM_API_BASE")
    api_url = str(api_base).rstrip("/")
    if not api_url.endswith("/chat/completions"):
        api_url += "/chat/completions"
    model = getattr(args, "llm_judge_model", None) or os.environ.get("OI_MILES_JUDGE_MODEL", "Qwen/Qwen3-32B")
    model = str(model)
    if model.startswith("hosted_vllm/"):
        model = model.removeprefix("hosted_vllm/")
    max_tokens = int(service.number_setting(args, "llm_judge_max_tokens", "OI_MILES_JUDGE_MAX_TOKENS", 2048))
    max_context_length = int(
        service.number_setting(args, "llm_judge_max_context_length", "OI_MILES_JUDGE_MAX_CONTEXT_LENGTH", 32768)
    )
    temperature = float(service.number_setting(args, "llm_judge_temperature", "OI_MILES_JUDGE_TEMPERATURE", 1.0))
    timeout = float(
        service.number_setting(
            args, "llm_judge_timeout", "OI_MILES_JUDGE_TIMEOUT", float(judging.DEFAULT_REQUEST_TIMEOUT)
        )
    )
    seed = int(service.number_setting(args, "seed", "OI_MILES_JUDGE_SEED", 1))
    max_concurrent_calls = int(
        service.number_setting(args, "llm_judge_max_concurrent_calls", "OI_MILES_JUDGE_MAX_CONCURRENT_CALLS", 256)
    )
    if max_tokens < 1 or max_context_length < 1 or timeout <= 0 or max_concurrent_calls < 1:
        raise ValueError("general-judge token limits, timeout, and concurrency must be positive")
    return GeneralJudgeConfig(
        api_url=api_url,
        api_key=os.environ.get("OI_MILES_JUDGE_API_KEY", os.environ.get("HOSTED_VLLM_API_KEY", "EMPTY")),
        model=model,
        max_tokens=max_tokens,
        max_context_length=max_context_length,
        temperature=temperature,
        timeout=timeout,
        seed=seed,
        max_concurrent_calls=max_concurrent_calls,
        check_context=os.environ.get("OI_MILES_JUDGE_CHECK_CONTEXT", "false").lower() == "true",
    )


def parse_judge_response(content: str) -> tuple[str, float]:
    """Parse and normalize Open-Instruct's JSON-or-SCORE judge response."""
    content = re.sub(r"<think>\s*.*?\s*</think>\s*", "", content, flags=re.DOTALL)
    content = content.replace("<answer>", "").replace("</answer>", "")
    cleaned = content.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.replace("\r\n", "\n").replace("\n", "\\n")
    cleaned = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", cleaned).strip()
    try:
        data = json.loads(cleaned)
        reasoning = str(data.get("REASONING", ""))
        score_value = data["SCORE"]
        if isinstance(score_value, bool):
            raise JudgeResponseError("general judge returned a boolean score")
        score = float(score_value)
    except (json.JSONDecodeError, TypeError, ValueError, KeyError, AttributeError):
        match = re.search(r'"SCORE"\s*:\s*"?([0-9]+(?:\.[0-9]+)?)"?', cleaned)
        if match is None:
            # Accept a single explicit Markdown score line, not numbers in prose.
            scores = re.findall(
                r"^\s*\*{0,2}SCORE\*{0,2}\s*:\*{0,2}\s*([0-9]+(?:\.[0-9]+)?)\s*$", content, flags=re.MULTILINE
            )
            if len(scores) != 1:
                raise JudgeResponseError("general judge response has no unambiguous parseable SCORE") from None
            score = float(scores[0])
        else:
            score = float(match.group(1))
        reasoning = cleaned
    if not math.isfinite(score) or not 0 <= score <= 10:
        raise JudgeResponseError(f"general judge returned out-of-range SCORE {score!r}")
    return reasoning, score / 10.0


def parse_web_instruct_judge_response(content: str) -> tuple[str, float]:
    """Parse Open-Instruct's binary WebInstruct judge response."""
    cleaned = re.sub(r"<think>\s*.*?\s*</think>\s*", "", content, flags=re.DOTALL)
    cleaned = cleaned.replace("<answer>", "").replace("</answer>", "")
    normalized = cleaned.lower()
    decisions = set(re.findall(r"final decision:\s*(yes|no)\b", normalized))
    if len(decisions) != 1:
        raise JudgeResponseError("binary judge response must contain one unambiguous Final Decision")
    return cleaned, float(decisions == {"yes"})


def build_judge_prompt(
    name: str, *, query: str, prediction: str, target: Any, extract_answer: bool = True
) -> tuple[str, str]:
    """Build an oracle-validated general-quality judge prompt.

    ``extract_answer`` preserves the historical direct-call/flag-off contract.
    Shared grading views must pass False: a quality judge should see the chosen
    text intact, rather than implicitly accepting an answer-wrapper convention.
    """
    try:
        template, expected_sha256 = _PROMPTS[name]
    except KeyError as error:
        raise ValueError(f"unknown general judge verifier {name!r}") from error
    actual_sha256 = hashlib.sha256(template.encode()).hexdigest()
    if actual_sha256 != expected_sha256:
        raise RuntimeError(f"general judge prompt drift for {name}: {actual_sha256} != {expected_sha256}")
    output = extract_final_answer(prediction) if extract_answer else prediction
    return template.format(input=query, output=output, label=target), actual_sha256


def _get_session() -> Any:
    return service.http_session(pool_size=256)


def _get_executor(max_workers: int) -> ThreadPoolExecutor:
    executor = _EXECUTORS.get(max_workers)
    if executor is None:
        executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="miles-general-judge")
        _EXECUTORS[max_workers] = executor
    return executor


def _chat_messages(prompt: str, system_prompt: str | None = None) -> list[dict[str, str]]:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    return messages


def count_prompt_tokens(config: GeneralJudgeConfig, prompt: str, system_prompt: str | None = None) -> int:
    """Count the complete chat request with the serving tokenizer/template."""
    response = infra_timeouts.request(
        _get_session(),
        "post",
        config.api_url.removesuffix("/v1/chat/completions") + "/tokenize",
        json={
            "model": config.model,
            "messages": _chat_messages(prompt, system_prompt=system_prompt),
            "add_generation_prompt": True,
        },
        headers={"Authorization": f"Bearer {config.api_key}"},
        timeout=config.timeout,
    )
    response.raise_for_status()
    count = response.json()["count"]
    if type(count) is not int or count < 1:
        raise RuntimeError("judge tokenizer returned an invalid count")
    return count


class JudgeContextOverflow(RuntimeError):
    """The unchanged request cannot fit; retrying cannot recover."""


class JudgeResponseError(RuntimeError):
    """Keep bounded response evidence without accepting an invalid grade."""

    def __init__(self, message: str, diagnostics: dict | None = None):
        super().__init__(message)
        self.diagnostics = diagnostics or {}


def _request(
    config: GeneralJudgeConfig, prompt: str, system_prompt: str | None = None, regex: str | None = None
) -> str:
    try:
        if config.check_context:
            count = count_prompt_tokens(config, prompt, system_prompt=system_prompt)
            if count + config.max_tokens > config.max_context_length:
                raise JudgeContextOverflow(
                    f"judge context overflow: {count} prompt + {config.max_tokens} output > "
                    f"{config.max_context_length}; request was not truncated"
                )
        response = infra_timeouts.request(
            _get_session(),
            "post",
            config.api_url,
            json={
                "model": config.model,
                "messages": _chat_messages(prompt, system_prompt=system_prompt),
                "temperature": config.temperature,
                "max_tokens": config.max_tokens,
                "seed": config.seed,
                **({"regex": regex} if regex is not None else {}),
            },
            headers={"Authorization": f"Bearer {config.api_key}", "Content-Type": "application/json"},
            timeout=config.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        choice = payload["choices"][0]
        if choice.get("finish_reason") != "stop":
            raw = choice.get("message", {}).get("content")
            raise JudgeResponseError(
                "judge response did not complete normally",
                {
                    "finish_reason": choice.get("finish_reason"),
                    "max_tokens": config.max_tokens,
                    "raw_reply": raw[:65536] if isinstance(raw, str) else None,
                    "raw_reply_clipped": isinstance(raw, str) and len(raw) > 65536,
                    "usage": {
                        k: v
                        for k, v in (payload.get("usage") or {}).items()
                        if k in {"prompt_tokens", "completion_tokens", "total_tokens"}
                    },
                },
            )
        content = choice["message"]["content"]
        if not isinstance(content, str):
            raise TypeError("response content is not a string")
        return content
    except (JudgeResponseError, JudgeContextOverflow):
        raise
    except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as error:
        raise JudgeResponseError(
            f"general judge request failed (transport or response): {type(error).__name__}: {error}"
        ) from error
    except Exception as error:
        raise RuntimeError(f"general judge request failed for {config.api_url}: {error}") from error


async def _score_math_with_judge(
    *,
    config: GeneralJudgeConfig,
    metadata: dict[str, Any],
    name: str,
    query: str,
    prediction: str,
    target: Any,
    binding: Any,
    rubric_sha256: str | None,
    policy: str,
    prompt_opens_reasoning: bool = False,
) -> float:
    """Symbolic Math-Verify first; symmetric (expected, pred) and (pred, expected) judge fallback."""
    question, expected_answer = math_with_judge.resolve_target(target, query)
    answer_candidate = math_with_judge.extract_last_boxed_answer(
        prediction, prompt_opens_reasoning=prompt_opens_reasoning
    )
    if answer_candidate is None or not answer_candidate.strip():
        metadata.setdefault("verifier_diagnostics", {})[name] = {
            "kind": math_with_judge.KIND,
            "status": "ok",
            "verdict": "no_boxed_answer",
            "library_reward": 0.0,
            "score": 0.0,
            "judge_called": False,
            "judge_calls": 0,
            "judge_attempts": 0,
            "extracted_answer": None,
            "symbolic_timeouts": 0,
            "symbolic_status": None,
            "binding": binding,
            "rubric_sha256": rubric_sha256,
            "rubric_profile": math_with_judge.PROFILE,
        }
        return 0.0

    # Grade the same extracted boxed answer in both symbolic and judge stages so
    # unboxed prose elsewhere in the response cannot override the boxed answer.
    boxed_candidate = f"\\boxed{{{answer_candidate}}}"
    library_reward, symbolic_diagnostics = await math_with_judge.symbolic_score(boxed_candidate, expected_answer)
    symbolic_timeouts = int(symbolic_diagnostics.get("symbolic_timeouts", 0))
    symbolic_status = symbolic_diagnostics.get("status")
    if library_reward > 0.5:
        metadata.setdefault("verifier_diagnostics", {})[name] = {
            "kind": math_with_judge.KIND,
            "status": "ok",
            "verdict": "symbolic_match",
            "library_reward": float(library_reward),
            "score": float(library_reward),
            "judge_called": False,
            "judge_calls": 0,
            "judge_attempts": 0,
            "extracted_answer": answer_candidate,
            "symbolic_timeouts": symbolic_timeouts,
            "symbolic_status": symbolic_status,
            "binding": binding,
            "rubric_sha256": rubric_sha256,
            "rubric_profile": math_with_judge.PROFILE,
        }
        return float(library_reward)

    started = time.monotonic()

    async def _judge_order(
        order_label: str,
        first_answer: str,
        second_answer: str,
        *,
        prior_attempts: int = 0,
        prior_failed: list[dict[str, Any]] | None = None,
        forward_verdict: str | None = None,
        forward_raw_reply: str | None = None,
    ) -> tuple[str | None, bool, str | None, list[dict[str, Any]], str, int]:
        system_msg, user_prompt, digest = math_with_judge.build_prompt(question, first_answer, second_answer)
        prompt_hash = hashlib.sha256((system_msg + "\n" + user_prompt).encode()).hexdigest()
        failed_attempts: list[dict[str, Any]] = []
        last_error: RuntimeError | None = None
        for attempt in range(3):
            total_attempts = prior_attempts + attempt + 1
            content = None
            attempt_config = config if attempt == 0 else replace(config, seed=config.seed + attempt)
            try:
                executor = _get_executor(config.max_concurrent_calls)
                content = await asyncio.get_running_loop().run_in_executor(
                    executor, _request, attempt_config, user_prompt, system_msg
                )
                try:
                    verdict_label, is_equal = math_with_judge.parse_verdict(content)
                except ValueError as error:
                    raise JudgeResponseError(str(error)) from error
                return verdict_label, is_equal, content, failed_attempts, prompt_hash, total_attempts
            except RuntimeError as error:
                last_error = error
                evidence = {
                    "order": order_label,
                    "attempt": attempt + 1,
                    "error": str(error),
                    **getattr(error, "diagnostics", {}),
                }
                if isinstance(content, str):
                    evidence["raw_reply"] = content[:65536]
                failed_attempts.append(evidence)
                diagnostics_record: dict[str, Any] = {
                    "kind": "general_judge",
                    "rubric_profile": math_with_judge.PROFILE,
                    "binding": binding,
                    "rubric_sha256": digest,
                    "rendered_prompt_sha256": prompt_hash,
                    "model": config.model,
                    "seed": config.seed,
                    "temperature": config.temperature,
                    "elapsed_seconds": time.monotonic() - started,
                    "verdict": "failed",
                    "failed_order": order_label,
                    "library_reward": float(library_reward),
                    "extracted_answer": answer_candidate,
                    "symbolic_timeouts": symbolic_timeouts,
                    "symbolic_status": symbolic_status,
                    "judge_called": True,
                    "judge_calls": 1 if order_label == "forward" else 2,
                    "judge_attempts": total_attempts,
                    "failure_policy": policy,
                    "attempts": [*(prior_failed or ()), *failed_attempts],
                }
                if order_label == "reverse":
                    diagnostics_record["forward_verdict"] = forward_verdict
                    diagnostics_record["forward_raw_reply"] = forward_raw_reply if binding is not None else None
                metadata.setdefault("verifier_diagnostics", {})[name] = diagnostics_record
                if attempt == 2 or isinstance(error, JudgeContextOverflow):
                    diagnostics = metadata["verifier_diagnostics"][name]
                    if policy == "zero" and isinstance(error, JudgeResponseError):
                        diagnostics.update(status="judge_error", fallback_reward=0.0)
                        logger.warning(
                            "Math judge failed; assigning zero reward and continuing: %s", json.dumps(diagnostics)
                        )
                        return None, False, content, failed_attempts, prompt_hash, total_attempts
                    logger.error("Math judge failed: %s", json.dumps(diagnostics))
                    raise
                await asyncio.sleep(2**attempt)
        assert last_error is not None
        raise last_error

    fwd_label, fwd_equal, fwd_reply, fwd_failed, fwd_hash, total_attempts = await _judge_order(
        "forward", expected_answer, answer_candidate
    )
    if fwd_label is None:
        return 0.0

    rev_label: str | None = None
    rev_equal = False
    rev_reply: str | None = None
    rev_failed: list[dict[str, Any]] = []
    if not fwd_equal:
        score = 0.0
        verdict = "judge_not_equal_forward"
        judge_calls = 1
    else:
        rev_label, rev_equal, rev_reply, rev_failed, _, total_attempts = await _judge_order(
            "reverse",
            answer_candidate,
            expected_answer,
            prior_attempts=total_attempts,
            prior_failed=fwd_failed,
            forward_verdict=fwd_label,
            forward_raw_reply=fwd_reply,
        )
        if rev_label is None:
            return 0.0
        score = 1.0 if rev_equal else 0.0
        verdict = "judge_equal" if rev_equal else "judge_not_equal_reverse"
        judge_calls = 2

    metadata.setdefault("verifier_diagnostics", {})[name] = {
        "kind": "general_judge",
        "status": "ok",
        "rubric_profile": math_with_judge.PROFILE,
        "verdict": verdict,
        "score": score,
        "library_reward": float(library_reward),
        "extracted_answer": answer_candidate,
        "symbolic_timeouts": symbolic_timeouts,
        "symbolic_status": symbolic_status,
        "judge_called": True,
        "judge_calls": judge_calls,
        "judge_attempts": total_attempts,
        "forward_verdict": fwd_label,
        "reverse_verdict": rev_label,
        "forward_raw_reply": fwd_reply if binding is not None else None,
        "reverse_raw_reply": rev_reply if binding is not None else None,
        "binding": binding,
        "rubric_sha256": rubric_sha256,
        "prompt_sha256": rubric_sha256,
        "rendered_prompt_sha256": fwd_hash,
        "elapsed_seconds": time.monotonic() - started,
        "max_context_length": config.max_context_length,
        "context_checked": config.check_context,
        "max_concurrent_calls": config.max_concurrent_calls,
        "max_tokens": config.max_tokens,
        "model": config.model,
        "failed_attempts": fwd_failed + rev_failed,
        "seed": config.seed,
        "temperature": config.temperature,
    }
    return score


async def _score_criteria(config, metadata, name, checks, answer, binding, rubric_sha256, policy):
    """Grade each check with the shared judge executor and retain its expected polarity."""
    started = time.monotonic()
    executor = _get_executor(config.max_concurrent_calls)
    loop = asyncio.get_running_loop()
    diagnostics = {
        "kind": "general_judge",
        "rubric_profile": pilot_rubrics.CRITERIA_PROFILE,
        "rubric_sha256": rubric_sha256,
        "binding": binding,
        "model": config.model,
        "checks": [],
    }
    metadata.setdefault("verifier_diagnostics", {})[name] = diagnostics
    for check in checks:
        prompt = pilot_rubrics.request_body(check["content"], answer)
        evidence = {
            "uid": check.get("uid"),
            "expected": check["pass_criteria"],
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "failed_attempts": [],
        }
        diagnostics["checks"].append(evidence)
        constrained = False
        for attempt in range(3):
            try:
                request_args = (prompt, pilot_rubrics.SYSTEM_PROMPT)
                if constrained:
                    request_args += (pilot_rubrics.VERDICT_PATTERN,)
                request_config = replace(config, max_tokens=min(config.max_tokens, 32)) if constrained else config
                reply = await loop.run_in_executor(executor, _request, request_config, *request_args)
                try:
                    evidence["verdict"] = pilot_rubrics.read_verdict(reply)
                except ValueError as error:
                    raise JudgeResponseError(
                        str(error), {"raw_reply": reply[:4096], "invalid_verdict": True}
                    ) from error
                break
            except RuntimeError as error:
                evidence["failed_attempts"].append(
                    {
                        "attempt": attempt + 1,
                        "constrained": constrained,
                        "error": str(error),
                        **getattr(error, "diagnostics", {}),
                    }
                )
                if attempt == 2 or isinstance(error, JudgeContextOverflow):
                    diagnostics.update(status="judge_error", elapsed_seconds=time.monotonic() - started)
                    if policy == "zero" and isinstance(error, JudgeResponseError):
                        diagnostics["fallback_reward"] = 0.0
                        return 0.0
                    raise
                if (
                    not constrained
                    and isinstance(error, JudgeResponseError)
                    and (
                        error.diagnostics.get("invalid_verdict") or error.diagnostics.get("finish_reason") == "length"
                    )
                ):
                    constrained = True
                    evidence["used_constrained_decoding"] = True
                else:
                    await asyncio.sleep(2**attempt)
    score = float(all(check["expected"] == check["verdict"] for check in diagnostics["checks"]))
    diagnostics.update(status="ok", score=score, elapsed_seconds=time.monotonic() - started)
    return score


async def general_judge_score(
    args: Any, sample: Any, *, name: str, target: Any, prediction: str | None = None, extract_answer: bool = True
) -> float:
    """Score one response with the configured OpenAI-compatible general judge."""
    metadata = getattr(sample, "metadata", None)
    if not isinstance(metadata, dict):
        raise ValueError("general-quality samples require dictionary metadata")
    query = metadata.get("judge_query")
    if not isinstance(query, str) or not query:
        raise ValueError("general-quality samples require metadata.judge_query")
    # Keep the original sample for training/records while grading the selected answer.
    prediction = str(sample.response) if prediction is None else prediction
    prompt_options = {} if extract_answer else {"extract_answer": False}
    resolved = judge_registry.resolve_request(args, name, query, prediction, target, **prompt_options)
    binding = None
    rubric_sha256 = None
    if resolved:
        config, prompt, prompt_sha256, parser, binding, rubric_sha256 = resolved
    else:
        prompt, prompt_sha256 = build_judge_prompt(
            name, query=query, prediction=prediction, target=target, **prompt_options
        )
        config = general_judge_config(args)
        parser = "yes-no" if name == "general-web_instruct_general_verifier" else "score-1-to-10"
    policy = getattr(args, "llm_judge_failure_policy", None) or os.environ.get("OI_MILES_JUDGE_FAILURE_POLICY", "zero")
    if policy not in {"zero", "raise"}:
        raise ValueError("OI_MILES_JUDGE_FAILURE_POLICY must be 'zero' or 'raise'")
    if parser == math_with_judge.KIND:
        prompt_text = getattr(sample, "prompt", None)
        raw_prompt_opens = isinstance(prompt_text, str) and prompt_text.rstrip().endswith("<think>")
        if not extract_answer and not math_with_judge.strip_thinking_traces(
            str(sample.response), prompt_opens_reasoning=raw_prompt_opens
        ):
            # Reject malformed/unclosed reasoning in the raw completion even when the
            # shared final-answer splitter already sliced after a nested </think>.
            prediction = ""
        prompt_opens_reasoning = extract_answer and raw_prompt_opens
        return await _score_math_with_judge(
            config=config,
            metadata=metadata,
            name=name,
            query=query,
            prediction=prediction,
            target=target,
            binding=binding,
            rubric_sha256=rubric_sha256,
            policy=policy,
            prompt_opens_reasoning=prompt_opens_reasoning,
        )
    if parser == pilot_rubrics.BOXED_KIND and prompt is None:
        metadata.setdefault("verifier_diagnostics", {})[name] = {
            "kind": pilot_rubrics.BOXED_KIND,
            "status": "ok",
            "verdict": "no_boxed_answer",
            "judge_called": False,
            "rubric_sha256": rubric_sha256,
            "rubric_profile": pilot_rubrics.BOXED_PROFILE,
        }
        return 0.0
    if parser == pilot_rubrics.CRITERIA_KIND:
        answer = extract_final_answer(prediction) if extract_answer else prediction
        return await _score_criteria(config, metadata, name, target, answer, binding, rubric_sha256, policy)
    # Explicit abstention makes no judge request, so it is deliberately excluded
    # from general_judge request/error metrics. rubric_profile links both paths.
    if parser == abstention.KIND and abstention.is_abstention(prediction):
        metadata.setdefault("verifier_diagnostics", {})[name] = {
            "kind": abstention.KIND,
            "status": "ok",
            "verdict": "abstain",
            "score": 0.5,
            "judge_called": False,
            "binding": binding,
            "rubric_sha256": rubric_sha256,
            "rubric_profile": abstention.PROFILE,
        }
        return 0.5
    started = time.monotonic()
    last_error: RuntimeError | None = None
    failed_attempts = []
    for attempt in range(3):
        content = None
        try:
            executor = _get_executor(config.max_concurrent_calls)
            content = await asyncio.get_running_loop().run_in_executor(executor, _request, config, prompt)
            if parser in ("yes-no", pilot_rubrics.BOXED_KIND):
                reasoning, score = parse_web_instruct_judge_response(content)
            elif parser == abstention.KIND:
                try:
                    reasoning, score = abstention.grade(content)
                except ValueError as error:
                    raise JudgeResponseError(str(error)) from error
            else:
                reasoning, score = parse_judge_response(content)
            break
        except RuntimeError as error:
            last_error = error
            evidence = {"attempt": attempt + 1, "error": str(error), **getattr(error, "diagnostics", {})}
            if isinstance(content, str):
                evidence["raw_reply"] = content[:65536]
            failed_attempts.append(evidence)
            metadata.setdefault("verifier_diagnostics", {})[name] = {
                "binding": binding,
                "rubric_sha256": rubric_sha256,
                "rendered_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "model": config.model,
                "seed": config.seed,
                "temperature": config.temperature,
                "elapsed_seconds": time.monotonic() - started,
                "verdict": "failed",
                "kind": "general_judge",
                **({"rubric_profile": abstention.PROFILE, "judge_called": True} if parser == abstention.KIND else {}),
                "failure_policy": policy,
                "attempts": list(failed_attempts),
            }
            if attempt == 2 or isinstance(error, JudgeContextOverflow):
                diagnostics = metadata["verifier_diagnostics"][name]
                if policy == "zero" and isinstance(error, JudgeResponseError):
                    diagnostics.update(status="judge_error", fallback_reward=0.0)
                    logger.warning(
                        "General judge failed; assigning zero reward and continuing: %s", json.dumps(diagnostics)
                    )
                    return 0.0
                logger.error("General judge failed: %s", json.dumps(diagnostics))
                raise
            await asyncio.sleep(2**attempt)
    else:
        assert last_error is not None
        raise last_error
    if not math.isfinite(score):
        raise RuntimeError(f"general judge returned non-finite score {score!r}")
    metadata.setdefault("verifier_diagnostics", {})[name] = {
        "kind": "general_judge",
        "status": "ok",
        "binding": binding,
        "rubric_sha256": rubric_sha256,
        "elapsed_seconds": time.monotonic() - started,
        "max_context_length": config.max_context_length,
        "context_checked": config.check_context,
        "max_concurrent_calls": config.max_concurrent_calls,
        "max_tokens": config.max_tokens,
        "model": config.model,
        "prompt_sha256": prompt_sha256,
        "reasoning": reasoning,
        "failed_attempts": failed_attempts,
        "rendered_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "raw_reply": content if binding is not None else None,
        "seed": config.seed,
        "temperature": config.temperature,
    }
    if parser == abstention.KIND:
        metadata["verifier_diagnostics"][name].update(
            rubric_profile=abstention.PROFILE, verdict=reasoning, judge_called=True, score=score
        )
    return score
