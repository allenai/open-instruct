# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pinned NeMo Gym math-with-judge prompt contract, extraction, and verdict parsing.

Ported from NVIDIA-NeMo/Gym 002793c92278e73869fbba9e1eac18ee3d6214aa,
resources_servers/math_with_judge/app.py and nemo_gym/verification/judge.py.
Symbolic Math-Verify runs first; on symbolic mismatch with a non-empty boxed
candidate, an LLM equivalence judge evaluates both (expected, candidate) and
(candidate, expected) orders and awards 1.0 iff both return [[A=B]].
"""

# ruff: noqa: E501
import hashlib
import importlib
import json
import re
from typing import Any

RUBRIC_SHA256 = "2485841e2c149b071be378b75ab2238510baaa20f1cde1883c398cd9ee8658eb"
KIND = "nemo_math_with_judge_v1"
PROFILE = "nvidia/math-with-judge-v1"
EQUAL_LABEL = "[[A=B]]"
NOT_EQUAL_LABEL = "[[A!=B]]"

JUDGE_SYSTEM_MESSAGE = """Please act as an impartial judge and evaluate the equivalence of the solutions given by two AI assistants to the mathematical problem displayed below. You will be given AI assistant A's answer and AI assistant B's answer. Your job is to evaluate whether assistant A's answer is equivalent to assistant B's answer.

Consider the mathematical equivalence of the AI assistants' answers above all other considerations. If the problem requests special formatting instructions, you may disregard any formatting considerations when evaluating the answers -- consider only mathematical equivalence.

After evaluating both answers for equivalence, you must output only one of the following choices as your final verdict with a label:

1.  The AI assistants' answers are equivalent: [[A=B]]
2.  The AI assistants' answers are different: [[A!=B]]

Example output: "My final verdict is different [[A!=B]]"."""

JUDGE_PROMPT_TEMPLATE = (
    "<|Problem|>\n{question}\n\n"
    "<|Start of Assistant A's Answer|>\n{first_answer}\n<|End of Assistant A's Answer|>\n\n"
    "<|Start of Assistant B's Answer|>\n{second_answer}\n<|End of Assistant B's Answer|>"
)

_VERDICT_RE = re.compile(r"\[\[\s*A\s*(!\s*)?=\s*B\s*\]\]")


def strip_thinking_traces(text: str, *, prompt_opens_reasoning: bool = False) -> str:
    """Strip <think>/<thinking> blocks in O(n) time and reject unclosed reasoning.

    When ``prompt_opens_reasoning`` is True (the rendered prompt ended with ``<think>``),
    the response starts at ``<think>`` nesting depth 1 until matching ``</think>`` tags
    close it. Any unmatched opening tag (including nested blocks) returns empty text so
    unfinished scratchpad content is never graded as a final answer.
    """
    for open_tag, close_tag in (("<think>", "</think>"), ("<thinking>", "</thinking>")):
        out: list[str] = []
        pos = 0
        depth = 1 if (open_tag == "<think>" and prompt_opens_reasoning) else 0
        open_len = len(open_tag)
        close_len = len(close_tag)
        while True:
            next_open = text.find(open_tag, pos)
            next_close = text.find(close_tag, pos)
            if next_open == -1 and next_close == -1:
                if depth > 0:
                    return ""
                out.append(text[pos:])
                break
            if next_open != -1 and (next_close == -1 or next_open < next_close):
                if depth == 0:
                    out.append(text[pos:next_open])
                depth += 1
                pos = next_open + open_len
            else:
                if depth > 0:
                    depth -= 1
                else:
                    # Unpaired closing tag: discard everything up through the closer.
                    out.clear()
                pos = next_close + close_len
        text = "".join(out)
    return text.strip()


def extract_last_boxed_answer(response: str, *, prompt_opens_reasoning: bool = False) -> str | None:
    """Extract the exact contents of the last complete ``\\boxed{...}`` in a single O(n) pass."""
    visible = strip_thinking_traces(response, prompt_opens_reasoning=prompt_opens_reasoning)
    marker = "\\boxed{"
    marker_len = len(marker)
    open_boxes: list[tuple[int, int, int]] = []
    last_opener = -1
    last_complete: str | None = None
    depth = 0
    index = 0
    length = len(visible)
    while index < length:
        if visible.startswith(marker, index):
            depth += 1
            open_boxes.append((index, index + marker_len, depth))
            index += marker_len
            continue
        char = visible[index]
        if char == "\\" and index + 1 < length and visible[index + 1] in ("\\", "{", "}"):
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            if open_boxes and open_boxes[-1][2] == depth:
                opener, content_start, _ = open_boxes.pop()
                if opener > last_opener:
                    last_opener = opener
                    last_complete = visible[content_start:index]
            if depth > 0:
                depth -= 1
        index += 1
    return last_complete


def validate_structured_target(target: Any) -> dict[str, str]:
    if not isinstance(target, dict) or set(target) != {"kind", "question", "answer"} or target["kind"] != KIND:
        raise ValueError("math_with_judge structured target requires kind, question, and answer")
    if any(not isinstance(target[k], str) or not target[k].strip() for k in ("question", "answer")):
        raise ValueError("math_with_judge requires nonempty question and answer strings")
    return target


def question_from_judge_query(query: str) -> str:
    """Recover the user problem text when judge_query stores serialized chat messages."""
    stripped = query.strip()
    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return stripped
        if isinstance(parsed, list):
            for message in reversed(parsed):
                if isinstance(message, dict) and message.get("role") == "user":
                    content = message.get("content")
                    if isinstance(content, str) and content.strip():
                        return content.strip()
    return stripped


def resolve_target(target: Any, query: str) -> tuple[str, str]:
    """Return (question, expected_answer) from either a structured target dict or a plain reference string."""
    if isinstance(target, dict):
        validated = validate_structured_target(target)
        return validated["question"].strip(), validated["answer"].strip()
    if not isinstance(target, str) or not target.strip():
        raise ValueError("math_with_judge requires a nonempty reference answer string or structured target")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("math_with_judge requires metadata.judge_query when using a plain reference target")
    question = question_from_judge_query(query)
    if not question:
        raise ValueError("math_with_judge could not recover a nonempty question from metadata.judge_query")
    return question, target.strip()


def rubric_digest() -> str:
    return hashlib.sha256((JUDGE_SYSTEM_MESSAGE + "\n" + JUDGE_PROMPT_TEMPLATE).encode()).hexdigest()


def build_prompt(question: str, first_answer: str, second_answer: str) -> tuple[str, str, str]:
    """Build (system_message, user_prompt, rubric_sha256) with pinned rubric drift verification."""
    digest = rubric_digest()
    if digest != RUBRIC_SHA256:
        raise RuntimeError("Pinned math_with_judge rubric drift")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("math_with_judge requires a nonempty question")
    if not isinstance(first_answer, str) or not first_answer.strip():
        raise ValueError("math_with_judge requires a nonempty first_answer")
    if not isinstance(second_answer, str) or not second_answer.strip():
        raise ValueError("math_with_judge requires a nonempty second_answer")
    prompt = JUDGE_PROMPT_TEMPLATE.format(
        question=question.strip(), first_answer=first_answer.strip(), second_answer=second_answer.strip()
    )
    return JUDGE_SYSTEM_MESSAGE, prompt, digest


def normalize_verdict(text: str) -> str:
    """Canonicalize whitespace inside [[A=B]] / [[A!=B]] markers without changing other text."""
    return _VERDICT_RE.sub(lambda match: NOT_EQUAL_LABEL if match.group(1) else EQUAL_LABEL, text)


def parse_verdict(content: str) -> tuple[str, bool]:
    """Parse the final [[A=B]] or [[A!=B]] verdict after stripping thinking traces.

    Raises ValueError on empty replies or replies lacking an explicit verdict marker
    so transport/format errors surface as judge_error instead of silent zero rewards.
    """
    cleaned = strip_thinking_traces(content)
    if not cleaned:
        raise ValueError("empty math_with_judge response")
    normalized = normalize_verdict(cleaned)
    equal_pos = normalized.rfind(EQUAL_LABEL)
    not_equal_pos = normalized.rfind(NOT_EQUAL_LABEL)
    if equal_pos == not_equal_pos:
        raise ValueError("math_with_judge response has no [[A=B]] or [[A!=B]] verdict")
    if equal_pos > not_equal_pos:
        return EQUAL_LABEL, True
    return NOT_EQUAL_LABEL, False


async def symbolic_score(prediction: str, expected_answer: str) -> tuple[float, dict[str, Any]]:
    """Run MILES's subprocess-isolated LaTeX-only Math-Verify grader before falling back to the LLM judge."""
    verifier_module = importlib.import_module("open_instruct.miles.rewards.math_verifier")
    result = await verifier_module.BoxedLatexMathVerifier().async_call([], prediction, expected_answer)
    return float(result.score), dict(result.diagnostics or {})


def summarize_metrics(samples: list[Any]) -> dict[str, float]:
    """Aggregate per-batch math_with_judge diagnostics for rollout logging."""
    records = [
        record
        for sample in samples
        for record in ((getattr(sample, "metadata", None) or {}).get("verifier_diagnostics") or {}).values()
        if isinstance(record, dict) and record.get("rubric_profile") == PROFILE
    ]
    if not records:
        return {}
    total = len(records)
    symbolic_matches = sum(record.get("verdict") == "symbolic_match" for record in records)
    no_boxed = sum(record.get("verdict") == "no_boxed_answer" for record in records)
    judge_called = sum(bool(record.get("judge_called")) for record in records)
    judge_rescued = sum(record.get("verdict") == "judge_equal" for record in records)
    asymmetric = sum(record.get("verdict") == "judge_not_equal_reverse" for record in records)
    errors = sum(record.get("status") == "judge_error" for record in records)
    total_calls = sum(int(record.get("judge_calls", 0)) for record in records)
    return {
        "rollout/math_with_judge/samples": total,
        "rollout/math_with_judge/symbolic_match_fraction": symbolic_matches / total,
        "rollout/math_with_judge/no_boxed_fraction": no_boxed / total,
        "rollout/math_with_judge/judge_called_fraction": judge_called / total,
        "rollout/math_with_judge/judge_rescued_fraction": judge_rescued / total,
        "rollout/math_with_judge/asymmetric_disagreement_fraction": asymmetric / total,
        "rollout/math_with_judge/judge_calls_mean": total_calls / total,
        "rollout/math_with_judge/judge_error_fraction": errors / total,
    }
