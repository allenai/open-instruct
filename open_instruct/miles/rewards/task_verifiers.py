"""Provide lightweight reward adapters for prepared task datasets. Multiplication
and answer-format checks run locally, while the instruction-following adapter
translates manifest targets into Open Instruct's existing verifier format. Shared
answer normalization and deferred grading imports let data preparation validate
these targets without loading the full math and NLP dependency stack.
"""

import ast
import dataclasses
import importlib
import json
import re
from decimal import Decimal, InvalidOperation

from open_instruct.miles.errors import InputError


def scalar_target(target):
    if isinstance(target, list):
        if len(target) != 1:
            raise InputError("Expected a singleton answer")
        target = target[0]
    if target is None or not str(target).strip() or isinstance(target, dict):
        raise InputError("Expected a nonempty scalar answer")
    normalized = str(target).strip()
    if normalized.startswith("[") and normalized.endswith("]"):
        raise InputError("Scalar answer must not be a stringified list")
    return normalized.replace(",", "")


@dataclasses.dataclass
class RewardConfig:
    pass


@dataclasses.dataclass
class RewardResult:
    score: float
    cost: float = 0.0


class MultiplicationVerifier:
    """Score one complete numeric answer after any reasoning."""

    def __init__(self, verifier_config=None):
        pass

    @classmethod
    def get_config_class(cls):
        return RewardConfig

    async def async_call(self, tokens, prediction, label, **kwargs):
        final = prediction.rsplit("</think>", 1)[-1]
        if final.count("<answer>") != 1 or final.count("</answer>") != 1:
            return RewardResult(0.0)
        _, _, rest = final.partition("<answer>")
        answer, closing, _ = rest.partition("</answer>")
        answer = answer.strip()
        if not closing or not re.fullmatch(
            r"[+-]?(?:(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", answer
        ):
            return RewardResult(0.0)
        try:
            product = Decimal(answer.replace(",", ""))
            score = float(product.is_finite() and product == Decimal(scalar_target(label)))
        except (InvalidOperation, TypeError, ValueError):
            score = 0.0
        return RewardResult(score)


class R1FormatVerifier(MultiplicationVerifier):
    grading_objective = "format"
    # The full-input check requires a raw closing-think boundary. Its response
    # presentation check is also useful for explicitly non-thinking policies.
    grading_requires_reasoning_scopes = ("full",)

    async def async_call(self, tokens, prediction, label, **kwargs):
        return RewardResult(float(re.match(r".*?</think>\s*<answer>.*?</answer>", prediction, re.DOTALL) is not None))

    async def async_call_final_answer(self, tokens, prediction, label, **kwargs):
        # The reward adapter already validated and removed the closing-think
        # marker. Keep the existing answer-tag format check on the selected suffix.
        return RewardResult(float(re.match(r"\s*<answer>.*?</answer>", prediction, re.DOTALL) is not None))


class ManifestIFVerifier(MultiplicationVerifier):
    """Translate canonical baseline constraint targets to OI's legacy list wrapper."""

    grading_accepts_selected_input = True

    async def async_call(self, tokens, prediction, label, **kwargs):
        target = label
        if isinstance(target, str):
            try:
                target = json.loads(target)
            except ValueError:
                target = ast.literal_eval(target)
        if isinstance(target, list):
            if len(target) != 1:
                raise InputError("IF target requires exactly one constraint bundle")
            target = target[0]
            if isinstance(target, str):
                target = json.loads(target)
        if not isinstance(target, dict) or "instruction_id" not in target or "kwargs" not in target:
            raise InputError("IF target requires instruction_id and kwargs")
        # Grading imports math/NLP dependencies; defer them so dataset planning
        # and the lightweight preparation verifiers work without that stack.
        factory = importlib.import_module("open_instruct.ground_truth_utils").IFEvalVerifier
        return await factory().async_call(tokens, prediction, repr([target]), **kwargs)

    async def async_call_final_answer(self, tokens, prediction, label, **kwargs):
        # Native IF normalizes both full responses and extracted final answers.
        return await self.async_call(tokens, prediction, label, **kwargs)
