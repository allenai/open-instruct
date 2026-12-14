"""Opt-in discounts for emoji policy violations after a task passes."""

import dataclasses
from collections import Counter

import emoji

from open_instruct.miles.configuration import validation
from open_instruct.miles.errors import InputError

_QUALIFIED = {emoji.STATUS["fully_qualified"], emoji.STATUS["minimally_qualified"]}
_MODES = ("neutral", "forbid", "require_exact", "require_count", "ignore")


@dataclasses.dataclass(frozen=True)
class Config:
    """Raw verifier score thresholds and fractional discounts for passing tasks."""

    task_verifiers: dict[str, float]
    neutral_penalty: float = 0.0
    explicit_penalty: float = 0.25
    apply_to_unlabeled: bool = False

    @classmethod
    def from_mapping(cls, value):
        name = "core.emoji_reward"
        validation.fields(value, name, {field.name for field in dataclasses.fields(cls)})
        thresholds = validation.mapping(value.get("task_verifiers"), f"{name}.task_verifiers")
        if not thresholds:
            raise InputError(f"{name}.task_verifiers must name at least one task verifier")
        for verifier, threshold in thresholds.items():
            validation.text(verifier, f"{name}.task_verifiers key")
            validation.number(threshold, f"{name}.task_verifiers.{verifier}", exclusive_min=True)
        config = cls(**value)
        validation.number(config.neutral_penalty, f"{name}.neutral_penalty", maximum=1)
        validation.number(config.explicit_penalty, f"{name}.explicit_penalty", maximum=1)
        validation.boolean(config.apply_to_unlabeled, f"{name}.apply_to_unlabeled")
        return config


def sequences(text):
    """Count qualified Unicode emoji sequences using the Arena incidence definition."""
    matches = []
    for token in emoji.analyze(text, join_emoji=False):
        match = token.value
        if (
            isinstance(match, emoji.EmojiMatch)
            and match.data is not None
            and match.data["status"] in _QUALIFIED
            and text[match.end : match.end + 1] != "\ufe0e"
        ):
            matches.append(token.chars.replace("\ufe0f", ""))
    return matches


def resolve_policy(config, policy):
    """Validate the row policy before running task verifiers."""
    name = "metadata.emoji_policy"
    if policy is None:
        mode = "neutral" if config.apply_to_unlabeled else "ignore"
        policy = {"mode": mode}
    validation.mapping(policy, name)
    mode = validation.choice(policy.get("mode"), f"{name}.mode", _MODES)
    field = {"require_exact": "emoji", "require_count": "count"}.get(mode)
    validation.fields(policy, name, {"mode", field} if field else {"mode"})
    target = None
    if mode == "require_exact":
        expected = policy.get("emoji")
        if (
            not isinstance(expected, list)
            or not expected
            or any(
                not isinstance(glyph, str) or sequences(glyph) != [glyph.replace("\ufe0f", "")] for glyph in expected
            )
        ):
            raise InputError(f"{name}.emoji must be a nonempty list of qualified emoji sequences")
        target = Counter(glyph.replace("\ufe0f", "") for glyph in expected)
    elif mode == "require_count":
        target = validation.integer(policy.get("count"), f"{name}.count")
    return mode, target


def adjust_components(config, parts, metadata, components, policy):
    """Discount only positively weighted task scores that met their configured thresholds."""
    mode, target = policy
    if mode == "ignore" or parts.gate or parts.completion_status == "truncated":
        return
    eligible = [
        component
        for component in components
        if component["name"] in config.task_verifiers
        and component["weight"] > 0
        and component["score"] >= config.task_verifiers[component["name"]]
        and not metadata["grading"]["components"][component["name"]]["gate"]
    ]
    if not eligible:
        return
    seen = sequences(parts.response)
    if mode == "require_exact":
        violation = Counter(seen) != target
    elif mode == "require_count":
        violation = len(seen) != target
    else:
        violation = bool(seen)
    penalty = config.neutral_penalty if mode == "neutral" else config.explicit_penalty
    discount = penalty if violation else 0.0
    metadata["grading"]["emoji_reward"] = {
        "mode": mode,
        "emoji_count": len(seen),
        "discount": discount,
        "task_verifiers": [component["name"] for component in eligible],
    }
    if discount:
        for component in eligible:
            component["task_score"] = component["score"]
            component["score"] *= 1.0 - discount
