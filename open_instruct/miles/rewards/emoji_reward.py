"""Opt-in discounts for emoji policy violations after a task passes."""

from collections import Counter

import emoji

from open_instruct.miles.configuration import validation
from open_instruct.miles.configuration.emoji_reward import Config
from open_instruct.miles.errors import InputError

_QUALIFIED = {emoji.STATUS["fully_qualified"], emoji.STATUS["minimally_qualified"]}
_MODES = ("neutral", "forbid", "require_exact", "require_count", "ignore")

__all__ = ["Config", "adjust_components", "resolve_policy", "sequences"]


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
    if not violation:
        discount = 0.0
    elif mode == "neutral" and config.neutral_severity_penalties is not None:
        schedule = config.neutral_severity_penalties
        discount = schedule[min(len(seen), len(schedule)) - 1]
    elif mode == "neutral":
        discount = config.neutral_penalty
    else:
        discount = config.explicit_penalty
    metadata["grading"]["emoji_reward"] = {
        "mode": mode,
        "emoji_count": len(seen),
        "discount": discount,
        "task_verifiers": [component["name"] for component in eligible],
    }
    if discount:
        for component in eligible:
            floor = config.task_floors.get(component["name"], 0.0)
            headroom = max(0.0, component["score"] - floor)
            component["task_score"] = component["score"]
            component["score"] -= discount * headroom
