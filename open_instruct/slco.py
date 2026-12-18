"""Trainer-independent SLCO stopping for incremental tool rollouts."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

_VOLATILE_KEYS = {"episode_id", "request_id", "receipt_id", "trace_id", "timestamp", "created_at"}
_RECEIPT_TEXT = re.compile(r"\b(?:receipt|request)[-_ ]?id\s*[:=#]\s*[A-Za-z0-9_-]+", re.IGNORECASE)


@dataclass(frozen=True)
class PublicTransition:
    """An emitted action and its observed public response."""

    action: Any
    observation: Any


def _canonical(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): _canonical(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
            if str(key).lower() not in _VOLATILE_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, str):
        return _RECEIPT_TEXT.sub("<receipt-id>", " ".join(value.split()))
    if isinstance(value, float):
        return round(value, 10)
    return value


def transition_signature(evidence: PublicTransition) -> str:
    """Stable hash of public action/result semantics, excluding ephemeral IDs."""
    payload = json.dumps(
        {"action": _canonical(evidence.action), "observation": _canonical(evidence.observation)},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RepeatedTransitionRule:
    """Stop on a window of equivalent transitions that the caller deems eligible."""

    eligible: Callable[[PublicTransition], bool]
    window: int = 4
    first_turn: int = 4
    turn_limit: int | None = None
    action_key: Callable[[PublicTransition], Any] | None = None

    def __post_init__(self):
        if self.window < 2 or self.first_turn < 1:
            raise ValueError("Expected window >= 2 and first_turn >= 1")
        if self.turn_limit is not None and self.turn_limit <= max(self.window, self.first_turn):
            raise ValueError("Exclusive turn_limit leaves no eligible turns")

    def __call__(self, history: Sequence[PublicTransition], turn_count: int) -> bool:
        if turn_count < self.first_turn or len(history) < self.window:
            return False
        if self.turn_limit is not None and turn_count >= self.turn_limit:
            return False
        window = history[-self.window:]
        if not all(self.eligible(item) for item in window):
            return False
        if self.action_key is not None:
            key = self.action_key(window[0])
            if any(self.action_key(item) != key for item in window[1:]):
                return False
        return len({transition_signature(item) for item in window}) == 1


class SLCOController:
    """Observe one bounded rollout in active or shadow mode."""

    def __init__(
        self,
        rule: Callable[[Sequence[PublicTransition], int], bool],
        *,
        mode: Literal["active", "shadow"] = "shadow",
    ):
        if mode not in ("active", "shadow"):
            raise ValueError("Expected active or shadow SLCO mode")
        self.rule = rule
        self.mode = mode
        self.first_stop: int | None = None
        self._history: list[PublicTransition] = []
        self._done = False

    @property
    def history(self) -> tuple[PublicTransition, ...]:
        return tuple(self._history)

    def observe(self, transition: PublicTransition, *, done: bool) -> bool:
        """Return whether to stop before sampling another action."""
        if self._done:
            raise ValueError("Create a new controller for each rollout")
        self._history.append(transition)
        self._done = done
        if done or self.first_stop is not None:
            return False
        count = len(self._history)
        if self.rule(self._history, count):
            self.first_stop = count
            return self.mode == "active"
        return False
