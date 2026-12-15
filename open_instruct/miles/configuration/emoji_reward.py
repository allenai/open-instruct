"""Stdlib-only configuration for opt-in task-gated emoji reward discounts."""

import dataclasses

from open_instruct.miles.configuration import validation
from open_instruct.miles.errors import InputError


@dataclasses.dataclass(frozen=True)
class Config:
    """Raw verifier score thresholds, floors, and fractional discounts for passing tasks."""

    task_verifiers: dict[str, float]
    neutral_penalty: float = 0.0
    explicit_penalty: float = 0.25
    apply_to_unlabeled: bool = False
    task_floors: dict[str, float] = dataclasses.field(default_factory=dict)
    neutral_severity_penalties: list[float] | None = None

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
        floors = validation.mapping(value.get("task_floors", {}), f"{name}.task_floors")
        for verifier, floor in floors.items():
            validation.text(verifier, f"{name}.task_floors key")
            if verifier not in thresholds:
                raise InputError(f"{name}.task_floors.{verifier} must also appear in {name}.task_verifiers")
            validation.number(floor, f"{name}.task_floors.{verifier}", maximum=thresholds[verifier])
        schedule = value.get("neutral_severity_penalties")
        if schedule is not None:
            if not isinstance(schedule, list) or not schedule:
                raise InputError(f"{name}.neutral_severity_penalties must be a nonempty list of discounts")
            previous = 0.0
            for index, discount in enumerate(schedule):
                validation.number(discount, f"{name}.neutral_severity_penalties[{index}]", maximum=1)
                if discount < previous:
                    raise InputError(f"{name}.neutral_severity_penalties must be non-decreasing")
                previous = discount
        neutral_penalty = value.get("neutral_penalty", 0.0)
        explicit_penalty = value.get("explicit_penalty", 0.25)
        apply_to_unlabeled = value.get("apply_to_unlabeled", False)
        validation.number(neutral_penalty, f"{name}.neutral_penalty", maximum=1)
        validation.number(explicit_penalty, f"{name}.explicit_penalty", maximum=1)
        validation.boolean(apply_to_unlabeled, f"{name}.apply_to_unlabeled")
        if schedule is not None and neutral_penalty > 0:
            raise InputError(f"{name}.neutral_severity_penalties cannot be combined with a nonzero neutral_penalty")
        return cls(
            task_verifiers=dict(thresholds),
            neutral_penalty=neutral_penalty,
            explicit_penalty=explicit_penalty,
            apply_to_unlabeled=apply_to_unlabeled,
            task_floors=dict(floors),
            neutral_severity_penalties=list(schedule) if schedule is not None else None,
        )
