"""Selection policy independent of pool membership, replay and exposure accounting."""

import math
from collections import Counter

from open_instruct.miles.errors import InputError


def _validate_weights(weights, pools, *, context="Pool weights"):
    if not isinstance(weights, dict) or set(weights) != set(pools):
        raise InputError(f"{context} require weights for exactly the configured pool names")
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in weights.values()):
        raise InputError(f"{context} must be finite nonnegative numbers")
    if sum(weights.values()) <= 0:
        raise InputError(f"{context} must have positive total weight")
    return {name: float(value) if isinstance(value, float) else value for name, value in weights.items()}


def validate(sampling, pools):
    if not isinstance(sampling, dict) or set(sampling) - {"policy", "weights", "weight_schedule", "priority"}:
        raise InputError("data.sampling accepts policy, optional weights, weight_schedule and priority")
    policy = sampling.get("policy", "shuffle")
    if policy not in ("shuffle", "uniform", "weighted", "exposure"):
        raise InputError("data.sampling.policy must be shuffle, uniform, weighted, or exposure")
    weights = sampling.get("weights")
    if policy == "weighted":
        validated_weights = _validate_weights(weights, pools, context="Weighted sampling")
    elif "weights" in sampling:
        raise InputError("Pool weights require data.sampling.policy=weighted")
    result = {"policy": policy, **({"weights": validated_weights} if policy == "weighted" else {})}
    if "weight_schedule" in sampling:
        if policy != "weighted":
            raise InputError("Pool weight_schedule requires data.sampling.policy=weighted")
        schedule = sampling["weight_schedule"]
        if not isinstance(schedule, list) or not schedule:
            raise InputError("data.sampling.weight_schedule must be a nonempty list of step/weights entries")
        validated_schedule = []
        previous_step = -1
        for entry in schedule:
            if not isinstance(entry, dict) or set(entry) != {"step", "weights"}:
                raise InputError("Each weight_schedule entry requires exactly step and weights")
            step = entry["step"]
            if type(step) is not int or step < 0 or step <= previous_step:
                raise InputError("weight_schedule steps must be strictly increasing nonnegative integers")
            previous_step = step
            validated_schedule.append(
                {
                    "step": step,
                    "weights": _validate_weights(entry["weights"], pools, context=f"weight_schedule[{step}]"),
                }
            )
        if validated_schedule[0]["step"] == 0 and validated_schedule[0]["weights"] != validated_weights:
            raise InputError("weight_schedule[0] weights must match data.sampling.weights")
        result["weight_schedule"] = validated_schedule
    if "priority" in sampling:
        priority = sampling["priority"]
        if policy not in ("uniform", "exposure"):
            raise InputError("Priority ordering requires data.sampling.policy=uniform or exposure")
        if (
            not isinstance(priority, dict)
            or set(priority) != {"field"}
            or not isinstance(priority["field"], str)
            or not priority["field"].strip()
        ):
            raise InputError("data.sampling.priority requires a nonempty metadata field")
        result["priority"] = {"field": priority["field"]}
    return result


def effective_weights(sampling, step=0):
    """Return active pool weights for ``step``, applying piecewise-linear ``weight_schedule`` if set."""
    schedule = sampling.get("weight_schedule")
    if not schedule:
        return sampling["weights"]
    if step < schedule[0]["step"]:
        return sampling["weights"]
    if step >= schedule[-1]["step"]:
        return schedule[-1]["weights"]
    for left, right in zip(schedule, schedule[1:], strict=False):
        if left["step"] <= step <= right["step"]:
            span = right["step"] - left["step"]
            alpha = (step - left["step"]) / span
            return {
                name: left["weights"][name] + alpha * (right["weights"][name] - left["weights"][name])
                for name in left["weights"]
            }
    return schedule[-1]["weights"]


def priority_value(metadata, field):
    """Use the same four historical strata as standalone priority sampling."""
    value = (metadata or {}).get(field)
    if type(value) is not int or not 1 <= value <= 4:
        raise InputError(f"Priority metadata.{field} must be an integer in 1..4; got {value!r}")
    return value


def draw_weights(sampling, active, *, trained, targets, terminal, pending, step=0):
    """Return relative draw weights; only exposure policy reads training outcomes."""
    if sampling["policy"] == "weighted":
        current = effective_weights(sampling, step)
        maximum = max(current[p] for p in active)
        return [current[p] / maximum for p in active]
    if sampling["policy"] != "exposure":
        return [1.0] * len(active)
    outstanding = Counter(entry["pool"] for entry in pending.values())
    weights = []
    for name in active:
        delivery = max(0.05, (trained[name] + 1) / (terminal[name] + 2))
        deficit = targets[name] - trained[name] - outstanding[name] * delivery
        # Bound proposal ratios (20:1) and use a 64-group correction horizon.
        weight = math.exp(max(-3, min(3, deficit / 64))) / delivery
        weights.append(max(0.25, min(5.0, weight)))
    return weights
