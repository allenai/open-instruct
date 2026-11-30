"""Selection policy independent of pool membership, replay and exposure accounting."""

import math
from collections import Counter

from open_instruct.miles.errors import InputError

TRANSITIONS = ("on_exhaustion",)


def _validate_weights(weights, pools, *, context="Pool weights"):
    if not isinstance(weights, dict) or set(weights) != set(pools):
        raise InputError(f"{context} require weights for exactly the configured pool names")
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in weights.values()):
        raise InputError(f"{context} must be finite nonnegative numbers")
    if sum(weights.values()) <= 0:
        raise InputError(f"{context} must have positive total weight")
    return {name: float(value) if isinstance(value, float) else value for name, value in weights.items()}


def _validate_stages(stages, pools):
    if not isinstance(stages, list) or not stages:
        raise InputError("data.sampling.stages must be a nonempty list of named stage tables")
    validated = []
    seen_names = set()
    last_index = len(stages) - 1
    for idx, entry in enumerate(stages):
        if not isinstance(entry, dict):
            raise InputError("Each stage entry must be a table with name, weights, and optional transition")
        if set(entry) - {"name", "weights", "transition"} or not {"name", "weights"} <= set(entry):
            raise InputError("Each stage entry accepts name, weights, and optional transition")
        name = entry["name"]
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            raise InputError("Each stage name must be a nonempty string without leading or trailing whitespace")
        if name in seen_names:
            raise InputError(f"Duplicate stage name {name!r} in data.sampling.stages")
        seen_names.add(name)
        weights = _validate_weights(entry["weights"], pools, context=f"stages[{name!r}]")
        stage = {"name": name, "weights": weights}
        if idx < last_index:
            transition = entry.get("transition")
            if transition not in TRANSITIONS:
                raise InputError(
                    f"Non-final stage {name!r} requires transition in {TRANSITIONS!r}; got {transition!r}"
                )
            stage["transition"] = transition
        elif "transition" in entry:
            raise InputError(f"Final stage {name!r} cannot specify a transition")
        validated.append(stage)
    return validated


def validate(sampling, pools):
    if not isinstance(sampling, dict) or set(sampling) - {"policy", "weights", "stages", "priority"}:
        raise InputError("data.sampling accepts policy, optional weights, stages and priority")
    policy = sampling.get("policy", "shuffle")
    if policy not in ("shuffle", "uniform", "weighted", "exposure"):
        raise InputError("data.sampling.policy must be shuffle, uniform, weighted, or exposure")
    has_weights = "weights" in sampling
    has_stages = "stages" in sampling
    if policy == "weighted":
        if has_weights and has_stages:
            raise InputError("Weighted sampling accepts either weights or stages, not both")
        if has_stages:
            result = {"policy": policy, "stages": _validate_stages(sampling["stages"], pools)}
        else:
            result = {
                "policy": policy,
                "weights": _validate_weights(sampling.get("weights"), pools, context="Weighted sampling"),
            }
    else:
        if has_weights:
            raise InputError("Pool weights require data.sampling.policy=weighted")
        if has_stages:
            raise InputError("Pool stages require data.sampling.policy=weighted")
        result = {"policy": policy}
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


def stage_weights(sampling, stage_index=0):
    """Return pool weights for ``stage_index`` (or top-level weights when unstaged)."""
    stages = sampling.get("stages")
    if stages is not None:
        return stages[stage_index]["weights"]
    return sampling["weights"]


def stage_name(sampling, stage_index=0):
    """Return the active stage name when ``stages`` is configured, else ``None``."""
    stages = sampling.get("stages")
    if stages is not None:
        return stages[stage_index]["name"]
    return None


def priority_value(metadata, field):
    """Use the same four historical strata as standalone priority sampling."""
    value = (metadata or {}).get(field)
    if type(value) is not int or not 1 <= value <= 4:
        raise InputError(f"Priority metadata.{field} must be an integer in 1..4; got {value!r}")
    return value


def draw_weights(sampling, active, *, trained, targets, terminal, pending, stage_index=0):
    """Return relative draw weights; only exposure policy reads training outcomes."""
    if sampling["policy"] == "weighted":
        current = stage_weights(sampling, stage_index)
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
