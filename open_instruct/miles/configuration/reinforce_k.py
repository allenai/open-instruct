"""CPU preflight for the REINFORCE-K custom loss (arXiv:2612.27713)."""

import json
import math

from open_instruct.miles.errors import InputError

LOSS_FUNCTION_PATH = "open_instruct.miles.losses.reinforce_k.policy_loss"

ENV_BETA = "OI_MILES_REINFORCE_K_BETA"
ENV_MAX_LOG_RATIO = "OI_MILES_REINFORCE_K_MAX_LOG_RATIO"
ENV_MAX_WEIGHT = "OI_MILES_REINFORCE_K_MAX_WEIGHT"

DEFAULT_BETA = 1e-3
DEFAULT_MAX_LOG_RATIO = 20.0
# Upper bound ensuring exp(max_log_ratio)^2 stays safely below fp32 overflow (~3.4e38).
MAX_SAFE_LOG_RATIO = 40.0

_INCOMPATIBLE_OPTIONS = (
    "use_tis",
    "custom_tis_function_path",
    "use_rollout_logprobs",
    "use_opsm",
    "true_on_policy_mode",
    "custom_pg_loss_reducer_function_path",
    "multi_lora",
    "use_opd",
)


def is_enabled(options):
    return options.get("loss_type") == "custom_loss" and options.get("custom_loss_function_path") == LOSS_FUNCTION_PATH


def _parse_env_float(raw, name, *, allow_zero=False, max_value=None):
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise InputError(f"{name} must be a finite float; got {raw!r}") from exc
    if not math.isfinite(value) or (value < 0.0 if allow_zero else value <= 0.0):
        bound = ">= 0" if allow_zero else "> 0"
        raise InputError(f"{name} must be a finite float {bound}; got {raw!r}")
    if max_value is not None and value > max_value:
        raise InputError(f"{name} must be <= {max_value:g}; got {raw!r}")
    return value


def _train_env_dict(options):
    raw = options.get("train_env_vars")
    if raw is None:
        return {}
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise InputError(f"miles.train_env_vars is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise InputError(f"miles.train_env_vars must be a mapping; got {type(raw).__name__}")
    return raw


def validate(options):
    """Validate REINFORCE-K configuration before launch."""
    if not is_enabled(options):
        return
    if options.get("advantage_estimator", "grpo") != "grpo":
        raise InputError("REINFORCE-K requires advantage_estimator=grpo")
    for name in _INCOMPATIBLE_OPTIONS:
        if options.get(name):
            raise InputError(f"REINFORCE-K is incompatible with miles.{name}")
    env = _train_env_dict(options)
    if ENV_BETA in env:
        _parse_env_float(env[ENV_BETA], f"miles.train_env_vars.{ENV_BETA}", allow_zero=True)
    if ENV_MAX_LOG_RATIO in env:
        _parse_env_float(
            env[ENV_MAX_LOG_RATIO],
            f"miles.train_env_vars.{ENV_MAX_LOG_RATIO}",
            allow_zero=False,
            max_value=MAX_SAFE_LOG_RATIO,
        )
    if ENV_MAX_WEIGHT in env and str(env[ENV_MAX_WEIGHT]).strip() != "":
        _parse_env_float(env[ENV_MAX_WEIGHT], f"miles.train_env_vars.{ENV_MAX_WEIGHT}", allow_zero=False)
