"""Pure-CPU config validation and RunSpec tests for REINFORCE-K (arXiv:2612.27713)."""

import copy
from pathlib import Path

import pytest
import tomllib

from open_instruct.miles.configuration import reinforce_k as rk_config
from open_instruct.miles.configuration import run_spec
from open_instruct.miles.errors import InputError

REPO_ROOT = Path(__file__).resolve().parents[2]
TINY_NODE_TOML = REPO_ROOT / "configs" / "miles" / "examples" / "tiny" / "node.toml"
ASYNC_EXAMPLE_TOMLS = (
    TINY_NODE_TOML,
    REPO_ROOT / "configs" / "miles" / "examples" / "tiny" / "three-node.toml",
    REPO_ROOT / "configs" / "miles" / "examples" / "small" / "two-node-mech.toml",
    REPO_ROOT / "configs" / "miles" / "examples" / "small" / "four-node.toml",
    REPO_ROOT / "configs" / "miles" / "examples" / "small" / "eight-node.toml",
)


def _load_tiny_node_doc():
    with TINY_NODE_TOML.open("rb") as f:
        return tomllib.load(f)


@pytest.mark.parametrize("path", ASYNC_EXAMPLE_TOMLS, ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_async_olmo35_examples_compile_with_reinforce_k(path):
    cfg = run_spec.RunSpec.load(path).compile()
    cfg.validate()
    miles = cfg.resolved_miles()
    assert miles["loss_type"] == "custom_loss"
    assert miles["custom_loss_function_path"] == rk_config.LOSS_FUNCTION_PATH
    assert miles["use_tis"] is False
    assert miles["use_rollout_logprobs"] is False
    assert miles["train_env_vars"][rk_config.ENV_BETA] == "1e-3"
    argv = cfg.arguments()
    assert "--loss-type" in argv
    assert "custom_loss" in argv
    assert "--custom-loss-function-path" in argv
    assert rk_config.LOSS_FUNCTION_PATH in argv
    assert "--use-tis" not in argv


def test_omitting_reinforce_k_restores_tis_default():
    """Removing the REINFORCE-K custom loss from an async starter restores library-default TIS."""
    doc = _load_tiny_node_doc()
    doc["miles"].pop("loss_type", None)
    doc["miles"].pop("custom_loss_function_path", None)
    doc["miles"]["train_env_vars"].pop(rk_config.ENV_BETA, None)
    spec = run_spec.RunSpec.from_dict(doc)
    cfg = spec.compile()
    miles = cfg.resolved_miles()
    assert miles["loss_type"] == "policy_loss"
    assert miles["use_tis"] is True
    assert miles["use_rollout_logprobs"] is False


def test_reinforce_k_config_rejects_incompatible_options():
    base = _load_tiny_node_doc()
    base["miles"]["loss_type"] = "custom_loss"
    base["miles"]["custom_loss_function_path"] = rk_config.LOSS_FUNCTION_PATH

    with_tis = copy.deepcopy(base)
    with_tis["miles"]["use_tis"] = True
    with pytest.raises(InputError, match="use_tis"):
        run_spec.RunSpec.from_dict(with_tis).compile().validate()

    with_rollout_lp = copy.deepcopy(base)
    with_rollout_lp["miles"]["use_rollout_logprobs"] = True
    with pytest.raises(InputError, match="use_rollout_logprobs"):
        run_spec.RunSpec.from_dict(with_rollout_lp).compile().validate()

    with_bad_beta = copy.deepcopy(base)
    with_bad_beta["miles"]["train_env_vars"][rk_config.ENV_BETA] = "-1"
    with pytest.raises(InputError, match=rk_config.ENV_BETA):
        run_spec.RunSpec.from_dict(with_bad_beta).compile().validate()

    with_bad_max_log = copy.deepcopy(base)
    with_bad_max_log["miles"]["train_env_vars"][rk_config.ENV_MAX_LOG_RATIO] = "0"
    with pytest.raises(InputError, match=rk_config.ENV_MAX_LOG_RATIO):
        run_spec.RunSpec.from_dict(with_bad_max_log).compile().validate()

    with_huge_max_log = copy.deepcopy(base)
    with_huge_max_log["miles"]["train_env_vars"][rk_config.ENV_MAX_LOG_RATIO] = "41"
    with pytest.raises(InputError, match=rk_config.ENV_MAX_LOG_RATIO):
        run_spec.RunSpec.from_dict(with_huge_max_log).compile().validate()

    with_boundary_max_log = copy.deepcopy(base)
    with_boundary_max_log["miles"]["train_env_vars"][rk_config.ENV_MAX_LOG_RATIO] = "40"
    run_spec.RunSpec.from_dict(with_boundary_max_log).compile().validate()

    with_bad_max_weight = copy.deepcopy(base)
    with_bad_max_weight["miles"]["train_env_vars"][rk_config.ENV_MAX_WEIGHT] = "nan"
    with pytest.raises(InputError, match=rk_config.ENV_MAX_WEIGHT):
        run_spec.RunSpec.from_dict(with_bad_max_weight).compile().validate()

    with_async_tis = copy.deepcopy(base)
    with_async_tis["async"]["off_policy_correction"] = "tis"
    with pytest.raises(InputError, match="off_policy_correction"):
        run_spec.RunSpec.from_dict(with_async_tis).compile()
