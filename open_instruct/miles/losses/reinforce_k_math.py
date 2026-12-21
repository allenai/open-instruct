"""Pure-PyTorch math helpers for REINFORCE-K (arXiv:2612.27713).

Separated from ``open_instruct.miles.losses.reinforce_k`` so unit tests can
verify exact forward values, backward gradients, and edge-case numerics on CPU
without requiring the MILES runtime package.
"""

import dataclasses
import math
import os

import torch

from open_instruct.miles.configuration import reinforce_k as rk_config

_LN2 = math.log(2.0)


@dataclasses.dataclass(frozen=True)
class Settings:
    beta: float = rk_config.DEFAULT_BETA
    max_log_ratio: float = rk_config.DEFAULT_MAX_LOG_RATIO
    max_weight: float | None = None

    @classmethod
    def from_environment(cls, environment: dict[str, str] | None = None) -> "Settings":
        env = os.environ if environment is None else environment
        beta_raw = env.get(rk_config.ENV_BETA, str(rk_config.DEFAULT_BETA))
        max_log_raw = env.get(rk_config.ENV_MAX_LOG_RATIO, str(rk_config.DEFAULT_MAX_LOG_RATIO))
        max_weight_raw = env.get(rk_config.ENV_MAX_WEIGHT, "").strip()

        beta = float(beta_raw)
        max_log_ratio = float(max_log_raw)
        max_weight = float(max_weight_raw) if max_weight_raw else None

        if not (math.isfinite(beta) and beta >= 0.0):
            raise ValueError(f"{rk_config.ENV_BETA} must be finite and >= 0; got {beta_raw!r}")
        if not (math.isfinite(max_log_ratio) and 0.0 < max_log_ratio <= rk_config.MAX_SAFE_LOG_RATIO):
            raise ValueError(
                f"{rk_config.ENV_MAX_LOG_RATIO} must be finite in (0, {rk_config.MAX_SAFE_LOG_RATIO:g}]; "
                f"got {max_log_raw!r}"
            )
        if max_weight is not None and not (math.isfinite(max_weight) and max_weight > 0.0):
            raise ValueError(f"{rk_config.ENV_MAX_WEIGHT} must be finite and > 0; got {max_weight_raw!r}")
        return cls(beta=beta, max_log_ratio=max_log_ratio, max_weight=max_weight)


def _log1mexp(log_p: torch.Tensor) -> torch.Tensor:
    """Numerically stable ``log(1 - exp(x))`` for ``x < 0``."""
    x = log_p.clamp(max=-1e-7)
    return torch.where(x < -_LN2, torch.log1p(-x.exp()), torch.log(-torch.expm1(x)))


def bernoulli_rollout_kl(rollout_log_probs: torch.Tensor, train_log_probs: torch.Tensor) -> torch.Tensor:
    """Paper Appendix C Bernoulli lower bound ``d_Bern(mu, pi)`` on ``KL(mu || pi)``."""
    log_q = rollout_log_probs.float().clamp(max=-1e-7)
    log_p = train_log_probs.float().clamp(max=-1e-7)
    q = log_q.exp()
    log_1m_q = _log1mexp(log_q)
    log_1m_p = _log1mexp(log_p)
    kl = q * (log_q - log_p) + (1.0 - q) * (log_1m_q - log_1m_p)
    return kl.clamp_min(0.0)


def reinforce_k_token_terms(
    log_probs: torch.Tensor,
    rollout_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    active_tokens: torch.Tensor,
    *,
    max_log_ratio: float = rk_config.DEFAULT_MAX_LOG_RATIO,
    max_weight: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Compute per-token REINFORCE-K PG loss, reverse-KL penalty, and detached diagnostics.

    Sanitizes non-active and non-finite positions *before* exponentiation or
    squaring so backward passes never encounter ``0 * inf = NaN``.
    """
    active = active_tokens.bool()
    raw_log_w = log_probs.float() - rollout_log_probs.detach().float()
    adv_float = advantages.detach().float()
    valid = active & torch.isfinite(raw_log_w) & torch.isfinite(adv_float)

    zeros = raw_log_w.new_zeros(())
    safe_log_w = torch.where(valid, raw_log_w, zeros)
    safe_adv = torch.where(valid, adv_float, zeros)

    clamped_log_w = safe_log_w.clamp(min=-max_log_ratio, max=max_log_ratio)
    weights = torch.where(valid, clamped_log_w.exp(), zeros)

    if max_weight is not None:
        # TIS-style truncated surrogate: preserves exact scalar value -A * min(w, max_weight)
        # and gives capped policy gradient -A * min(w, max_weight) * grad(log_p) above the cap.
        capped_w = weights.detach().clamp(max=max_weight)
        effective_weights = capped_w * safe_log_w + (capped_w - capped_w * safe_log_w).detach()
    else:
        effective_weights = weights

    pg_per_token = -safe_adv * effective_weights
    rk_kl_per_token = 0.5 * safe_log_w.square()

    with torch.no_grad():
        log_w_det = safe_log_w.detach()
        w_det = effective_weights.detach()
        unclipped_w_det = weights.detach()
        abs_diff = log_w_det.abs()
        diagnostics = {
            "rk_weight_mean": torch.where(valid, w_det, zeros),
            "rk_weight_sq_mean": torch.where(valid, w_det.square(), zeros),
            "rk_weight_abs_dev": torch.where(valid, (w_det - 1.0).abs(), zeros),
            "rk_weight_frac_gt_2": (valid & (unclipped_w_det > 2.0)).float(),
            "rk_weight_frac_gt_5": (valid & (unclipped_w_det > 5.0)).float(),
            "rk_weight_frac_gt_20": (valid & (unclipped_w_det > 20.0)).float(),
            "rk_weight_frac_lt_0p5": (valid & (unclipped_w_det < 0.5)).float(),
            "rk_log_w_clamped_frac": (valid & (log_w_det.abs() > max_log_ratio)).float(),
            "rk_invalid_frac": (active & ~valid).float(),
            "rk_approx_kl": torch.where(valid, -log_w_det, zeros),
            "rk_bernoulli_kl": torch.where(
                valid, bernoulli_rollout_kl(rollout_log_probs.detach(), log_probs.detach()), zeros
            ),
            "_abs_diff": abs_diff,
            "_valid": valid,
        }
    return pg_per_token, rk_kl_per_token, diagnostics
