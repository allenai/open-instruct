"""REINFORCE-K custom loss for MILES (arXiv:2612.27713).

Selected with::

    loss_type = "custom_loss"
    custom_loss_function_path = "open_instruct.miles.losses.reinforce_k.policy_loss"

REINFORCE-K keeps unclipped token-level importance sampling against the rollout
engine's recorded log-probabilities ``mu`` and adds a sampled-token reverse-KL
penalty ``(beta / 2) * (log(pi_theta / mu))^2``::

    L(theta) = -A * exp(log_p - log_q) + beta * 0.5 * (log_p - log_q)^2

The per-token reward gradient ``-A * w * grad(log pi_theta)`` is unbiased at any
rollout-learner mismatch while the quadratic log-ratio penalty pulls the learner
toward the rollout distribution and bounds the variance of the IS weights.

Hyperparameters are read from the trainer process environment (prefer
``miles.train_env_vars`` so CPU preflight validates them before launch;
``launch.env`` is also read at runtime):

* ``OI_MILES_REINFORCE_K_BETA`` (default ``1e-3``): reverse-KL coefficient.
* ``OI_MILES_REINFORCE_K_MAX_LOG_RATIO`` (default ``20.0``, max ``40.0``): fp32
  overflow guard applied only to ``exp(log_w)`` (matching MILES's
  ``_LOG_RATIO_EXP_CLAMP``).
* ``OI_MILES_REINFORCE_K_MAX_WEIGHT`` (unset by default): optional upper cap on
  the detached importance weight for TIS-style truncation ablations; unset
  leaves IS strictly unclipped per the paper.
"""

from collections.abc import Callable
from typing import Any

import torch
from miles.backends.training_utils.data.context_parallel import get_local_response_loss_masks
from miles.backends.training_utils.data.sampling_mask import get_rollout_sampling_masks
from miles.backends.training_utils.loss.hub.logit_processors import get_log_probs_and_entropy
from miles.backends.training_utils.loss.hub.math_utils import compute_approx_kl

from open_instruct.miles.losses import reinforce_k_math


def policy_loss(
    args: Any, batch: dict[str, Any], logits: torch.Tensor, sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor]
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """MILES ``LossFunction`` implementing REINFORCE-K."""
    if batch.get("rollout_log_probs") is None:
        raise ValueError("REINFORCE-K requires rollout_log_probs in the training batch")

    settings = reinforce_k_math.Settings.from_environment()
    advantages = torch.cat([adv.detach() for adv in batch["advantages"]], dim=0)
    rollout_log_probs = torch.cat([lp.detach() for lp in batch["rollout_log_probs"]], dim=0)
    reference_log_probs = (
        torch.cat([lp.detach() for lp in batch["ref_log_probs"]], dim=0)
        if batch.get("ref_log_probs") is not None
        else None
    )

    response_lengths = batch["response_lengths"]
    total_lengths = batch["total_lengths"]
    max_seq_lens = batch.get("max_seq_lens")
    calculate_entropy = args.entropy_coef != 0 or getattr(args, "observe_training_entropy", False)
    rollout_sampling_mask = (
        get_rollout_sampling_masks(batch) if getattr(args, "use_sampling_support_replay", False) else None
    )

    log_probs_and_entropy = get_log_probs_and_entropy(
        logits,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        with_entropy=calculate_entropy,
        entropy_requires_grad=args.entropy_coef != 0,
        max_seq_lens=max_seq_lens,
        rollout_sampling_mask=rollout_sampling_mask,
    )
    log_probs = torch.cat(log_probs_and_entropy["log_probs"], dim=0)

    local_loss_masks = torch.cat(
        get_local_response_loss_masks(
            total_lengths, response_lengths, batch["loss_masks"], args.qkv_format, max_seq_lens
        ),
        dim=0,
    ).to(device=log_probs.device)
    active_tokens = local_loss_masks.bool()

    pg_per_token, rk_kl_per_token, diag = reinforce_k_math.reinforce_k_token_terms(
        log_probs,
        rollout_log_probs,
        advantages,
        active_tokens,
        max_log_ratio=settings.max_log_ratio,
        max_weight=settings.max_weight,
    )

    pg_loss = sum_of_sample_mean(pg_per_token)
    rk_kl_loss = sum_of_sample_mean(rk_kl_per_token)
    loss = pg_loss + settings.beta * rk_kl_loss

    entropy_loss = pg_loss.new_zeros(())
    if calculate_entropy:
        entropy = torch.cat(log_probs_and_entropy["entropy"], dim=0)
        entropy_loss = sum_of_sample_mean(entropy)
        if args.entropy_coef != 0:
            loss = loss - args.entropy_coef * entropy_loss
        else:
            entropy_loss = entropy_loss.detach()

    kl_loss = None
    if getattr(args, "use_kl_loss", False):
        if reference_log_probs is None:
            raise ValueError("ref_log_probs must be provided when use_kl_loss is set")
        # Sanitize masked and non-finite inputs *before* compute_approx_kl and bound
        # reference-vs-policy log-ratios so exponential KL estimators (e.g. k3) cannot
        # overflow fp32 or produce 0 * inf = NaN gradients during backward.
        lp_f32 = log_probs.float()
        ref_f32 = reference_log_probs.float()
        kl_valid = active_tokens & torch.isfinite(lp_f32) & torch.isfinite(ref_f32)
        zeros = lp_f32.new_zeros(())
        safe_lp = torch.where(kl_valid, lp_f32, zeros)
        safe_ref = torch.where(kl_valid, ref_f32, zeros)
        clamped_ref = safe_lp.detach() + (safe_ref - safe_lp.detach()).clamp(
            min=-settings.max_log_ratio, max=settings.max_log_ratio
        )
        importance_ratio = None
        if getattr(args, "use_unbiased_kl", False):
            # Anchor unbiased KL importance weighting to the rollout policy mu.
            rollout_f32 = rollout_log_probs.float()
            ratio_valid = kl_valid & torch.isfinite(rollout_f32)
            raw_ratio = torch.where(
                ratio_valid,
                (safe_lp - torch.where(ratio_valid, rollout_f32, zeros)).clamp(
                    min=-settings.max_log_ratio, max=settings.max_log_ratio
                ),
                zeros,
            )
            importance_ratio = torch.where(ratio_valid, torch.exp(raw_ratio), zeros)
        ref_kl = compute_approx_kl(
            safe_lp, clamped_ref, kl_loss_type=args.kl_loss_type, importance_ratio=importance_ratio
        )
        ref_kl = torch.where(kl_valid, ref_kl, zeros)
        kl_loss = sum_of_sample_mean(ref_kl)
        if args.kl_loss_coef != 0:
            loss = loss + args.kl_loss_coef * kl_loss

    # Keep autograd connected on empty local shards (matches policy_loss_function).
    if log_probs.numel() == 0:
        loss = loss + 0 * logits.sum(dtype=torch.float32)

    with torch.no_grad():
        train_scored = log_probs.detach()
        abs_diff = diag["_abs_diff"]
        train_rollout_logprob_abs_diff = sum_of_sample_mean(abs_diff)
        train_rollout_logprob_abs_diff_max = abs_diff.amax() if abs_diff.numel() else abs_diff.new_zeros(())
        rollout_train_kl = compute_approx_kl(rollout_log_probs, train_scored, kl_loss_type="low_var_kl")
        rollout_train_kl = torch.where(
            active_tokens,
            torch.nan_to_num(rollout_train_kl, nan=0.0, posinf=0.0, neginf=0.0),
            rollout_train_kl.new_zeros(()),
        )
        train_rollout_kl = sum_of_sample_mean(rollout_train_kl)

        reported: dict[str, torch.Tensor] = {
            "loss": loss.clone().detach(),
            "pg_loss": pg_loss.clone().detach(),
            "rk_kl_loss": rk_kl_loss.clone().detach(),
            "rk_penalty_loss": (settings.beta * rk_kl_loss).clone().detach(),
            "entropy_loss": entropy_loss.clone().detach(),
            **{
                key: sum_of_sample_mean(value).clone().detach()
                for key, value in diag.items()
                if not key.startswith("_")
            },
            "train_rollout_kl": train_rollout_kl.clone().detach(),
            "train_rollout_logprob_abs_diff": train_rollout_logprob_abs_diff.clone().detach(),
            "train_rollout_logprob_abs_diff_max": train_rollout_logprob_abs_diff_max.clone().detach(),
            "train_rollout_logprob_abs_diff_frac_gt_0p5": sum_of_sample_mean((abs_diff > 0.5).to(abs_diff.dtype))
            .clone()
            .detach(),
            "train_rollout_logprob_abs_diff_frac_gt_1p0": sum_of_sample_mean((abs_diff > 1.0).to(abs_diff.dtype))
            .clone()
            .detach(),
        }
        if kl_loss is not None:
            reported["kl_loss"] = kl_loss.clone().detach()

    return loss, reported
