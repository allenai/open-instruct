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

Hyperparameters are read from the trainer process environment (forwarded via
``miles.train_env_vars`` or ``launch.env``):

* ``OI_MILES_REINFORCE_K_BETA`` (default ``1e-3``): reverse-KL coefficient.
* ``OI_MILES_REINFORCE_K_MAX_LOG_RATIO`` (default ``20.0``): fp32 overflow guard
  applied only to ``exp(log_w)`` (matching MILES's ``_LOG_RATIO_EXP_CLAMP``).
* ``OI_MILES_REINFORCE_K_MAX_WEIGHT`` (unset by default): optional upper cap on
  the IS weight for ablations; unset leaves IS strictly unclipped per the paper.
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
        beta=settings.beta,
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
        importance_ratio = None
        if getattr(args, "use_unbiased_kl", False):
            raw_ratio = torch.where(
                active_tokens,
                (log_probs.float() - rollout_log_probs.float()).clamp(
                    min=-settings.max_log_ratio, max=settings.max_log_ratio
                ),
                log_probs.new_zeros((), dtype=torch.float32),
            )
            importance_ratio = torch.exp(raw_ratio)
        ref_kl = compute_approx_kl(
            log_probs, reference_log_probs, kl_loss_type=args.kl_loss_type, importance_ratio=importance_ratio
        )
        ref_kl = torch.where(
            active_tokens, torch.nan_to_num(ref_kl, nan=0.0, posinf=0.0, neginf=0.0), ref_kl.new_zeros(())
        )
        kl_loss = sum_of_sample_mean(ref_kl)
        if args.kl_loss_coef != 0:
            loss = loss + args.kl_loss_coef * kl_loss

    # Keep autograd connected on empty local shards (matches policy_loss_function).
    if log_probs.numel() == 0:
        loss = loss + 0 * logits.sum(dtype=torch.float32)

    with torch.no_grad():
        train_scored = log_probs.detach()
        abs_diff = diag["abs_diff"]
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
            "rk_penalty_loss": sum_of_sample_mean(diag["beta_scaled_rk_kl"]).clone().detach(),
            "entropy_loss": entropy_loss.clone().detach(),
            "rk_weight_mean": sum_of_sample_mean(diag["rk_weight_mean"]).clone().detach(),
            "rk_weight_sq_mean": sum_of_sample_mean(diag["rk_weight_sq_mean"]).clone().detach(),
            "rk_weight_abs_dev": sum_of_sample_mean(diag["rk_weight_abs_dev"]).clone().detach(),
            "rk_weight_frac_gt_2": sum_of_sample_mean(diag["rk_weight_frac_gt_2"]).clone().detach(),
            "rk_weight_frac_gt_5": sum_of_sample_mean(diag["rk_weight_frac_gt_5"]).clone().detach(),
            "rk_weight_frac_gt_20": sum_of_sample_mean(diag["rk_weight_frac_gt_20"]).clone().detach(),
            "rk_weight_frac_lt_0p5": sum_of_sample_mean(diag["rk_weight_frac_lt_0p5"]).clone().detach(),
            "rk_log_w_clamped_frac": sum_of_sample_mean(diag["rk_log_w_clamped_frac"]).clone().detach(),
            "rk_invalid_frac": sum_of_sample_mean(diag["rk_invalid_frac"]).clone().detach(),
            "rk_approx_kl": sum_of_sample_mean(diag["rk_approx_kl"]).clone().detach(),
            "rk_bernoulli_kl": sum_of_sample_mean(diag["rk_bernoulli_kl"]).clone().detach(),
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
