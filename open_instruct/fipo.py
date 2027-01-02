"""Future-KL Influenced Policy Optimization (https://arxiv.org/abs/2603.19835)."""

import math
from dataclasses import dataclass
from typing import Any, Literal

import torch

FIPOKLMode = Literal["k1", "k2", "k3"]
VALID_FIPO_KL_MODES: tuple[str, ...] = ("k1", "k2", "k3")
FIPO_LOSS_STAT_KEYS: tuple[str, ...] = (
    "fipo/future_kl_avg",
    "fipo/influence_weight_avg",
    "fipo/clipfrac_avg",
    "fipo/safety_keep_ratio",
    "fipo/participating_frac",
    "fipo/dual_clipfrac_avg",
)


def _check_finite(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")


def gamma_from_half_life(half_life: float) -> float:
    """Convert a half-life in tokens to a per-token discount."""
    _check_finite("half_life", half_life)
    if half_life <= 0:
        raise ValueError("half_life must be positive")
    return 2.0 ** (-1.0 / float(half_life))


def _validate_scan_params(gamma: float, chunk_size: int) -> None:
    _check_finite("gamma", gamma)
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")


def validate_fipo_params(
    gamma: float,
    alpha: float,
    kl_mode: FIPOKLMode,
    clip_low: float | None,
    clip_high: float | None,
    max_future_kl: float,
    dual_clip: float | None,
    safety_threshold: float | None,
    safety_min_weight: float,
    chunk_size: int,
) -> None:
    _validate_scan_params(gamma, chunk_size)
    _check_finite("alpha", alpha)
    _check_finite("max_future_kl", max_future_kl)
    _check_finite("safety_min_weight", safety_min_weight)
    for name, value in (
        ("clip_low", clip_low),
        ("clip_high", clip_high),
        ("dual_clip", dual_clip),
        ("safety_threshold", safety_threshold),
    ):
        if value is not None:
            _check_finite(name, value)

    if alpha < 0:
        raise ValueError("alpha must be non-negative")
    if kl_mode not in VALID_FIPO_KL_MODES:
        raise ValueError(f"kl_mode must be one of {VALID_FIPO_KL_MODES}")
    if clip_low is not None and clip_low < 0:
        raise ValueError("clip_low must be non-negative")
    if clip_high is not None and clip_high <= 0:
        raise ValueError("clip_high must be positive")
    if clip_low is not None and clip_high is not None and clip_low > clip_high:
        raise ValueError("clip_low must be <= clip_high")
    if max_future_kl <= 0:
        raise ValueError("max_future_kl must be positive")
    if dual_clip is not None and dual_clip <= 1:
        raise ValueError("dual_clip must be greater than 1")
    if safety_threshold is not None and safety_threshold <= 0:
        raise ValueError("safety_threshold must be positive")
    if not 0 <= safety_min_weight <= 1:
        raise ValueError("safety_min_weight must be in [0, 1]")


@dataclass
class FIPOConfig:
    gamma: float = 0.95
    alpha: float = 1.0
    kl_mode: FIPOKLMode = "k1"
    clip_low: float | None = 1.0
    clip_high: float | None = 1.2
    max_future_kl: float = 20.0
    dual_clip: float | None = 3.0
    safety_threshold: float | None = 2.0
    safety_min_weight: float = 0.8
    chunk_size: int = 128

    def __post_init__(self) -> None:
        validate_fipo_params(**vars(self))

    @classmethod
    def from_grpo_config(cls, config: Any) -> "FIPOConfig":
        return cls(
            gamma=config.fipo_gamma,
            alpha=config.fipo_alpha,
            kl_mode=config.fipo_kl_mode,
            clip_low=config.fipo_clip_low,
            clip_high=config.fipo_clip_high,
            max_future_kl=config.fipo_max_future_kl,
            dual_clip=config.fipo_dual_clip,
            safety_threshold=config.fipo_safety_threshold,
            safety_min_weight=config.fipo_safety_min_weight,
            chunk_size=config.fipo_chunk_size,
        )


def compute_policy_ratio(log_ratio: torch.Tensor) -> torch.Tensor:
    """Bound the exponent before exp backward can multiply an infinite ratio by a zero PPO gradient."""
    if log_ratio.dtype == torch.float16:
        log_ratio = log_ratio.float()
    # Leave room to square the ratio in val/ratio_var. Round down so the
    # exponential cannot round above sqrt(finfo.max) in the working dtype.
    ceiling = math.floor(0.5 * math.log(torch.finfo(log_ratio.dtype).max))
    return torch.exp(log_ratio.clamp_max(ceiling))


def compute_per_token_kl(log_ratio: torch.Tensor, kl_mode: FIPOKLMode = "k1") -> torch.Tensor:
    """Estimate the shift from the old policy given masked, clamped new minus old log probabilities."""
    if kl_mode == "k1":
        return log_ratio
    if kl_mode == "k2":
        return 0.5 * log_ratio * log_ratio
    if kl_mode == "k3":
        return torch.expm1(-log_ratio) + log_ratio
    raise ValueError(f"Invalid kl_mode: {kl_mode}")


def _check_shapes(reference: torch.Tensor, **others: torch.Tensor | None) -> None:
    if reference.ndim != 2:
        raise ValueError(f"Expected a 2D (batch, sequence) tensor, got {reference.shape}")
    for name, tensor in others.items():
        if tensor is not None and tensor.shape != reference.shape:
            raise ValueError(f"{name} must have shape {reference.shape}, got {tensor.shape}")


def compute_discounted_future_kl(
    token_kl: torch.Tensor,
    response_mask: torch.Tensor,
    gamma: float,
    participation_mask: torch.Tensor | None = None,
    doc_ids: torch.Tensor | None = None,
    chunk_size: int = 128,
) -> torch.Tensor:
    """Compute inclusive discounted suffix sums within contiguous documents.

    Each chunk uses a triangular matrix for its local sum and adds the discounted
    suffix at its right boundary. Masked tokens advance the discount without
    contributing to the sum. Work is O(batch * sequence length * chunk size).
    """
    _check_shapes(token_kl, response_mask=response_mask, participation_mask=participation_mask, doc_ids=doc_ids)
    _validate_scan_params(gamma, chunk_size)
    compute_dtype = torch.float64 if token_kl.dtype == torch.float64 else torch.float32
    if token_kl.numel() == 0:
        return torch.empty_like(token_kl, dtype=compute_dtype)

    with torch.autocast(device_type=token_kl.device.type, enabled=False):
        active = response_mask > 0
        contrib_mask = active if participation_mask is None else active & (participation_mask > 0)
        delta = torch.where(contrib_mask, token_kl.to(compute_dtype), 0.0)
        if gamma == 0.0:
            return torch.where(active, delta, 0.0)

        batch_size, seq_len = delta.shape
        block_len = min(chunk_size, seq_len)
        positions = torch.arange(block_len, dtype=compute_dtype, device=delta.device)
        distances = positions.unsqueeze(0) - positions.unsqueeze(1)
        # Take the log before casting to the scan dtype to preserve discounts close to one.
        log_gamma = math.log(gamma)
        decay = torch.exp(log_gamma * distances.clamp_min(0)).triu()
        # With tiny per-token decay, rounding the carry at every chunk can erase
        # the entire discount (e.g. gamma=1-1e-8 and chunk_size=1 in fp32).
        tail_positions = block_len - positions
        if 0 < 1 - gamma < torch.finfo(compute_dtype).eps:
            tail_positions = tail_positions.double()
        tail_pow = torch.exp(log_gamma * tail_positions)

        seg_ids = None
        single_segment: list[bool] = []
        if doc_ids is not None:
            is_new_seg = torch.zeros_like(doc_ids, dtype=torch.bool)
            is_new_seg[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
            seg_ids = is_new_seg.cumsum(dim=1)
            # IDs are monotone, so comparing endpoints suffices. Transfer all flags
            # together to avoid a device synchronization inside every iteration.
            ends = torch.arange(seq_len - 1, -1, -block_len, device=delta.device)
            starts = (ends + 1 - block_len).clamp_min(0)
            single_segment = (seg_ids[:, starts] == seg_ids[:, ends]).all(dim=0).tolist()

        future_kl = torch.empty_like(delta)
        carry = delta.new_zeros(batch_size)
        next_seg = None
        for i, end in enumerate(range(seq_len, 0, -block_len)):
            start = max(0, end - block_len)
            width = end - start
            block = delta[:, start:end]
            block_seg = seg_ids[:, start:end] if seg_ids is not None else None
            kernel = decay[:width, :width]
            if block_seg is None or single_segment[i]:
                local = torch.matmul(block, kernel.transpose(0, 1))
            else:
                same_seg = (block_seg.unsqueeze(2) == block_seg.unsqueeze(1)).to(compute_dtype)
                local = torch.bmm(kernel.unsqueeze(0) * same_seg, block.unsqueeze(-1)).squeeze(-1)

            suffix = carry.unsqueeze(1)
            if block_seg is not None:
                if next_seg is not None:
                    suffix = suffix * (block_seg == next_seg.unsqueeze(1)).to(compute_dtype)
                next_seg = block_seg[:, 0]
            # The partial leftmost chunk has distances width, ..., 1 to the carry.
            chunk = local + suffix * tail_pow[-width:]
            future_kl[:, start:end] = chunk
            carry = chunk[:, 0]

        return torch.where(active, future_kl, 0.0)


@torch.no_grad()
def compute_fipo_influence(
    new_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    ratio: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    config: FIPOConfig,
    doc_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return detached policy weights and per-token diagnostics for masked reduction."""
    _check_shapes(
        new_logprobs,
        old_logprobs=old_logprobs,
        ratio=ratio,
        advantages=advantages,
        response_mask=response_mask,
        doc_ids=doc_ids,
    )
    validate_fipo_params(**vars(config))
    compute_dtype = torch.float64 if new_logprobs.dtype == torch.float64 else torch.float32
    out_dtype = new_logprobs.dtype if new_logprobs.is_floating_point() else torch.float32
    with torch.autocast(device_type=new_logprobs.device.type, enabled=False):
        active = response_mask > 0
        safe_new = torch.where(active, new_logprobs.to(compute_dtype), 0.0)
        safe_old = torch.where(active, old_logprobs.to(compute_dtype), 0.0)
        safe_ratio = torch.where(active, ratio.to(compute_dtype), 1.0)
        safe_adv = torch.where(active, advantages.to(compute_dtype), 0.0)
        log_ratio = (safe_new - safe_old).clamp(-20.0, 20.0)
        token_kl = compute_per_token_kl(log_ratio, config.kl_mode)
        participating = active & (safe_ratio <= config.dual_clip) if config.dual_clip is not None else active
        future_kl = compute_discounted_future_kl(
            token_kl,
            active,
            config.gamma,
            participation_mask=participating,
            doc_ids=doc_ids,
            chunk_size=config.chunk_size,
        )

        compute_max = torch.finfo(compute_dtype).max
        target_max = min(compute_max, torch.finfo(out_dtype).max)
        safe_log_max = 0.5 * math.log(target_max)
        # An oversized finite scalar casts to inf in fp32, making even a zero shift NaN.
        scale_input = future_kl.double() if config.alpha > compute_max else future_kl
        scaled_future_kl = (config.alpha * scale_input).to(compute_dtype)
        clamped_log_weight = scaled_future_kl.clamp(
            min=-min(config.max_future_kl, compute_max), max=min(config.max_future_kl, safe_log_max)
        )
        raw_weight = torch.exp(clamped_log_weight)
        # The lower bound can raise a safe exponential above the output dtype's range.
        lower = min(config.clip_low, target_max) if config.clip_low is not None else None
        upper = min(config.clip_high, target_max) if config.clip_high is not None else None
        weight = raw_weight.clamp(min=lower, max=upper) if lower is not None or upper is not None else raw_weight
        clipped = active & (weight != raw_weight)

        safety_triggered = torch.zeros_like(active)
        if config.safety_threshold is not None:
            safety_triggered = active & (safe_adv < 0) & (safe_ratio > config.safety_threshold)
            weight = torch.where(safety_triggered, weight.clamp(min=config.safety_min_weight, max=1.0), weight)

        weight_compute = torch.where(active, weight, 1.0)
        diagnostics = {
            "fipo/future_kl_avg": future_kl.detach(),
            "fipo/influence_weight_avg": weight_compute.detach(),
            "fipo/clipfrac_avg": clipped.to(compute_dtype).detach(),
            "fipo/safety_keep_ratio": (~safety_triggered).to(compute_dtype).detach(),
            "fipo/participating_frac": participating.to(compute_dtype).detach(),
        }
        return weight_compute.to(out_dtype).detach(), diagnostics
