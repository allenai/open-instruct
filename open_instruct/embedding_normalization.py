"""One-time normalization of an untied input embedding at SFT initialization."""

import hashlib

import torch


def tensor_sha256(weight: torch.Tensor) -> str:
    return hashlib.sha256(weight.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


@torch.no_grad()
def normalize_input_rows(weight: torch.Tensor, vocab_limit: int) -> list[int]:
    """Normalize nonzero rows in fp32, preserving zero rows outside the tokenizer."""
    rows = weight.float()
    if not bool(torch.isfinite(rows).all()):
        raise ValueError("Input embeddings contain non-finite values")
    scale = rows.abs().amax(dim=1, keepdim=True)
    zero = scale.eq(0)
    if bool(zero[:vocab_limit].any()):
        raise ValueError("A tokenizer-reachable input embedding has zero norm")
    # Scale first to keep the L2 reduction from underflowing on very small rows.
    scaled = rows / scale.clamp_min(torch.finfo(rows.dtype).tiny)
    norm = scaled.norm(dim=1, keepdim=True)
    normalized = (scaled / norm.masked_fill(zero, 1)).to(weight.dtype)
    error = (normalized.float().norm(dim=1, keepdim=True) - 1).abs()
    if not bool(torch.isfinite(error).all()) or bool((error.masked_fill(zero, 0) > 0.0042).any()):
        raise ValueError("Input embedding norms exceed the rounding tolerance")
    weight.copy_(normalized)
    return zero.squeeze(1).nonzero().flatten().tolist()


def parse_seed_rows(specs: list[str]) -> list[tuple[int, tuple[int, ...]]]:
    """Parse `target:source,source,...` specs into (target id, source ids) pairs."""
    rows = []
    for spec in specs:
        target, _, sources = spec.partition(":")
        source_ids = tuple(int(s) for s in sources.split(",") if s)
        if not source_ids:
            raise ValueError(f"Seed row spec {spec!r} names no source rows")
        rows.append((int(target), source_ids))
    if len({target for target, _ in rows}) != len(rows):
        raise ValueError(f"Seed row specs repeat a target: {specs}")
    if {target for target, _ in rows} & {s for _, sources in rows for s in sources}:
        raise ValueError(f"A seed row target is also a source: {specs}")
    return rows


@torch.no_grad()
def seeded_row_values(weight: torch.Tensor, rows: list[tuple[int, tuple[int, ...]]]) -> dict[int, torch.Tensor]:
    """Check each target row is exactly zero and its sources finite and nonzero; return the seeded values.

    Each value is the fp32 mean of the source rows cast once to the weight's dtype, as
    `model_utils.seed_embedding_rows` writes it.
    """
    values = {}
    for target, sources in rows:
        if bool(weight[target].ne(0).any()):
            raise ValueError(f"Seed target row {target} is not exactly zero")
        source_rows = weight[list(sources)].float()
        if not bool(torch.isfinite(source_rows).all()):
            raise ValueError(f"Seed source rows {list(sources)} for {target} contain non-finite values")
        if bool(source_rows.abs().amax(dim=1).eq(0).any()):
            raise ValueError(f"A seed source row for {target} is zero: {list(sources)}")
        values[target] = source_rows.mean(dim=0).to(weight.dtype)
    return values


@torch.no_grad()
def seed_reference_rows(weight: torch.Tensor, rows: list[tuple[int, tuple[int, ...]]]) -> None:
    """Seed rows of an unsharded weight in place, with the same checks as training."""
    for target, value in seeded_row_values(weight, rows).items():
        weight[target] = value
