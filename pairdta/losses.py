"""Pointwise, ranking, delta and consistency losses for PairDTA."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class PairLossWeights:
    """PairDTA pair-objective weights."""

    rank: float = 1.0
    delta: float = 0.5
    consistency: float = 0.25


def normalized_weighted_mean(
    values: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Average per-row losses while preserving the unweighted default."""

    flat = values.float().reshape(-1)
    if sample_weight is None:
        return flat.mean()
    weight = sample_weight.float().reshape(-1)
    if weight.shape != flat.shape:
        raise ValueError("sample_weight must have one value per loss row")
    if not bool(torch.isfinite(weight).all()) or bool((weight <= 0).any()):
        raise ValueError("sample_weight must be finite and strictly positive")
    return (flat * weight).sum() / weight.sum().clamp_min(1e-12)


def masked_rank_loss(
    rank_logit: torch.Tensor,
    rank_label: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Binary order loss with ``-1`` labels excluded as assay-scale ties."""

    valid = rank_label.ge(0)
    if not bool(valid.any()):
        return rank_logit.sum() * 0.0
    losses = F.binary_cross_entropy_with_logits(
        rank_logit[valid].float(),
        rank_label[valid].float(),
        reduction="none",
    )
    weight = sample_weight[valid] if sample_weight is not None else None
    return normalized_weighted_mean(losses, weight)


def pair_loss_components_v5(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    huber_delta: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Return losses under the canonical ``affinity_i-affinity_j`` direction."""

    score_delta = outputs["score_delta"]
    target = batch["delta_y"]
    sample_weight = batch.get("sample_weight")
    return {
        "rank": masked_rank_loss(
            outputs["rank_logit"], batch["rank_label"], sample_weight
        ),
        "delta": normalized_weighted_mean(
            F.huber_loss(
                outputs["delta_pred"],
                target,
                delta=float(huber_delta),
                reduction="none",
            ),
            sample_weight,
        ),
        "consistency": normalized_weighted_mean(
            F.huber_loss(
                score_delta,
                target,
                delta=float(huber_delta),
                reduction="none",
            ),
            sample_weight,
        ),
    }


def pair_total_loss_v5(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    weights: PairLossWeights = PairLossWeights(),
    huber_delta: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Apply the fixed pair-loss weights."""

    components = pair_loss_components_v5(outputs, batch, huber_delta=huber_delta)
    total = (
        float(weights.rank) * components["rank"]
        + float(weights.delta) * components["delta"]
        + float(weights.consistency) * components["consistency"]
    )
    return total, components
