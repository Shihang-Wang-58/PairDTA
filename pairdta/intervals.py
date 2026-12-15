"""Paired post hoc intervals conditional on the fitted seeds."""

from dataclasses import dataclass
from typing import Any
import numpy as np
import pandas as pd
from .assets import ROOT, DATA, verify
from .data import internal
from .evaluate import save


@dataclass(frozen=True)
class BootstrapConfig:
    replicates: int = 5000
    seed: int = 20260915
    confidence_level: float = 0.95
    batch_size: int = 128

    def __post_init__(self) -> None:
        if (
            self.replicates < 2
            or self.batch_size < 1
            or not 0 < self.confidence_level < 1
        ):
            raise ValueError("invalid bootstrap configuration")


def paired_cluster_interval(
    statistics: pd.DataFrame,
    *,
    candidate: str,
    reference: str,
    metric: str,
    unit: str,
    seeds: list[int],
    config: BootstrapConfig,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Bootstrap identical clusters for both models and every fitted seed."""

    panel = statistics.loc[
        statistics.metric.eq(metric) & statistics.cluster_unit.eq(unit)
    ]
    index = ["cluster_id", "seed"]
    left = panel.loc[panel.model_id.eq(candidate)].set_index(index).sort_index()
    right = panel.loc[panel.model_id.eq(reference)].set_index(index).sort_index()
    if (
        left.empty
        or not left.index.is_unique
        or not right.index.is_unique
        or not left.index.equals(right.index)
        or set(left.index.get_level_values("seed")) != set(seeds)
        or not np.array_equal(left.denominator, right.denominator)
    ):
        raise ValueError("unpaired cluster/seed support")
    clusters = sorted(left.index.get_level_values("cluster_id").unique())
    grid = pd.MultiIndex.from_product([clusters, seeds], names=index)
    left, right = left.reindex(grid), right.reindex(grid)
    shape = (len(clusters), len(seeds))
    num_candidate = left.numerator.to_numpy(float).reshape(shape)
    num_reference = right.numerator.to_numpy(float).reshape(shape)
    denominator = left.denominator.to_numpy(float).reshape(shape)
    if (
        not all(
            np.isfinite(x).all() for x in (num_candidate, num_reference, denominator)
        )
        or (denominator <= 0).any()
    ):
        raise ValueError("missing/nonfinite paired cluster statistics")

    def estimate(num: np.ndarray, den: np.ndarray, axis: int) -> np.ndarray:
        ratio = num.sum(axis=axis) / den.sum(axis=axis)
        return np.sqrt(ratio) if metric == "rmse" else ratio

    seed_deltas = estimate(num_candidate, denominator, 0) - estimate(
        num_reference, denominator, 0
    )
    generator = np.random.default_rng(config.seed)
    bootstrap = np.empty(config.replicates)
    for start in range(0, config.replicates, config.batch_size):
        stop = min(start + config.batch_size, config.replicates)
        indices = generator.integers(
            0, len(clusters), size=(stop - start, len(clusters))
        )
        delta = estimate(num_candidate[indices], denominator[indices], 1) - estimate(
            num_reference[indices], denominator[indices], 1
        )
        bootstrap[start:stop] = delta.mean(axis=-1)
    alpha = (1.0 - config.confidence_level) / 2.0
    low, high = np.quantile(bootstrap, [alpha, 1 - alpha])
    mean_delta = float(seed_deltas.mean())
    orientation = -1 if metric == "rmse" else 1
    result = {
        "candidate": candidate,
        "reference": reference,
        "metric": metric,
        "cluster_unit": unit,
        "mean_delta": mean_delta,
        "ci_low": float(low),
        "ci_high": float(high),
        "confidence_level": config.confidence_level,
        "cluster_count": len(clusters),
        "target_count": int(left.target_group_id.nunique()),
        "seed_count": len(seeds),
        "bootstrap_replicates": config.replicates,
        "bootstrap_seed": config.seed,
        "positive_improvement_seed_count": int((orientation * seed_deltas > 0).sum()),
        "higher_is_better": orientation == 1,
        "ci_excludes_zero": bool(low > 0 or high < 0),
        "analysis_role": "POSTHOC_DESCRIPTIVE_UNCERTAINTY",
        "interval_scope": "CLUSTER_SAMPLING_CONDITIONAL_ON_FITTED_SEEDS",
        "multiple_comparison_adjustment": "none",
    }
    details = pd.DataFrame(
        {
            "seed": seeds,
            "candidate": candidate,
            "reference": reference,
            "metric": metric,
            "cluster_unit": unit,
            "delta": seed_deltas,
        }
    )
    return result, details


def statistics(frame, pairs, pred):
    target = "target_group_id"
    series = "series_group_id"
    rows = []

    def add(metric, unit, num, den, targets=None):
        rows.append(
            pd.DataFrame(
                dict(
                    metric=metric,
                    cluster_unit=unit,
                    cluster_id=num.index,
                    target_group_id=num.index if targets is None else targets,
                    numerator=num,
                    denominator=den,
                )
            )
        )

    g = frame[target]
    errors = ((frame.label - pred) ** 2).groupby(g)
    add("rmse", target, errors.sum(), errors.size())
    rank = pd.DataFrame({"truth": frame.label, "pred": pred}).groupby(g).rank()
    v = rank - rank.groupby(g).transform("mean")
    ss = (v**2).groupby(g).sum()
    r = (v.truth * v.pred).groupby(g).sum() / np.sqrt(ss.truth * ss.pred)
    add("fixed_macro_target_spearman", target, r[ss.truth > 0].fillna(0), 1)
    for name, f in pairs.items():
        f = f[f.delta_y.abs() >= 0.1].copy()
        f["ok"] = ((pred[f.i] > pred[f.j]) == (f.delta_y.to_numpy() > 0)).astype(float)
        add(name + "_macro_per_target_accuracy", target, f.groupby(target).ok.mean(), 1)
        if name == "general":
            continue
        byseries = f.groupby(series).agg(ok=("ok", "mean"), target=(target, "first"))
        metric = "cliff_macro_per_series_accuracy"
        add(metric, series, byseries.ok, 1, byseries.target)
        agg = byseries.groupby("target").ok
        add(metric, target, agg.sum(), agg.size())
        strong = f[f.primary_strong_cliff]
        for unit in (target, series):
            agg = strong.groupby(unit).ok
            add(
                "cliff_primary_strong_rank_accuracy",
                unit,
                agg.sum(),
                agg.size(),
                strong.groupby(unit)[target].first(),
            )
    return pd.concat(rows, ignore_index=True)


def run():
    verify("internal-test")
    frame, pairs, _, _ = internal("test")
    predictions = pd.read_parquet(DATA / "internal/test_predictions.parquet")
    expected = pd.read_csv(ROOT / "results/paired_intervals.csv")
    models = set(expected.candidate) | set(expected.reference)
    seeds = [1, 42, 2026]
    stats = pd.concat(
        [
            statistics(
                frame, pairs, predictions[f"{model}_s{seed}"].to_numpy(float)
            ).assign(seed=seed, model_id=model)
            for model in sorted(models)
            for seed in seeds
        ],
        ignore_index=True,
    )
    rows = []
    for r in expected.itertuples():
        item, _ = paired_cluster_interval(
            stats,
            candidate=r.candidate,
            reference=r.reference,
            metric=r.metric,
            unit=r.cluster_unit,
            seeds=seeds,
            config=BootstrapConfig(),
        )
        rows.append(item)
    result = save(rows, "paired_intervals")
    cols = ["mean_delta", "ci_low", "ci_high"]
    np.testing.assert_allclose(result[cols], expected[cols], atol=1e-10, rtol=0)
    print("Verified", len(result), "paired intervals")
