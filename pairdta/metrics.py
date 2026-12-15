"""Metrics used for the internal split and original-train refits."""

import numpy as np
import pandas as pd


def point_metrics(frame, pred):
    pred = np.asarray(pred, dtype=float)
    if pred.shape != (len(frame),) or not np.isfinite(pred).all():
        raise ValueError("Incomplete predictions")
    values = pd.DataFrame({"label": frame.label.to_numpy(), "pred": pred})
    group = frame.target_group_id.to_numpy()
    ranks = values.groupby(group).rank()
    rank_diff = ranks - ranks.groupby(group).transform("mean")
    sums = (rank_diff**2).groupby(group).sum()
    products = (rank_diff.label * rank_diff.pred).groupby(group).sum()
    corr = products / np.sqrt(sums.label * sums.pred)
    return {
        "fixed_macro_target_spearman": corr[sums.label > 0].fillna(0.0).mean(),
        "rmse": np.sqrt(np.mean((pred - values.label.to_numpy()) ** 2)),
    }


def internal_metrics(frame, pairs, pred):
    row = point_metrics(frame, pred)
    for key, table in pairs.items():
        f = table[table.delta_y.abs() >= 0.1]
        correct = pd.Series(
            (pred[f.i] > pred[f.j]) == (f.delta_y.to_numpy() > 0),
            index=f.index,
            dtype=float,
        )
        row[key + "_macro_per_target_accuracy"] = (
            correct.groupby(f.target_group_id).mean().mean()
        )
        if key == "cliff":
            row["cliff_macro_per_series_accuracy"] = (
                correct.groupby(f.series_group_id).mean().mean()
            )
            row["cliff_primary_strong_rank_accuracy"] = correct[
                f.primary_strong_cliff
            ].mean()
    return row


def concordance_index(
    labels: np.ndarray | pd.Series,
    predictions: np.ndarray | pd.Series,
) -> float:
    """Match DeepDTA CI while handling ties in O(n log n) time."""

    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    p = np.asarray(predictions, dtype=np.float64).reshape(-1)
    if len(y) != len(p) or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("CI inputs must be equally sized and finite")
    if len(y) < 2:
        return 0.0
    prediction_values = np.unique(p)
    ranks = np.searchsorted(prediction_values, p).astype(np.int64) + 1
    order = np.argsort(y, kind="mergesort")
    tree = np.zeros(len(prediction_values) + 1, dtype=np.int64)

    def query(index: int) -> int:
        total = 0
        while index > 0:
            total += int(tree[index])
            index -= index & -index
        return total

    def add(index: int) -> None:
        while index < len(tree):
            tree[index] += 1
            index += index & -index

    concordant = 0.0
    comparable = 0
    seen = 0
    position = 0
    while position < len(order):
        end = position + 1
        label = y[order[position]]
        while end < len(order) and y[order[end]] == label:
            end += 1
        for ordered_index in order[position:end]:
            rank = int(ranks[ordered_index])
            less = query(rank - 1)
            equal = query(rank) - less
            concordant += less + 0.5 * equal
            comparable += seen
        for ordered_index in order[position:end]:
            add(int(ranks[ordered_index]))
            seen += 1
        position = end
    return float(concordant / comparable) if comparable else 0.0
