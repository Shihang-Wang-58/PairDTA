"""Recompute results from released scores or run the fitted models again."""

from pathlib import Path
import numpy as np
import pandas as pd
from .assets import DATA, ROOT, verify
from .data import internal, benchmark, features
from .metrics import internal_metrics, concordance_index
from .model import load_model, predict

RESULTS = ROOT / "results"


def score_rows(model, frame, drug, protein, offset, bs=256):
    parts = []
    for start in range(0, len(frame), bs):
        f = frame.iloc[start : start + bs]
        parts.append(
            predict(
                model,
                drug[f.molecule_index.to_numpy()],
                protein[f.protein_index.to_numpy()],
                offset,
            )
        )
    return np.concatenate(parts)


def save(rows, name):
    frame = pd.DataFrame(rows)
    out = Path("runs")
    out.mkdir(exist_ok=True)
    frame.to_parquet(out / (name + ".parquet"), index=False)
    return frame


def demo(device="cpu"):
    ex = ROOT / "examples"
    model, offset = load_model(ex / "pairdta.pt", device)
    with np.load(ex / "pairs.npz") as f:
        pred = predict(model, f["drug"], f["protein"], offset)
        np.testing.assert_allclose(pred, f["expected"], atol=2e-5, rtol=0)
    pair = pred.reshape(-1, 2)
    print("Eight held-out ligand pairs. Columns are score i, score j and i minus j.")
    print(np.round(np.c_[pair, pair[:, 0] - pair[:, 1]], 4))


def evaluate_internal(replay=False, device="cpu"):
    verify("internal-test")
    if not replay:
        verify("weights")
    frame, pairs, drug, protein = internal("test")
    preds = pd.read_parquet(DATA / "internal/test_predictions.parquet")
    rows = []
    for name, series in preds.items():
        pred = series.to_numpy(float)
        key, seed = name.rsplit("_s", 1)
        run_model = not replay and name.startswith("pairdta_")
        if run_model:
            model, offset = load_model(DATA / "weights" / (name + ".pt"), device)
            est = score_rows(model, frame, drug, protein, offset)
            print(name, "max score deviation", np.max(np.abs(est - pred)), flush=True)
            np.testing.assert_allclose(est, pred, rtol=0, atol=5e-5)
            pred = est
        rows.append(
            {
                "method": key,
                "seed": int(seed),
                "source": "weights" if run_model else "archived",
                **internal_metrics(frame, pairs, pred),
            }
        )
    result = save(rows, "internal_replay" if replay else "internal")
    summary = result.drop(columns=["seed", "source"]).groupby("method").mean()
    print(summary.to_string(float_format=lambda v: f"{v:.6f}"))
    ref = pd.read_csv(RESULTS / "internal.csv").pivot(
        index="model_id", columns="source_metric", values="mean_value"
    )
    actual = summary.loc[ref.index, ref.columns]
    if replay:
        np.testing.assert_allclose(actual, ref, rtol=0, atol=1e-10)
    else:
        # Tiny kernel differences change tied ranks. Verify each score above and
        # report all metric differences separately from the archived replay.
        print("Max absolute deviation from the reported means by metric")
        print((actual - ref).abs().max().to_string())


def benchmark_metrics(group, frame, pred):
    truth = frame.affinity.to_numpy()
    if pred.shape != truth.shape or not np.isfinite(pred).all():
        raise ValueError("Incomplete predictions")
    err = (truth - pred) ** 2
    if group == "classic":
        return {"mse": err.mean(), "concordance_index": concordance_index(truth, pred)}
    return {
        "all_points": np.sqrt(err.mean()),
        "official_cliff_points": np.sqrt(err[frame.cliff_mol.eq(1)].mean()),
    }


def evaluate_benchmark(group, replay=False, controls=False, device="cpu"):
    verify(group)
    if controls and not replay:
        verify("refit-controls")
    root = DATA / group
    key = "record_id" if group == "classic" else "external_record_id"
    preds = pd.read_parquet(root / "predictions.parquet").set_index(
        key, verify_integrity=True
    )
    drug, protein = features(group)
    rows = []
    for task, frame in benchmark(group):
        f = frame[frame.split.eq("test")]
        test = preds.loc[f[key]]
        for condition in test.columns:
            use = (
                not replay
                and condition != "ecfp_rf"
                and (controls or condition == "online_matched")
            )
            pred = test[condition].to_numpy(float)
            if use:
                model, offset = load_model(root / f"{task}_{condition}.pt", device)
                est = score_rows(
                    model, f, drug, protein, offset, 256 if group == "classic" else 128
                )
                np.testing.assert_allclose(
                    est, pred, rtol=0, atol=5e-5, err_msg=task + " " + condition
                )
                pred = est
            metrics = benchmark_metrics(group, f, pred)
            rows.append(
                {
                    "task": task,
                    "condition": condition,
                    "source": "weights" if use else "archived",
                    "n": len(f),
                    **metrics,
                }
            )
    result = save(rows, group + ("_replay" if replay else ""))
    keys = list(metrics)
    ref = pd.read_csv(RESULTS / (group + ".csv"))
    if group == "classic":
        expected = ref.pivot(
            index=["dataset", "condition"], columns="metric", values="value"
        )[keys]
        print(result.to_string(index=False))
    else:
        expected = ref.pivot(
            index=["dataset_id", "condition"], columns="scope", values="rmse"
        )[keys]
        print(result.groupby(["condition", "source"])[keys].mean().to_string())
    obs = result.set_index(["task", "condition"])[keys].sort_index()
    if list(expected.sort_index().index) != list(obs.index):
        raise ValueError("Task coverage changed")
    np.testing.assert_allclose(
        obs, expected.sort_index(), rtol=0, atol=1e-10 if replay else 2e-5
    )
    print(
        f"{group} verified. {len(obs)} fits including {int(result.source.eq('weights').sum())} fresh forward passes over test sets."
    )


def pink1(device="cpu"):
    verify("weights", "pink1")
    root = DATA / "pink1"
    f = np.load(root / "panel.npz")
    scores = []
    for seed in (1, 42, 2026):
        model, offset = load_model(DATA / f"weights/pairdta_r_cliff_s{seed}.pt", device)
        scores.append(predict(model, f["drug"], f["protein"], offset))
    value = np.mean(scores, axis=0, dtype=float)
    np.testing.assert_allclose(value, f["expected"], atol=2e-5, rtol=0)
    rank = pd.Series(value).rank(ascending=False, method="min").astype(int)
    np.testing.assert_array_equal(rank, f["rank"])
    catalog = np.load(root / "catalog_scores.npy")
    # The original float threshold preserves strict comparisons at the decision boundary.
    threshold = f["expected"][f["reference"]].item()
    above = int(np.sum(catalog > threshold))
    if above != 760927:
        raise ValueError("Unexpected catalog count")
    save(
        {
            "query_row": np.arange(len(rank)),
            "is_reference": f["reference"],
            "score": value,
            "rank": rank,
        },
        "pink1",
    )
    print(
        f"MTK-458 reference {threshold:.6f}, panel rank {rank[f['reference']].item()}/{len(rank)}, {above:,} of {len(catalog):,} catalog IDs above reference."
    )
