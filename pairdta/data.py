"""Build indexed views without resampling any published partition."""

import json
import pickle
import numpy as np
import pandas as pd
from .assets import DATA, SOURCES, check


def internal(split):
    base = DATA / "internal"
    meta = json.loads((base / f"{split}.json").read_text())
    pt, general, cliff = [
        pd.read_parquet(base / f"{split}_{name}.parquet")
        for name in ("points", "general", "cliff")
    ]
    drug = np.load(base / f"{split}_molecule_00.npy", "r")
    protein = np.load(base / f"{split}_protein.npy", "r")
    if (
        len(pt) != meta["rows"]
        or not pt.canonical_observation_id.is_unique
        or not np.isfinite(pt.label).all()
        or drug.shape != (meta["ligands"], 2048)
        or protein.shape != (meta["sequences"], 2560)
        or not pt.molecule_index.between(0, len(drug) - 1).all()
        or not pt.protein_index.between(0, len(protein) - 1).all()
    ):
        raise ValueError(f"Invalid {split} observations or features")
    for name, f in [("general", general), ("cliff", cliff)]:
        if (
            len(f) != meta[name]
            or not f.pair_id.is_unique
            or not f.rank_label.isin([-1, 0, 1]).all()
        ):
            raise ValueError(f"Invalid {name} schema")
        if (
            not f.i.between(0, len(pt) - 1).all()
            or not f.j.between(0, len(pt) - 1).all()
        ):
            raise ValueError("Unresolved pair endpoint")
        for field in ("protein_state_id", "affinity_type", "target_group_id"):
            v = pt[field].to_numpy()
            if not (v[f.i] == v[f.j]).all():
                raise ValueError("Unmatched pair")
        np.testing.assert_allclose(
            pt.label.to_numpy()[f.i] - pt.label.to_numpy()[f.j],
            f.delta_y,
            rtol=0,
            atol=1e-10,
        )
    return pt, {"general": general, "cliff": cliff}, drug, protein


def benchmark(group):
    """Recover the original label vectors from pinned upstream files."""
    base = DATA / group
    splits = pd.read_parquet(base / "splits.parquet")
    source = DATA / "sources"
    for task, frame in splits.groupby("dataset_id", sort=True):
        frame = frame.reset_index(drop=True)
        if group == "classic":
            f = source / task / "Y"
            # Original DeepDTA Y is a Python 2 pickle. Check the pinned bytes before reading.
            check(f, SOURCES[task + "/Y"]["sha256"])
            with f.open("rb") as handle:
                matrix = np.asarray(pickle.load(handle, encoding="latin1"), dtype=float)
            y = matrix[np.isfinite(matrix)]
            if task == "davis":
                y = -np.log10(y / 1e9)
            np.testing.assert_array_equal(frame.observed_pair_index, np.arange(len(y)))
            frame["affinity"] = y
            for sub in ("train", "test"):
                path = source / task / "folds" / f"{sub}_fold_setting1.txt"
                folds = json.loads(path.read_text())
                if sub == "test":
                    np.testing.assert_array_equal(
                        np.sort(folds), frame.index[frame.split.eq("test")]
                    )
                else:
                    for i, ids in enumerate(folds):
                        np.testing.assert_array_equal(
                            np.sort(ids), frame.index[frame.source_fold.eq(i)]
                        )
                        role = "validation" if i == 0 else "fit"
                        if not frame.iloc[ids].inner_role.eq(role).all():
                            raise ValueError("Fold changed")
        else:
            raw = pd.read_csv(source / "moleculeace" / f"{task}.csv")
            np.testing.assert_array_equal(
                np.sort(frame.source_row_index), np.arange(len(raw))
            )
            raw = raw.iloc[frame.source_row_index].reset_index(drop=True)
            np.testing.assert_array_equal(raw.split, frame.split)
            for col in ("smiles", "cliff_mol", "y [pEC50/pKi]"):
                frame[col] = raw[col]
            frame["affinity"] = frame["y [pEC50/pKi]"]
        if (
            not np.isfinite(frame.affinity).all()
            or not frame.split.isin(["train", "test"]).all()
        ):
            raise ValueError(f"Invalid task {task}")
        np.testing.assert_array_equal(
            frame.inner_role.isin(["fit", "validation"]), frame.split.eq("train")
        )
        yield task, frame


def features(group):
    return tuple(
        np.load(DATA / group / (kind + "_embeddings.npy"), "r")
        for kind in ("molecule", "protein")
    )


def audit():
    """Validate internal split membership, pairs and frozen feature indices."""
    from .assets import verify

    verify("internal-train", "internal-test")
    obs = set()
    series = set()
    for split in ("train", "valid", "test"):
        frame, pairs, _, _ = internal(split)
        ids = set(frame.canonical_observation_id)
        groups = set(pairs["cliff"].series_group_id)
        if obs.intersection(ids) or series.intersection(groups):
            raise ValueError("Cross-split overlap")
        obs.update(ids)
        series.update(groups)
        print(
            split,
            len(frame),
            "observations,",
            len(pairs["general"]),
            "general pairs,",
            len(pairs["cliff"]),
            "cliff-panel pairs",
        )
