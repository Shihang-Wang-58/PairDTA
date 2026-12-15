"""Fit the shared scorer with point, general-pair and cliff-pair supervision."""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
import yaml

from .assets import ROOT, verify
from .data import internal
from .evaluate import score_rows
from .metrics import point_metrics, internal_metrics
from .losses import PairLossWeights, pair_total_loss_v5
from .model import PairDTA, load_model


def unique_random_indices(
    rng: np.random.Generator, length: int, size: int
) -> np.ndarray:
    """Preserve the core RNG draw and deterministically refill rare duplicates."""

    if size > length:
        raise ValueError("entity-safe batch size exceeds the training set")
    initial = rng.integers(0, length, size=size)
    unique = list(dict.fromkeys(int(value) for value in initial))
    selected = set(unique)
    while len(unique) < size:
        for value in rng.integers(0, length, size=size - len(unique)):
            index = int(value)
            if index not in selected:
                selected.add(index)
                unique.append(index)
    return np.asarray(unique, dtype=int)


def train_internal(variant, seed, device, smoke=False):
    """Select by validation Spearman, breaking ties by RMSE then update."""
    config = yaml.safe_load((ROOT / "configs/internal.yaml").read_text())
    streams = config["objectives"][variant]
    if seed not in config["seeds"]:
        raise ValueError("Unregistered seed")
    verify("internal-train")
    train, pairs, drug, protein = internal("train")
    val, _, vd, vp = internal("valid")
    if not set(train.canonical_observation_id).isdisjoint(val.canonical_observation_id):
        raise ValueError("Training and validation overlap")
    output = Path("runs") / ("smoke" if smoke else "fit") / f"{variant}_s{seed}"
    output.mkdir(exist_ok=False, parents=True)
    if smoke:
        val = val.iloc[:1024]
    torch.manual_seed(seed)
    model = PairDTA(training_compat=True).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    rngs = [
        np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(3)
    ]
    weights = PairLossWeights(**config["pair_weights"])
    best = None
    log = []
    mol_idx = train.molecule_index.to_numpy()
    prot_idx = train.protein_index.to_numpy()
    target = train.label.to_numpy(np.float32)

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    def side(idx):
        return {
            "drug_embedding": tensor(drug[mol_idx[idx]]),
            "protein_embedding": tensor(protein[prot_idx[idx]]),
        }

    steps = 3 if smoke else config["max_updates"]
    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        idx = unique_random_indices(rngs[0], len(train), config["point_batch"])
        pred = model.forward_samples(side(idx))["affinity"]
        total = F.huber_loss(pred, tensor(target[idx]))
        for name, rng in zip(("general", "cliff"), rngs[1:]):
            if name not in streams:
                continue
            sample = pairs[name].iloc[
                rng.integers(0, len(pairs[name]), size=config["pair_batch"])
            ]
            out = model.forward_pairs(
                side(sample.i.to_numpy()), side(sample.j.to_numpy())
            )
            loss, _ = pair_total_loss_v5(
                out,
                {k: tensor(sample[k].to_numpy()) for k in ("rank_label", "delta_y")},
                weights=weights,
            )
            total = total + streams[name] * loss
        total.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), config["gradient_clip_norm"], error_if_nonfinite=True
        )
        optimizer.step()
        if step % config["validate_every"] and step != steps:
            continue
        res = point_metrics(val, score_rows(model, val, vd, vp, 0.0))
        key = (res["fixed_macro_target_spearman"], -res["rmse"], -step)
        if not np.isfinite(key).all():
            raise ValueError("Validation metrics are undefined")
        if best is None or key > best:
            torch.save(
                {"model": model.scoring_weights(), "offset": 0.0, "update": step},
                output / "model.pt",
            )
            best = key
        log.append(dict(update=step, loss=float(total.detach()), **res))
        pd.DataFrame(log).to_parquet(output / "validation.parquet", index=False)
        print(log[-1], flush=True)
    print("Selected update", -best[2])
    if not smoke:
        verify("internal-test")
        test, pairs, td, tp = internal("test")
        selected, offset = load_model(output / "model.pt", device)
        scores = score_rows(selected, test, td, tp, offset)
        test[["canonical_observation_id"]].assign(prediction=scores).to_parquet(
            output / "predictions.parquet", index=False
        )
        result = internal_metrics(test, pairs, scores)
        pd.DataFrame([result]).to_parquet(output / "metrics_test.parquet", index=False)
        print(result)
