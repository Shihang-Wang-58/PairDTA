"""Original-train PairDTA. Fit on inner training, then refit from scratch."""

from pathlib import Path
import random
import time
from typing import Any
from collections.abc import Iterator
from contextlib import contextmanager
import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.nn import functional as F
from .assets import ROOT, verify
from .data import benchmark, features
from .evaluate import benchmark_metrics
from .model import PairDTA, load_model
from .losses import PairLossWeights, pair_loss_components_v5
from .history import AssayHistory, HistorySelection


class ProteinConditionedDeltaHead(nn.Module):
    """An ordered score difference; deterministic inference is antisymmetric."""

    def __init__(self, hidden_dim: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, left: torch.Tensor, right: torch.Tensor, protein: torch.Tensor
    ) -> torch.Tensor:
        forward = self.score(torch.cat([left, right, protein], dim=-1)).squeeze(-1)
        reverse = self.score(torch.cat([right, left, protein], dim=-1)).squeeze(-1)
        return 0.5 * (forward - reverse)


@contextmanager
def evaluation_mode(model: torch.nn.Module) -> Iterator[None]:
    """Disable stochastic layers temporarily, preserving every module's mode."""
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        yield
    finally:
        for module, training in modes:
            module.training = training


@torch.no_grad()
def deterministic_outputs(
    model: torch.nn.Module, batches: Any, rows: np.ndarray
) -> dict[str, torch.Tensor]:
    """Compute a stop-gradient counterpart with dropout disabled."""
    with evaluation_mode(model):
        return model.forward_samples(batches.samples(rows))


class TaskBatches:
    """History indices address only this fit's training observations."""

    def __init__(
        self,
        frame: pd.DataFrame,
        molecule: np.ndarray,
        protein: np.ndarray,
        fit_ids: np.ndarray,
        device: torch.device,
    ) -> None:
        self.frame, self.fit_ids, self.device = frame, fit_ids, device
        self.train = frame.iloc[fit_ids].reset_index(drop=True)
        if not self.train.split.eq("train").all():
            raise ValueError("history and optimizer may only access original train")
        self.offset = float(self.train["y [pEC50/pKi]"].mean())
        self.drug = torch.tensor(
            molecule[frame.molecule_index.to_numpy(int)], device=device
        )
        self.protein = torch.tensor(
            protein[int(frame.protein_index.iloc[0])], device=device
        )
        self.labels = torch.tensor(
            frame["y [pEC50/pKi]"].to_numpy(np.float32) - self.offset, device=device
        )

    def rows(self, ids: np.ndarray) -> dict[str, torch.Tensor]:
        index = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        return {
            "drug_embedding": self.drug.index_select(0, index),
            "protein_embedding": self.protein.expand(len(ids), -1),
            "protein_tokens": torch.zeros(
                (len(ids), 1), dtype=torch.long, device=self.device
            ),
            "protein_mask": torch.ones(
                (len(ids), 1), dtype=torch.bool, device=self.device
            ),
            "affinity": self.labels.index_select(0, index),
        }

    def samples(self, ids: np.ndarray) -> dict[str, torch.Tensor]:
        return self.rows(self.fit_ids[ids])

    @torch.no_grad()
    def predict(self, model: torch.nn.Module, ids: np.ndarray, size: int) -> np.ndarray:
        model.eval()
        return (
            np.concatenate(
                [
                    model.forward_samples(self.rows(ids[start : start + size]))[
                        "affinity"
                    ]
                    .cpu()
                    .numpy()
                    for start in range(0, len(ids), size)
                ]
            )
            + self.offset
        )


class ClassicBatches(TaskBatches):
    """Target-specific ligand history with features stored once per unique entity."""

    def __init__(
        self,
        frame: pd.DataFrame,
        molecule: np.ndarray,
        protein: np.ndarray,
        fit_ids: np.ndarray,
        device: torch.device,
    ) -> None:
        self.frame = frame.copy()
        # Compatibility view for the shared per-task training routine.
        self.frame["y [pEC50/pKi]"] = self.frame.affinity
        self.fit_ids, self.device = fit_ids, device
        self.train = self.frame.iloc[fit_ids].reset_index(drop=True)
        if not len(self.train) or not self.train.split.eq("train").all():
            raise ValueError("optimization and history require official training rows")
        self.offset = float(self.train.affinity.mean())
        # Preserve author target identity, even when two identifiers share a sequence.
        self.history_contexts = pd.factorize(self.train.target_id, sort=True)[0]
        self.drug = torch.tensor(molecule, device=device)
        self.protein = torch.tensor(protein, device=device)
        self.molecule_rows = torch.tensor(
            frame.molecule_index.to_numpy(), device=device, dtype=torch.long
        )
        self.protein_rows = torch.tensor(
            frame.protein_index.to_numpy(), device=device, dtype=torch.long
        )
        self.labels = torch.tensor(
            frame.affinity.to_numpy(np.float32) - self.offset, device=device
        )

    def rows(self, ids: np.ndarray) -> dict[str, torch.Tensor]:
        indices = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        return {
            "drug_embedding": self.drug[self.molecule_rows[indices]],
            "protein_embedding": self.protein[self.protein_rows[indices]],
            "protein_tokens": torch.zeros(
                (len(ids), 1), dtype=torch.long, device=self.device
            ),
            "protein_mask": torch.ones(
                (len(ids), 1), dtype=torch.bool, device=self.device
            ),
            "affinity": self.labels[indices],
        }


def auxiliary_loss(
    model: torch.nn.Module,
    head: ProteinConditionedDeltaHead,
    outputs: dict[str, torch.Tensor],
    rows: np.ndarray,
    selection: HistorySelection,
    history: AssayHistory,
    batches: TaskBatches,
    weights: PairLossWeights,
    memory_mode: str,
) -> torch.Tensor:
    if not len(selection.query_positions):
        return outputs["affinity"].sum() * 0
    device = outputs["affinity"].device
    q = torch.as_tensor(selection.query_positions, device=device)
    other_rows = history.entities[selection.memory_positions]
    if memory_mode == "refreshed_eval":
        other = deterministic_outputs(model, batches, other_rows)
        memory_drug, memory_score = other["drug_embedding"], other["affinity"]
    else:
        m = torch.as_tensor(selection.memory_positions, device=device)
        memory_drug = history.embeddings.index_select(0, m).detach()
        memory_score = history.predictions.index_select(0, m).detach()
    score_delta = outputs["affinity"].index_select(0, q) - memory_score
    delta = head(
        outputs["drug_embedding"].index_select(0, q),
        memory_drug,
        outputs["protein_embedding"].index_select(0, q),
    )
    target = torch.as_tensor(
        history.labels[rows[selection.query_positions]] - history.labels[other_rows],
        device=device,
    )
    rank = torch.where(
        target.abs() >= history.tie_threshold, target.gt(0).float(), -1.0
    )
    values = pair_loss_components_v5(
        {"score_delta": score_delta, "rank_logit": score_delta, "delta_pred": delta},
        {"delta_y": target, "rank_label": rank},
    )
    return (
        weights.rank * values["rank"]
        + weights.delta * values["delta"]
        + weights.consistency * values["consistency"]
    )


def fit_stage(
    config: dict[str, Any],
    condition: str,
    batches: TaskBatches,
    directory: Path,
    epochs: int,
    validation_ids: np.ndarray | None,
) -> int:
    """Select epochs on inner validation, or refit fresh on full original train."""
    directory.mkdir(parents=True, exist_ok=True)
    settings, queue = config["training"], config["queue"]
    seed, device = config["seed"], batches.device
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    model = PairDTA(training_compat=True).to(device)
    core = {"hidden_dim": 256, "dropout": 0.1}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 8000)
        head = ProteinConditionedDeltaHead(core["hidden_dim"], core["dropout"]).to(
            device
        )
    parameters = list(model.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(
        parameters, lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )
    # Multi-target benchmarks supply target-specific contexts; single-task
    # MoleculeACE retains its original one-context behavior.
    contexts = getattr(
        batches, "history_contexts", np.zeros(len(batches.train), dtype=int)
    )
    history = AssayHistory(
        contexts,
        batches.train.molecule_index.to_numpy(int),
        batches.train["y [pEC50/pKi]"].to_numpy(np.float32) - batches.offset,
        capacity=min(queue["capacity"], len(batches.train)),
        dim=core["hidden_dim"],
        device=device,
        top_k=queue["top_k"],
        tie_threshold=queue["tie_threshold"],
        rank_margin=queue["rank_margin"],
    )
    point_rng = np.random.default_rng(np.random.SeedSequence([seed, 11]))
    pair_rng = np.random.default_rng(np.random.SeedSequence([seed, 33]))
    weights = PairLossWeights(**settings["pair_weights"])
    start_epoch, update, best_epoch, failures = 0, 0, 0, 0
    best = float("inf")
    logs, elapsed = [], 0.0
    started = time.monotonic()
    for epoch in range(start_epoch + 1, epochs + 1):
        if validation_ids is not None and failures >= settings["patience"]:
            break
        model.train()
        head.train()
        order = point_rng.permutation(len(batches.train))
        loss_sum, aux_sum, exposures, n_batches = 0.0, 0.0, 0, 0
        ramp = np.clip(
            (epoch - queue["warmup_epochs"])
            / (queue["ramp_end_epoch"] - queue["warmup_epochs"]),
            0.0,
            1.0,
        )
        weight = queue["weight"] * float(ramp)
        for start in range(0, len(order), settings["batch_size"]):
            rows = order[start : start + settings["batch_size"]]
            update += 1
            optimizer.zero_grad(set_to_none=True)
            batch = batches.samples(rows)
            output = model.forward_samples(batch)
            point = F.mse_loss(output["affinity"], batch["affinity"])
            # Metadata-only selection and shadow history are identical across conditions.
            selection = history.select(
                rows,
                output["affinity"].detach().cpu().numpy(),
                hard=False,
                rng=pair_rng,
            )
            aux = output["affinity"].sum() * 0
            if condition != "pointwise" and weight > 0:
                devices = [torch.cuda.current_device()] if device.type == "cuda" else []
                with torch.random.fork_rng(devices=devices):
                    aux = auxiliary_loss(
                        model,
                        head,
                        output,
                        rows,
                        selection,
                        history,
                        batches,
                        weights,
                        memory_mode="cached_eval"
                        if condition == "cached_history"
                        else "refreshed_eval",
                    )
            loss = point + weight * aux
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            # Cache pre-update deterministic encodings, matching the existing queue protocol.
            cached = deterministic_outputs(model, batches, rows)
            history.enqueue(rows, cached["drug_embedding"], cached["affinity"], update)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                parameters, settings["gradient_clip_norm"], error_if_nonfinite=True
            )
            optimizer.step()
            loss_sum += float(point.detach()) * len(rows)
            aux_sum += float(aux.detach())
            exposures += len(selection.query_positions)
            n_batches += 1
        validation_mse = None
        if validation_ids is not None:
            prediction = batches.predict(model, validation_ids, settings["batch_size"])
            validation_mse = float(
                np.mean(
                    (
                        prediction
                        - batches.frame.iloc[validation_ids]["y [pEC50/pKi]"].to_numpy()
                    )
                    ** 2
                )
            )
            if not np.isfinite(validation_mse):
                raise ValueError("nonfinite validation metric")
            if validation_mse < best:
                best, best_epoch, failures = validation_mse, epoch, 0
            else:
                failures += 1
        else:
            best_epoch = epoch
        record = {
            "epoch": epoch,
            "update": update,
            "train_mse": loss_sum / len(order),
            "aux_loss": aux_sum / n_batches,
            "pair_exposures": exposures,
            "queue_weight": weight if condition != "pointwise" else 0.0,
            "validation_mse": validation_mse,
            "seconds": elapsed + time.monotonic() - started,
        }
        logs.append(record)
        pd.DataFrame(logs).to_parquet(
            directory / "training_metrics.parquet", index=False
        )

        if epoch == 1 or epoch % 10 == 0:
            print(directory.name, record, flush=True)
    if validation_ids is None:
        torch.save(
            {
                "model": model.scoring_weights(),
                "offset": float(batches.offset),
                "epochs": best_epoch,
            },
            directory / "model.pt",
        )
    return best_epoch


def random_forest(frame, config, smoke):
    """Fit the local fixed ECFP4 random forest on the original training rows."""
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    from sklearn.ensemble import RandomForestRegressor

    spec = config["random_forest"]
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=spec["fingerprint_radius"], fpSize=spec["fingerprint_bits"]
    )
    x = np.array(
        [gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in frame.smiles]
    )
    train = frame.split.eq("train")
    model = RandomForestRegressor(
        n_estimators=5 if smoke else spec["n_estimators"],
        max_features=spec["max_features"],
        min_samples_leaf=spec["min_samples_leaf"],
        n_jobs=2,
        random_state=config["seed"],
    )
    return model.fit(x[train], frame.affinity[train]).predict(x[~train])


def refit(task, condition, device, smoke=False):
    group = "classic" if task in ("davis", "kiba") else "moleculeace"
    if group == "classic" and condition == "ecfp_rf":
        raise ValueError("RF applies to MoleculeACE only")
    verify(group)
    config = yaml.safe_load((ROOT / "configs" / f"{group}.yaml").read_text())
    batch_class = ClassicBatches if group == "classic" else TaskBatches
    key = "record_id" if group == "classic" else "external_record_id"
    frame = next((f for name, f in benchmark(group) if name == task), None)
    if frame is None:
        raise ValueError(f"Unknown benchmark {task}")
    out = Path("runs") / ("smoke" if smoke else "fit") / task / condition
    out.mkdir(parents=True, exist_ok=False)
    if smoke:
        frame = frame.groupby("inner_role", sort=False).head(512).reset_index(drop=True)
        config["queue"].update(warmup_epochs=0, ramp_end_epoch=1)
    fit = np.flatnonzero(frame.inner_role.eq("fit"))
    val = np.flatnonzero(frame.inner_role.eq("validation"))
    full = np.flatnonzero(frame.split.eq("train"))
    test = np.flatnonzero(frame.split.eq("test"))
    if (
        not np.array_equal(np.sort(np.r_[fit, val]), full)
        or np.intersect1d(full, test).size
    ):
        raise ValueError("Train/validation/test mismatch")
    if condition == "ecfp_rf":
        pred = random_forest(frame, config, smoke)
    else:
        drug, protein = features(group)

        def batches(indices):
            return batch_class(frame, drug, protein, indices, torch.device(device))

        epochs = fit_stage(
            config,
            condition,
            batches(fit),
            out / "selection",
            2 if smoke else config["training"]["max_epochs"],
            val,
        )
        final = batches(full)
        fit_stage(config, condition, final, out / "refit", epochs, None)
        model, offset = load_model(out / "refit/model.pt", device)
        if offset != final.offset:
            raise ValueError("Incorrect training label offset")
        pred = final.predict(model, test, config["training"]["batch_size"])
        print("Selected epochs", epochs)
    metrics = benchmark_metrics(group, frame.iloc[test], pred)
    frame.iloc[test][[key]].assign(prediction=pred).to_parquet(
        out / "predictions.parquet", index=False
    )
    pd.DataFrame([metrics]).to_parquet(out / "metrics_test.parquet", index=False)
    print(metrics)
