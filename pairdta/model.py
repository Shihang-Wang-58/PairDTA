"""The shared PairDTA scorer with its training-only pair head."""

from pathlib import Path
import numpy as np
import torch
from torch import nn


class Adapter(nn.Module):
    def __init__(self, width: int, hidden: int, dropout: float):
        super().__init__()
        self.adapter = nn.Sequential(
            nn.Linear(width, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )

    def forward(self, x):
        return self.adapter(x.float())


class Interaction(nn.Module):
    def __init__(self, hidden: int, dropout: float):
        super().__init__()
        self.candidate = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.gate = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.Sigmoid())
        self.norm = nn.LayerNorm(hidden)

    def forward(self, drug, protein):
        x = torch.cat([drug, protein], dim=-1)
        candidate = self.candidate(x)
        g = self.gate(x)
        residual = torch.stack([drug, protein], dim=0).mean(dim=0)
        return self.norm(g * candidate + (1.0 - g) * residual)


class AffinityHead(nn.Module):
    def __init__(self, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class AntisymmetricDeltaHead(nn.Module):
    """Predict a delta that changes sign exactly when endpoints are swapped."""

    def __init__(self, *, hidden_dim: int, head_dim: int, dropout: float) -> None:
        super().__init__()
        self.order_score = nn.Sequential(
            nn.Linear(hidden_dim * 2, head_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_dim, 1),
        )

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        forward = self.order_score(torch.cat([left, right], dim=-1)).squeeze(-1)
        reverse = self.order_score(torch.cat([right, left], dim=-1)).squeeze(-1)
        return 0.5 * (forward - reverse)


class PairDTA(nn.Module):
    """Drug and target features map to one score for each observation."""

    def __init__(self, hidden=256, dropout=0.1, *, training_compat=False):
        super().__init__()
        self.drug_encoder = Adapter(2048, hidden, dropout)
        self.protein_encoder = Adapter(2560, hidden, dropout)
        self.interaction = Interaction(hidden, dropout)
        self.affinity_head = AffinityHead(hidden, dropout)
        self.delta_head = AntisymmetricDeltaHead(
            hidden_dim=hidden, head_dim=hidden, dropout=dropout
        )
        if training_compat:
            # Legacy training initialized a spare head and ran projection dropout.
            # Preserve its RNG draws for new fits. Neither branch contributes to scoring.
            AntisymmetricDeltaHead(hidden_dim=hidden, head_dim=hidden, dropout=dropout)
            self.projection = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, 128),
            )
        else:
            self.projection = None

    def forward(self, drug, protein):
        return self.forward_samples(
            {"drug_embedding": drug, "protein_embedding": protein}
        )["affinity"]

    def forward_samples(self, batch):
        d = self.drug_encoder(batch["drug_embedding"])
        p = self.protein_encoder(batch["protein_embedding"])
        z = self.interaction(d, p)
        score = self.affinity_head(z)
        if self.training and self.projection is not None:
            self.projection(z)
        return {
            "drug_embedding": d,
            "protein_embedding": p,
            "embedding": z,
            "affinity": score,
        }

    def forward_pairs(self, left, right):
        a = self.forward_samples(left)
        b = self.forward_samples(right)
        delta = a["affinity"] - b["affinity"]
        return {
            "score_delta": delta,
            "rank_logit": delta,
            "delta_pred": self.delta_head(a["embedding"], b["embedding"]),
        }

    def scoring_weights(self):
        return {
            k: v.detach().cpu()
            for k, v in self.state_dict().items()
            if not k.startswith("projection.")
        }


def load_model(path: Path, device="cpu"):
    """Load an exported tensor-only checkpoint and its training-set label offset."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = PairDTA()
    model.load_state_dict(ckpt["model"], strict=True)
    return model.to(device).eval(), float(ckpt["offset"])


@torch.inference_mode()
def predict(model, drug, protein, offset=0.0, batch_size=1024):
    """Return scores for aligned rows or one fixed protein."""
    if drug.ndim != 2 or drug.shape[1] != 2048 or not len(drug):
        raise ValueError("Expected a nonempty N x 2048 drug matrix")
    if protein.ndim == 1:
        protein = protein[None, :]
    if protein.shape not in ((1, 2560), (len(drug), 2560)):
        raise ValueError("Expected one protein or an aligned N x 2560 protein matrix")
    device = next(model.parameters()).device
    out = []
    model.eval()
    for start in range(0, len(drug), batch_size):
        sl = slice(start, start + batch_size)
        x = torch.tensor(drug[sl], dtype=torch.float32, device=device)
        y = torch.tensor(
            protein if len(protein) == 1 else protein[sl],
            dtype=torch.float32,
            device=device,
        )
        out.append(model(x, y.expand(len(x), -1)).cpu().numpy())
    result = np.concatenate(out) + offset
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite score")
    return result
