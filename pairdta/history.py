"""Exact-assay FIFO history with matched random-pool/random-history/hard selection."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class HistorySelection:
    query_positions: np.ndarray
    memory_positions: np.ndarray
    anchor_counts: np.ndarray
    eligible_candidates: int


class AssayHistory:
    """CPU metadata lookup and vectorized tensor storage, one copy per observation."""

    def __init__(
        self,
        contexts: np.ndarray,
        ligands: np.ndarray,
        labels: np.ndarray,
        *,
        capacity: int,
        dim: int,
        device: torch.device,
        top_k: int = 8,
        tie_threshold: float = 0.1,
        rank_margin: float = 0.2,
    ) -> None:
        self.contexts = np.asarray(contexts, dtype=np.int64)
        self.ligands = np.asarray(ligands, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.float32)
        if (
            not len(self.contexts) == len(self.ligands) == len(self.labels)
            or not np.isfinite(self.labels).all()
        ):
            raise ValueError("invalid history source metadata")
        if capacity < 1 or top_k < 1:
            raise ValueError("history capacity/top_k must be positive")
        self.capacity, self.top_k = capacity, top_k
        self.tie_threshold, self.rank_margin = tie_threshold, rank_margin
        self.embeddings = torch.zeros(capacity, dim, device=device)
        self.predictions = torch.zeros(capacity, device=device)
        self.predictions_cpu = np.zeros(capacity, dtype=np.float32)
        self.entities = np.full(capacity, -1, dtype=np.int64)
        self.steps = np.full(capacity, -1, dtype=np.int64)
        self.ptr = 0
        self.slots: dict[int, int] = {}
        self.context_slots: dict[int, set[int]] = {}
        order = np.argsort(self.contexts, kind="stable")
        groups, starts = np.unique(self.contexts[order], return_index=True)
        self.pool = {
            int(group): part
            for group, part in zip(groups, np.split(order, starts[1:]))
            if group >= 0
        }

    def select(
        self,
        rows: np.ndarray,
        predictions: np.ndarray,
        *,
        hard: bool,
        rng: np.random.Generator,
    ) -> HistorySelection:
        """Anchor support depends only on metadata, shared across all conditions."""
        qparts, mparts = [], []
        counts = np.zeros(len(rows), dtype=np.int64)
        total_candidates = 0
        for query, entity in enumerate(rows):
            candidates = np.asarray(
                sorted(self.context_slots.get(int(self.contexts[entity]), ())),
                dtype=np.int64,
            )
            if not len(candidates) or self.contexts[entity] < 0:
                continue
            candidates = candidates[
                self.ligands[self.entities[candidates]] != self.ligands[entity]
            ]
            count = min(self.top_k, len(candidates))
            if not count:
                continue
            counts[query] = count
            total_candidates += len(candidates)
            if hard:
                truth = self.labels[entity] - self.labels[self.entities[candidates]]
                prediction = predictions[query] - self.predictions_cpu[candidates]
                violation = np.where(
                    np.abs(truth) >= self.tie_threshold,
                    np.maximum(
                        0, self.rank_margin - np.where(truth >= 0, 1, -1) * prediction
                    ),
                    0,
                )
                hardness = np.abs(prediction - truth) + violation
                # Stable tie breaking uses ascending memory slot.
                chosen = candidates[np.argsort(-hardness, kind="stable")[:count]]
            else:
                chosen = rng.choice(candidates, size=count, replace=False)
            qparts.append(np.full(count, query, dtype=np.int64))
            mparts.append(chosen)
        empty = np.empty(0, dtype=np.int64)
        return HistorySelection(
            np.concatenate(qparts) if qparts else empty,
            np.concatenate(mparts) if mparts else empty,
            counts,
            total_candidates,
        )

    def sample_full_pool(
        self, rows: np.ndarray, counts: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        parts = []
        for entity, count in zip(rows, counts):
            if not count:
                continue
            candidates = self.pool[int(self.contexts[entity])]
            candidates = candidates[self.ligands[candidates] != self.ligands[entity]]
            if len(candidates) < count:
                raise ValueError("full pool cannot match the historical pair count")
            parts.append(rng.choice(candidates, size=int(count), replace=False))
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)

    @torch.no_grad()
    def enqueue(
        self,
        rows: np.ndarray,
        embeddings: torch.Tensor,
        predictions: torch.Tensor,
        step: int,
    ) -> None:
        """Deduplicate within batch and update occupied tensor slots in one copy."""
        last = {
            int(entity): index
            for index, entity in enumerate(rows)
            if self.contexts[entity] >= 0
        }
        batch_positions, positions = [], []
        for entity, batch_position in sorted(last.items(), key=lambda item: item[1]):
            slot = self.slots.get(entity)
            if slot is None:
                slot = self.ptr
                old = int(self.entities[slot])
                if old >= 0:
                    self.slots.pop(old)
                    self.context_slots[int(self.contexts[old])].discard(slot)
                self.entities[slot] = entity
                self.slots[entity] = slot
                self.context_slots.setdefault(int(self.contexts[entity]), set()).add(
                    slot
                )
                self.ptr = (self.ptr + 1) % self.capacity
            self.steps[slot] = step
            batch_positions.append(batch_position)
            positions.append(slot)
        # When capacity is smaller than a batch, only the final write to a slot survives.
        final = {slot: batch for slot, batch in zip(positions, batch_positions)}
        if not final:
            return
        positions, batch_positions = list(final), list(final.values())
        device = self.embeddings.device
        ix = torch.tensor(positions, device=device)
        bx = torch.tensor(batch_positions, device=device)
        self.embeddings.index_copy_(0, ix, embeddings.detach().index_select(0, bx))
        values = predictions.detach().index_select(0, bx)
        self.predictions.index_copy_(0, ix, values)
        self.predictions_cpu[positions] = values.cpu().numpy()

    def state_dict(self) -> dict[str, Any]:
        return {
            "entities": self.entities.copy(),
            "steps": self.steps.copy(),
            "ptr": self.ptr,
            "predictions": self.predictions.detach().cpu(),
            "embeddings": self.embeddings.detach().cpu(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if (
            len(state["entities"]) != self.capacity
            or state["embeddings"].shape != self.embeddings.shape
        ):
            raise ValueError("history shape changed at resume")
        self.entities = np.asarray(state["entities"], dtype=np.int64).copy()
        self.steps = np.asarray(state["steps"], dtype=np.int64).copy()
        present = self.entities[self.entities >= 0]
        if (
            len(np.unique(present)) != len(present)
            or (present >= len(self.labels)).any()
        ):
            raise ValueError("invalid history entities at resume")
        self.ptr = int(state["ptr"])
        self.embeddings.copy_(state["embeddings"].to(self.embeddings.device))
        self.predictions.copy_(state["predictions"].to(self.predictions.device))
        self.predictions_cpu = state["predictions"].cpu().numpy().copy()
        self.slots = {
            int(entity): slot
            for slot, entity in enumerate(self.entities)
            if entity >= 0
        }
        self.context_slots = {}
        for entity, slot in self.slots.items():
            self.context_slots.setdefault(int(self.contexts[entity]), set()).add(slot)
