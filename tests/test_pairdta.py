"""Lightweight CPU checks using the bundled example and small fixtures."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
import torch
from pairdta.assets import extract, digest
from pairdta.evaluate import demo
from pairdta.history import AssayHistory
from pairdta.losses import masked_rank_loss
from pairdta.metrics import concordance_index, point_metrics
from pairdta.model import PairDTA, predict
from pairdta.refit import TaskBatches
from pairdta.train import unique_random_indices


class Tests(unittest.TestCase):
    def test_snapshot(self):
        with contextlib.redirect_stdout(io.StringIO()):
            demo()

    def test_shapes_swap_gradient(self):
        torch.manual_seed(42)
        model = PairDTA().eval()

        def x():
            return {
                "drug_embedding": torch.randn(3, 2048),
                "protein_embedding": torch.randn(3, 2560),
            }

        a, b = x(), x()
        ab = model.forward_pairs(a, b)
        ba = model.forward_pairs(b, a)
        for k in ("score_delta", "delta_pred"):
            self.assertEqual(ab[k].shape, (3,))
            torch.testing.assert_close(ab[k], -ba[k])
        ab["score_delta"].sum().backward()
        self.assertIsNotNone(model.drug_encoder.adapter[0].weight.grad)
        with self.assertRaises(ValueError):
            predict(model, np.zeros((3, 2048)), np.zeros((2, 2560)))

    def test_ties(self):
        logits = torch.tensor([0.0, 2.0], requires_grad=True)
        loss = masked_rank_loss(logits, torch.tensor([-1, 1]))
        loss.backward()
        self.assertEqual(float(logits.grad[0]), 0.0)
        self.assertLess(float(logits.grad[1]), 0.0)
        self.assertEqual(concordance_index([1, 1, 2], [1, 2, 2]), 0.75)
        frame = pd.DataFrame(
            {"target_group_id": ["a", "a", "b", "b"], "label": [1, 2, 3, 3]}
        )
        self.assertEqual(
            point_metrics(frame, np.zeros(4))["fixed_macro_target_spearman"], 0.0
        )

    def test_train_boundary(self):
        frame = pd.DataFrame({"split": ["train", "test"]})
        with self.assertRaises(ValueError):
            TaskBatches(frame, None, None, np.array([1]), torch.device("cpu"))
        ids = unique_random_indices(np.random.default_rng(42), 128, 128)
        self.assertEqual(len(set(ids)), 128)

    def test_reference_history(self):
        history = AssayHistory(
            np.array([0, 1, 0, 0]),
            np.array([1, 2, 3, 1]),
            np.zeros(4, dtype="float32"),
            capacity=4,
            dim=2,
            device=torch.device("cpu"),
        )
        history.enqueue(np.array([0, 1, 2]), torch.zeros(3, 2), torch.zeros(3), 1)
        sel = history.select(
            np.array([3]), np.zeros(1), hard=False, rng=np.random.default_rng(42)
        )
        np.testing.assert_array_equal(history.entities[sel.memory_positions], [2])

    def test_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.zip"
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("../other", b"bad")
            with self.assertRaises(ValueError):
                extract(path, {"expected": digest(path)})


if __name__ == "__main__":
    unittest.main()
