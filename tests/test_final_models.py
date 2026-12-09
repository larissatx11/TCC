import copy
import json
import tempfile
import unittest
from pathlib import Path

from cimt_experiment.final_models import select_candidates, completed_checkpoints, digest


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "cross_validation": {"n_repeats": 1, "n_splits": 2},
            "training": {"grid": {"learning_rate": [0.001, 0.01], "batch_size": [8], "weight_decay": [0.0]}},
        }
        self.rows = [dict(run_id="abc", model_tag="net", strategy="full", repeat_index=0,
                          fold_index=fold, learning_rate=lr, batch_size=8, weight_decay=0,
                          validation_auc=auc, validation_loss=0.1, test_auc=1-auc)
                     for lr, auc in [(0.001, 0.8), (0.01, 0.9)] for fold in range(2)]
        self.folds = [dict(run_id="abc", model_tag="net", strategy="full", repeat_index=0,
                           fold_index=fold, selected_learning_rate=0.01, selected_batch_size=8,
                           selected_weight_decay=0, selected_validation_auc=0.9, auc_roc=0.1)
                      for fold in range(2)]

    def select(self, rows=None, folds=None):
        return select_candidates(self.rows if rows is None else rows, self.config, "net", "full",
                                 self.folds if folds is None else folds)

    def test_validation_not_test_selects_candidate(self):
        run, ranking = self.select()
        self.assertEqual(run, "abc")
        self.assertEqual(ranking[0]["hyperparameters"]["learning_rate"], 0.01)
        self.assertEqual(ranking[0]["folds"], 2)
        self.assertEqual(ranking[0]["selection_count"], 2)
        for row in self.folds:
            row["auc_roc"] = 1
        self.assertEqual(self.select()[1], ranking)

    def test_incomplete_duplicate_mixed_and_nan_rejected(self):
        mixed = copy.deepcopy(self.rows)
        mixed[0]["run_id"] = "other"
        invalid = copy.deepcopy(self.rows)
        invalid[0]["validation_auc"] = float("nan")
        wrong_fold = copy.deepcopy(self.rows)
        wrong_fold[0]["fold_index"] = 3
        for rows in [self.rows[:-1], self.rows + [self.rows[0]], mixed, invalid, wrong_fold]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.select(rows=rows)

    def test_tie_breaks_by_loss_then_parameters(self):
        for row in self.rows:
            row["validation_auc"] = 0.8
        for row in self.folds:
            row["selected_validation_auc"] = 0.8
        self.folds[0]["selected_learning_rate"] = 0.001
        _, ranking = self.select()
        self.assertEqual(ranking[0]["selection_count"], 1)
        self.assertEqual(ranking[0]["hyperparameters"]["learning_rate"], 0.001)
        self.rows[2]["validation_loss"] = 0.01
        _, ranking = self.select()
        self.assertEqual(ranking[0]["hyperparameters"]["learning_rate"], 0.01)

    def test_frequency_wins_even_with_lower_mean_auc(self):
        self.config["cross_validation"]["n_splits"] = 3
        self.rows = []
        self.folds = []
        for fold, (a, b) in enumerate([(0.81, 0.80), (0.81, 0.80), (0.60, 0.99)]):
            for lr, auc in [(0.001, a), (0.01, b)]:
                self.rows.append(dict(run_id="abc", model_tag="net", strategy="full", repeat_index=0,
                                      fold_index=fold, learning_rate=lr, batch_size=8, weight_decay=0,
                                      validation_auc=auc, validation_loss=0.1))
            self.folds.append(dict(run_id="abc", model_tag="net", strategy="full", repeat_index=0,
                                   fold_index=fold, selected_learning_rate=0.001 if a > b else 0.01,
                                   selected_batch_size=8, selected_weight_decay=0,
                                   selected_validation_auc=max(a, b)))
        _, ranking = self.select()
        self.assertEqual(ranking[0]["hyperparameters"]["learning_rate"], 0.001)
        self.assertEqual(ranking[0]["selection_count"], 2)
        self.assertLess(ranking[0]["mean_validation_auc"], ranking[1]["mean_validation_auc"])

    def test_frequency_tie_uses_mean_auc_over_all_folds(self):
        self.rows[0]["validation_auc"] = 0.95
        self.rows[1]["validation_auc"] = 0.5
        self.folds[0]["selected_learning_rate"] = 0.001
        self.folds[0]["selected_validation_auc"] = 0.95
        _, ranking = self.select()
        self.assertEqual(ranking[0]["selection_count"], 1)
        self.assertEqual(ranking[0]["hyperparameters"]["learning_rate"], 0.01)

    def test_missing_duplicate_inconsistent_or_wrong_run_winners_rejected(self):
        wrong_run = copy.deepcopy(self.folds)
        wrong_run[0]["run_id"] = "other"
        wrong_score = copy.deepcopy(self.folds)
        wrong_score[0]["selected_validation_auc"] = float("nan")
        not_best = copy.deepcopy(self.folds)
        not_best[0].update(selected_learning_rate=0.001, selected_validation_auc=0.8)
        for folds in [self.folds[:-1], self.folds + [self.folds[0]], wrong_run, wrong_score, not_best]:
            with self.subTest(folds=folds), self.assertRaises(ValueError):
                self.select(folds=folds)

    def test_benchmark_manifest_rejects_corrupted_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                completed_checkpoints(directory)
            checkpoint = directory / "net_full.pt"
            checkpoint.write_bytes(b"test checkpoint")
            (directory / "net_full.selection.json").write_text(json.dumps({
                "selection_id": "id", "model_tag": "net", "strategy": "full", "checkpoint": checkpoint.name,
            }))
            (directory / "net_full.completed.json").write_text(json.dumps({
                "selection_id": "id", "sha256": digest(checkpoint),
            }))
            self.assertEqual(completed_checkpoints(directory), {("net", "full"): checkpoint})
            checkpoint.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                completed_checkpoints(directory)


if __name__ == "__main__":
    unittest.main()
