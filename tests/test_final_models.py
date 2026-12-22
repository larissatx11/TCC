import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

from cimt_experiment.final_models import (
    select_candidates, completed_checkpoints, digest, ensure_final_checkpoints, execute_plan,
)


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


class MissingCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.output = self.root / "weights"
        self.output.mkdir()
        self.config = {"_root": str(self.root), "_config_path": str(self.root / "config.yaml")}
        self.sources = {}
        for strategy in ("full", "partial"):
            directory = self.root / strategy
            directory.mkdir()
            (directory / "fold_metrics.csv").write_text(
                f"run_id,model_tag,strategy\nrun,net,{strategy}\n", encoding="utf-8")
            self.sources[("net", strategy)] = directory

    def entry(self, strategy):
        return {"model_tag": "net", "strategy": strategy, "checkpoint": f"net_{strategy}.pt",
                "source_run_id": "run", "selection_id": f"id_{strategy}",
                "project_root": str(self.root), "hyperparameters": {},
                "frequency_tie": False, "selection_count": 2, "selection_folds": 2,
                "ranking": [{"mean_validation_auc": 0.8}]}

    def save_complete(self, strategy):
        entry = self.entry(strategy)
        path = self.output / entry["checkpoint"]
        path.write_bytes(b"trained weights fixture")
        path.with_suffix(".selection.json").write_text(json.dumps(entry))
        path.with_suffix(".completed.json").write_text(json.dumps({
            "selection_id": entry["selection_id"], "sha256": digest(path)}))
        path.with_suffix(".json").write_text(json.dumps({
            "weights_trained": True, "model_settings": {"tag": "net"}, "strategy": strategy,
            "selection_provenance": {"selection_id": entry["selection_id"]}}))
        return path

    def ensure(self):
        return ensure_final_checkpoints(self.config, self.output, self.sources)

    def test_only_missing_configuration_is_planned_and_trained(self):
        existing = self.save_complete("full")
        before = existing.read_bytes(), existing.stat().st_mtime_ns
        with patch("cimt_experiment.final_models.build_plan", return_value={"net_partial": self.entry("partial")}) as plan:
            with patch("cimt_experiment.final_models.execute_plan", side_effect=lambda *a, **k: self.save_complete("partial")) as train:
                result = self.ensure()
        plan.assert_called_once_with(self.config, [self.sources[("net", "partial")]], ["net"], ["partial"])
        self.assertEqual(set(result), set(self.sources))
        self.assertEqual(before, (existing.read_bytes(), existing.stat().st_mtime_ns))
        self.assertEqual(set(train.call_args.args[0]), {"net_partial"})

    def test_all_complete_never_replans_or_retrains(self):
        self.save_complete("full")
        self.save_complete("partial")
        with patch("cimt_experiment.final_models.build_plan") as plan, patch("cimt_experiment.final_models.execute_plan") as train:
            self.assertEqual(set(self.ensure()), set(self.sources))
        plan.assert_not_called()
        train.assert_not_called()

    def test_incomplete_and_corrupted_artifacts_are_preserved(self):
        path = self.output / "net_full.pt"
        path.write_bytes(b"only copy")
        with patch("cimt_experiment.final_models.execute_plan") as train:
            with self.assertRaises(FileExistsError):
                self.ensure()
            self.assertEqual(path.read_bytes(), b"only copy")
            self.save_complete("full")
            path.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                self.ensure()
            self.assertEqual(path.read_bytes(), b"corrupt")
        train.assert_not_called()

    def test_mismatched_source_or_metadata_blocks_training(self):
        path = self.save_complete("full")
        meta_path = path.with_suffix(".json")
        meta = json.loads(meta_path.read_text())
        meta["weights_trained"] = False
        meta_path.write_text(json.dumps(meta))
        with self.assertRaises(ValueError):
            self.ensure()
        self.save_complete("full")
        (self.sources[("net", "full")] / "fold_metrics.csv").write_text(
            "run_id,model_tag,strategy\nother,net,full\n")
        with self.assertRaises(ValueError):
            self.ensure()

    def test_all_missing_plans_validated_before_training(self):
        with patch("cimt_experiment.final_models.build_plan", side_effect=[
            {"net_full": self.entry("full")}, ValueError("incomplete trials")
        ]), patch("cimt_experiment.final_models.execute_plan") as train:
            with self.assertRaisesRegex(ValueError, "incomplete trials"):
                self.ensure()
        train.assert_not_called()
        self.assertFalse(list(self.output.glob("*.pt")))

    def test_worker_failure_releases_lock_without_completion_receipt(self):
        process = Mock(stdout=["training failed\n"])
        process.wait.return_value = 1
        process.poll.return_value = 1
        with patch("cimt_experiment.final_models.subprocess.Popen", return_value=process):
            with self.assertRaisesRegex(RuntimeError, "Falha em net_full"):
                execute_plan({"net_full": self.entry("full")}, self.output,
                             self.config["_config_path"], "cuda:0", execute=True)
        self.assertFalse((self.output / ".final_models.lock").exists())
        self.assertFalse((self.output / "net_full.completed.json").exists())
        self.assertIn("training failed", (self.output / "net_full.log").read_text())

    def test_checkpoint_filter_ignores_unselected_receipts(self):
        path = self.save_complete("full")
        (self.output / "unselected_full.completed.json").write_text("invalid json")
        self.assertEqual(completed_checkpoints(self.output, {("net", "full")}), {("net", "full"): path})
        self.assertEqual(completed_checkpoints(self.output, {("net", "partial")}, allow_empty=True), {})


if __name__ == "__main__":
    unittest.main()
