import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from cimt_experiment.inference_benchmark import _select_cases, _stats, benchmark_application


class ApplicationBenchmarkTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.config = {
            "_root": str(self.root),
            "paths": {"metadata": "records.json", "raw_images": "images", "resultados": "results"},
            "preprocessing": {"selected_pipeline": "C_clahe_rgb"},
        }
        image_dir = self.root / "images"
        image_dir.mkdir()
        records = {}
        for i in range(4):
            right, left = f"{i}_right.png", f"{i}_left.png"
            records[f"private-id-{i}"] = {
                "right_eye": right, "left_eye": left, "age": 0.5, "True_age": 50,
                "gender": 0, "thickness": 1.0, "label": 1,
            }
            for file in (right, left):
                (image_dir / file).write_bytes(b"mock image")
        (self.root / "records.json").write_text(json.dumps(records), encoding="utf-8")

    def test_stats_preserve_scale_and_compute_interpolated_p95(self):
        values = _stats([10, 1, 2], "forward")
        self.assertAlmostEqual(values["forward_mean_ms"], 13 / 3)
        self.assertEqual(values["forward_median_ms"], 2)
        self.assertAlmostEqual(values["forward_p95_ms"], 9.2)
        self.assertIsNone(_stats([1], "forward")["forward_sd_ms"])

    def test_missing_input_is_reported_before_run(self):
        with self.assertRaisesRegex(FileNotFoundError, "checkpoint"):
            benchmark_application(self.config, {("a", "full"): self.root / "missing.pt"})
        (self.root / "images" / "0_left.png").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Par de imagens brutas ausente"):
            _select_cases(self.config, patients=4, seed=42)
        self.assertFalse((self.root / "results").exists())

    def test_same_cases_across_models_and_output_is_separate(self):
        checkpoint_paths = {
            (tag, "full"): self.root / f"{tag}.pt" for tag in ("a", "b")
        }
        for path in checkpoint_paths.values():
            path.write_bytes(b"mock checkpoint")
        torch = SimpleNamespace(
            device=lambda name: SimpleNamespace(type=name),
            __version__="mock",
            get_num_threads=lambda: 2,
        )
        preprocessing = SimpleNamespace(preprocessing_settings=lambda config: {"clahe_mode": "rgb"})
        observed = []

        def measure(config, settings, spec, checkpoint, cases, warmups, device):
            ids = [record.patient_id for _, record, _ in cases]
            observed.append((spec, ids))
            return [
                {"case": number, "forward_ms": float(number), "server_ms": float(number + 3)}
                for number, _, _ in cases
            ], None

        with patch.dict(sys.modules, {
            "torch": torch, "cimt_experiment.preprocessing": preprocessing,
        }), patch("cimt_experiment.inference_benchmark._measure_round", side_effect=measure):
            output = benchmark_application(
                self.config, checkpoint_paths, patients=3, rounds=2, warmups=1,
                seed=42, device_name="cpu", log=lambda message: None,
            )

        self.assertEqual(observed[0][1], observed[1][1])
        self.assertEqual(observed[2][1], observed[3][1])
        self.assertEqual(set(observed[0][1]), set(observed[2][1]))
        self.assertEqual(observed[0][0], observed[3][0])
        data = (output / "measurements.csv").read_text(encoding="utf-8")
        self.assertNotIn("private-id", data)
        self.assertEqual(len(list(csv.DictReader(data.splitlines()))), 12)
        with (output / "summary.csv").open(encoding="utf-8") as stream:
            summary = list(csv.DictReader(stream))
        self.assertEqual(len(summary), 2)
        self.assertEqual(summary[0]["measurements"], "6")
        self.assertEqual(summary[0]["server_median_ms"], "5.0")
        self.assertEqual(summary[0]["gpu_peak_allocated_mib"], "")
        protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
        self.assertEqual(protocol["batch_patients"], 1)
        self.assertEqual(protocol["seed"], 42)
        self.assertEqual(protocol["schema_version"], 2)
        self.assertEqual(json.loads((output / "status.json").read_text())["status"], "completed")
        self.assertIn("cudnn_benchmark", protocol)
        self.assertGreater(protocol["checkpoints"][0]["checkpoint_mib"], 0)
        self.assertEqual(output.parent.name, "inference_application_benchmark")

    def test_failed_session_preserves_completed_rounds_without_success_status(self):
        paths = {(tag, "full"): self.root / f"{tag}.pt" for tag in ("a", "b")}
        for path in paths.values():
            path.write_bytes(b"mock")
        torch = SimpleNamespace(device=lambda name: SimpleNamespace(type=name))
        preprocessing = SimpleNamespace(preprocessing_settings=lambda config: {})
        completed = ([{"case": 1, "forward_ms": 1.0, "server_ms": 2.0}], None)
        with patch.dict(sys.modules, {"torch": torch, "cimt_experiment.preprocessing": preprocessing}), \
                patch("cimt_experiment.inference_benchmark._measure_round",
                      side_effect=[completed, RuntimeError("falha simulada")]):
            with self.assertRaisesRegex(RuntimeError, "falha simulada"):
                benchmark_application(self.config, paths, patients=1, rounds=1,
                                      warmups=1, device_name="cpu", log=lambda msg: None)
        sessions = list((self.root / "results/inference_application_benchmark").iterdir())
        self.assertEqual(len(sessions), 1)
        self.assertTrue((sessions[0] / "measurements.csv").exists())
        self.assertTrue((sessions[0] / "round_summary.csv").exists())
        self.assertNotEqual(json.loads((sessions[0] / "status.json").read_text())["status"], "completed")
        self.assertFalse((sessions[0] / "summary.csv").exists())


if __name__ == "__main__":
    unittest.main()
