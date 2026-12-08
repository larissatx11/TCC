from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

from PIL import Image

from cimt_experiment.cad_report import build_analysis_pdf


LOGO = Path(__file__).resolve().parents[1] / "apps" / "cad" / "logo" / "logo-roxo.png"


@unittest.skipUnless(importlib.util.find_spec("reportlab"), "Reporte PDF requer reportlab")
class ReportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.right = Image.new("RGB", (64, 80), "#965438")
        self.left = Image.new("RGB", (80, 64), "#803D2A")

    def report(self, strategy: str | None, score: float, trained: bool) -> bytes:
        return build_analysis_pdf(
            self.right, self.left, model_tag="mobilenetv3_small",
            strategy=strategy, score=score, weights_trained=trained, logo_path=LOGO,
        )

    def test_builds_reports_for_initial_and_trained_weights(self) -> None:
        for strategy, trained in ((None, False), ("full", True)):
            with self.subTest(strategy=strategy):
                pdf = self.report(strategy, 0.874, trained)
                self.assertTrue(pdf.startswith(b"%PDF-"))
                self.assertTrue(pdf.rstrip().endswith(b"%%EOF"))

    def test_rejects_invalid_scores(self) -> None:
        for score in (-0.1, 1.1, float("nan")):
            with self.subTest(score=score), self.assertRaisesRegex(ValueError, "entre 0 e 1"):
                self.report(None, score, False)


if __name__ == "__main__":
    unittest.main()
