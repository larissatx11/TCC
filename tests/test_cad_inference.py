from __future__ import annotations

import importlib.util
import os
import runpy
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from cimt_experiment.cad_checkpoint import write_initial_checkpoint
from cimt_experiment.cad_inference import (
    INITIAL_MODEL,
    CADInputError,
    CADModelError,
    _decode_image,
    _resolve_device,
    cimt_class_label,
    load_predictor,
    prepare_case,
)
from cimt_experiment.config import load_config, model_config


ROOT = Path(__file__).resolve().parents[1]
MODEL_DEPS = all(
    importlib.util.find_spec(name) is not None for name in ("torch", "torchvision", "cv2", "timm")
)


def image_bytes(color: tuple[int, int, int], file_format: str = "PNG") -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (24, 18), color).save(buffer, format=file_format)
    return buffer.getvalue()


class InputTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config(ROOT / "config.yaml")
        self.right = image_bytes((70, 45, 30))
        self.left = image_bytes((25, 80, 65), "JPEG")

    def test_decode_png_and_jpeg(self) -> None:
        self.assertEqual(_decode_image(self.right, "OD").size, (24, 18))
        self.assertEqual(_decode_image(self.left, "OE").mode, "RGB")

    def test_classification_at_experiment_threshold(self) -> None:
        self.assertEqual(cimt_class_label(0.499), "CIMT não espessada")
        self.assertEqual(cimt_class_label(0.5), "CIMT espessada")
        with self.assertRaises(ValueError):
            cimt_class_label(float("nan"))

    def test_rejects_unsupported_or_corrupt_image(self) -> None:
        for bad in (b"bad file", image_bytes((70, 45, 30), "GIF")):
            with self.subTest(contents=bad[:8]), self.assertRaisesRegex(CADInputError, "OE"):
                _decode_image(bad, "OE")

    def test_rejects_image_exceeding_byte_or_pixel_limit(self) -> None:
        with patch("cimt_experiment.cad_inference.MAX_IMAGE_BYTES", 1):
            with self.assertRaisesRegex(CADInputError, "12 MB"):
                _decode_image(self.right, "OD")
        with patch("cimt_experiment.cad_inference.MAX_IMAGE_PIXELS", 1):
            with self.assertRaisesRegex(CADInputError, "megapixels"):
                _decode_image(self.right, "OD")

    def test_rejects_invalid_demographics_and_missing_pair(self) -> None:
        for age, gender, expected in (
            (None, 1, "idade"), (-1, 1, "idade"), (float("inf"), 1, "idade"),
            (float("nan"), 1, "idade"), (60, None, "gênero"),
        ):
            with self.subTest(age=age, gender=gender), self.assertRaisesRegex(CADInputError, expected):
                prepare_case(self.config, self.right, self.left, age, gender)
        with self.assertRaisesRegex(CADInputError, "esquerdo"):
            prepare_case(self.config, self.right, b"", 60, 1)
        with self.assertRaisesRegex(CADInputError, "idênticas"):
            prepare_case(self.config, self.right, self.right, 60, 1)


class DeviceTests(unittest.TestCase):
    def test_deploy_rejects_untrained_weights_before_building_model(self) -> None:
        def no_build(*args, **kwargs):
            self.fail("A aplicação não deve construir o modelo não treinado no deploy.")

        initial = {
            "model_settings": {"tag": INITIAL_MODEL},
            "model_state": {"weight": object()},
            "strategy": None,
            "weights_trained": False,
        }
        modules = {
            "torch": SimpleNamespace(
                device=lambda name: SimpleNamespace(type=name),
                load=lambda *args, **kwargs: initial,
            ),
            "cimt_experiment.models": SimpleNamespace(build_model=no_build),
            "cimt_experiment.preprocessing": SimpleNamespace(preprocessing_settings=lambda _: {}),
        }
        with patch.dict(sys.modules, modules):
            with self.assertRaisesRegex(CADModelError, "exige um modelo treinado"):
                load_predictor({}, Path("initial.pt"), require_trained=True)

    def test_cpu_and_gpu_selection_without_silent_fallback(self) -> None:
        def device(name, index=None):
            kind, _, value = name.partition(":")
            return SimpleNamespace(type=kind, index=int(value) if value else index)

        cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1)
        fake_torch = SimpleNamespace(device=device, cuda=cuda)
        with patch.dict(sys.modules, {"torch": fake_torch}):
            self.assertEqual(_resolve_device("cpu").type, "cpu")
            self.assertEqual(_resolve_device("cuda").index, 0)
            self.assertEqual(_resolve_device("cuda:0").type, "cuda")
            with self.assertRaisesRegex(CADModelError, "cuda:1 não está disponível"):
                _resolve_device("cuda:1")
            with self.assertRaisesRegex(CADModelError, "apenas CPU ou CUDA"):
                _resolve_device("mps")
            cuda.is_available = lambda: False
            with self.assertRaisesRegex(CADModelError, "cuda:0 não está disponível"):
                _resolve_device("cuda:0")


@unittest.skipUnless(MODEL_DEPS, "PyTorch, Torchvision, OpenCV e timm ausentes")
class ModelTests(unittest.TestCase):
    def setUp(self) -> None:
        import torch

        self.torch = torch
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        self.config = load_config(ROOT / "config.yaml")
        self.case = prepare_case(
            self.config, image_bytes((100, 45, 20)), image_bytes((30, 80, 70)), 60, 1,
        )
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.checkpoint = write_initial_checkpoint(self.config, Path(directory.name) / "initial.pt")

    def test_normalization_and_deterministic_frozen_checkpoint(self) -> None:
        size = self.config["data"]["image_size"]
        self.assertEqual(tuple(self.case.right.shape), (1, 3, size, size))
        self.assertEqual(tuple(self.case.left.shape), (1, 3, size, size))
        torch = self.torch
        self.assertTrue(torch.allclose(self.case.demographics, torch.tensor([[47 / 73, 0., 1.]])))
        rng_before = torch.random.get_rng_state()
        a = load_predictor(self.config, self.checkpoint)
        b = load_predictor(self.config, self.checkpoint)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_before))
        self.assertFalse(a.weights_trained)
        self.assertFalse(a.model.training)
        self.assertFalse(any(p.requires_grad for p in a.model.parameters()))
        first = a.positive_score(self.case)
        self.assertTrue(0 <= first <= 1)
        self.assertAlmostEqual(first, b.positive_score(self.case))
        with self.assertRaisesRegex(CADModelError, "exige um modelo treinado"):
            load_predictor(self.config, self.checkpoint, require_trained=True)
        with self.assertRaises(FileExistsError):
            write_initial_checkpoint(self.config, self.checkpoint)

    def test_accepts_external_ages_without_clipping(self) -> None:
        age_min = self.config["data"]["age_min"]
        age_max = self.config["data"]["age_max"]
        for age in (0, age_max + 30.5):
            with self.subTest(age=age):
                case = prepare_case(
                    self.config, image_bytes((100, 45, 20)), image_bytes((30, 80, 70)), age, 1,
                )
                normalized = (age - age_min) / (age_max - age_min)
                self.assertAlmostEqual(case.demographics[0, 0].item(), normalized, places=6)
                self.assertGreaterEqual(
                    load_predictor(self.config, self.checkpoint).positive_score(case), 0,
                )

    def test_checkpoint_executes_on_gpu_when_available(self) -> None:
        if not self.torch.cuda.is_available():
            self.skipTest("GPU CUDA ausente")
        predictor = load_predictor(self.config, self.checkpoint, device_name="cuda:0")
        self.assertEqual(next(predictor.model.parameters()).device.type, "cuda")
        self.assertTrue(0 <= predictor.positive_score(self.case) <= 1)

    def test_legacy_checkpoint_roundtrip_and_errors_without_fallback(self) -> None:
        initial = load_predictor(self.config, self.checkpoint)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "test.pt"
            with self.assertRaisesRegex(CADModelError, "Não foi possível abrir"):
                load_predictor(self.config, checkpoint)
            payload = {
                "model_settings": model_config(self.config, INITIAL_MODEL),
                "model_state": initial.model.state_dict(),
                "strategy": "partial",
                **self.config["data"],
            }
            self.torch.save(payload, checkpoint)
            loaded = load_predictor(self.config, checkpoint, require_trained=True)
            self.assertEqual(loaded.strategy, "partial")
            self.assertTrue(loaded.weights_trained)
            self.assertAlmostEqual(loaded.positive_score(self.case), initial.positive_score(self.case))
            payload["age_max"] = 99
            self.torch.save(payload, checkpoint)
            with self.assertRaisesRegex(CADModelError, "age_max"):
                load_predictor(self.config, checkpoint)


@unittest.skipUnless(importlib.util.find_spec("streamlit") is not None, "Streamlit ausente")
class StreamlitTests(unittest.TestCase):
    def test_analysis_form_and_missing_checkpoint(self) -> None:
        from streamlit.testing.v1 import AppTest

        app_path = str(ROOT / "apps" / "cad" / "app.py")
        # Exige só um caminho existente; a primeira submissão está sem imagens
        # e, por isso, não tenta carregar o arquivo como checkpoint.
        values = {key: str(ROOT / "config.yaml") for key in ("CIMT_CAD_CHECKPOINT", "CIMT_CAD_CONFIG")}
        with patch.dict(os.environ, values):
            app = AppTest.from_file(app_path).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.title[0].value, "Nova análise")
            self.assertEqual(
                [heading.value for heading in app.subheader],
                ["Dados do paciente", "Retinografias bilaterais"],
            )
            self.assertFalse(app.metric)
            app.button[0].click().run()
            self.assertIn("uma imagem para cada olho", app.error[0].value)
        with tempfile.TemporaryDirectory() as directory:
            values["CIMT_CAD_CHECKPOINT"] = str(Path(directory) / "missing.pt")
            with patch.dict(os.environ, values):
                app = AppTest.from_file(app_path).run()
                self.assertFalse(app.exception)
                self.assertIn("Não foi possível disponibilizar o modelo", app.error[0].value)

    def test_sidebar_navigation(self) -> None:
        import streamlit as st

        app_path = str(ROOT / "apps" / "cad" / "app.py")
        app = runpy.run_path(app_path)
        analysis = SimpleNamespace(title="Nova análise", url_path="")
        about = SimpleNamespace(title="Sobre", url_path="sobre")
        with patch.object(st, "page_link") as link, patch.object(st, "html") as html:
            app["_sidebar"](analysis, about, about)
            self.assertEqual([call.args[0] for call in link.call_args_list], [analysis, about])
            self.assertFalse(any("?pagina=" in str(call) for call in html.call_args_list))

    def test_about_explains_training_reference_and_result(self) -> None:
        import streamlit as st

        app = runpy.run_path(str(ROOT / "apps" / "cad" / "app.py"))
        with (
            patch.object(st, "html") as html,
            patch.object(st, "container"),
            patch.object(st, "title"),
            patch.object(st, "header") as header,
            patch.object(st, "markdown") as markdown,
        ):
            app["_about"]()
        self.assertIn("arteria-brand--hero", html.call_args.args[0])
        self.assertEqual([call.args[0] for call in header.call_args_list], [
            "O projeto de TCC", "O que é espessamento carotídeo?",
            "Quais exames foram usados no estudo?", "Como o Arteria analisa as imagens?",
            "Limites e privacidade", "Referências",
        ])
        content = "\n".join(call.args[0] for call in markdown.call_args_list)
        self.assertIn("**0,9 mm**", content)
        self.assertIn(f"**{app['CLASSIFICATION_THRESHOLD']:.0%}**", content)
        self.assertIn("o que não descarta a condição", content)
        self.assertIn(app["SCORE_NOTE"], content)


if __name__ == "__main__":
    unittest.main()
