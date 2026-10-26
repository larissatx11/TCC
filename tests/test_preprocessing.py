import numpy as np

from cimt_experiment.preprocessing import preprocess_array, preprocessing_settings


def _settings(mode: str) -> dict:
    return {
        "threshold": 10,
        "crop_margin": 0.01,
        "clahe_clip_limit": 2.0,
        "clahe_tile_grid": [8, 8],
        "clahe_mode": mode,
        "image_size": 16,
    }


def test_preprocessing_variants_keep_expected_shape_and_dtype() -> None:
    image = np.zeros((24, 24, 3), dtype=np.uint8)
    image[2:22, 2:22] = [80, 120, 160]

    for mode in ("none", "green", "rgb"):
        output = preprocess_array(image, _settings(mode))
        assert output.shape == (16, 16, 3)
        assert output.dtype == np.uint8


def test_preprocessing_rejects_unknown_clahe_mode() -> None:
    image = np.full((16, 16, 3), 100, dtype=np.uint8)
    settings = _settings("unknown")

    try:
        preprocess_array(image, settings)
    except ValueError as error:
        assert "clahe_mode" in str(error)
    else:
        raise AssertionError("Um modo CLAHE desconhecido deveria falhar.")


def test_preprocessing_settings_defaults_to_selected_rgb_pipeline() -> None:
    """Configurações antigas sem clahe_mode também seguem o pipeline C."""
    config = {
        "preprocessing": {
            "threshold": 10,
            "crop_margin": 0.01,
            "clahe_clip_limit": 2.0,
            "clahe_tile_grid": [8, 8],
        },
        "data": {"image_size": 224},
    }

    settings = preprocessing_settings(config)

    assert settings["clahe_mode"] == "rgb"
    assert settings["image_size"] == 224
