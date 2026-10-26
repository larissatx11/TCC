from pathlib import Path

from cimt_experiment.config import ensure_output_directories, select_preprocessing_pipeline


def _config() -> dict:
    return {
        "paths": {},
        "preprocessing": {
            "selected_pipeline": "C_clahe_rgb",
            "threshold": 10,
        },
    }


def test_select_preprocessing_pipeline_synchronizes_mode_and_directory() -> None:
    config = select_preprocessing_pipeline(_config(), "B_clahe_green")

    assert config["preprocessing"]["selected_pipeline"] == "B_clahe_green"
    assert config["preprocessing"]["clahe_mode"] == "green"
    assert config["paths"]["processed_images"].endswith("B_clahe_green")


def test_select_preprocessing_pipeline_rejects_unknown_name() -> None:
    try:
        select_preprocessing_pipeline(_config(), "pipeline_inexistente")
    except ValueError as error:
        assert "Opções" in str(error)
    else:
        raise AssertionError("Um pipeline desconhecido deveria falhar.")


def test_checkpoint_directory_is_only_created_when_enabled(tmp_path: Path) -> None:
    config = {
        "_root": str(tmp_path),
        "paths": {
            "processed_images": "processed",
            "splits": "splits/splits.json",
            "resultados": "resultados",
            "results": "resultados/results",
            "checkpoints": "resultados/checkpoints",
        },
        "storage": {"save_fold_checkpoints": False},
    }

    ensure_output_directories(config)
    assert not (tmp_path / "resultados" / "checkpoints").exists()

    config["storage"]["save_fold_checkpoints"] = True
    ensure_output_directories(config)
    assert (tmp_path / "resultados" / "checkpoints").is_dir()
