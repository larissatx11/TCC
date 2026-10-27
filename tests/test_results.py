import csv
from pathlib import Path

from cimt_experiment.results import CsvResultStore, PREDICTION_FIELDS


def test_csv_store_saves_readable_experiment_files(tmp_path: Path) -> None:
    store = CsvResultStore(tmp_path / "results")
    config = {
        "experiment": {"name": "pilot", "description": "small test"},
        "execution": {"model_tags": ["test-model"]},
    }
    run_id = store.start_run(config)
    assert store.run_directory(run_id).parent.name == "test-model"
    assert run_id not in store.run_directory(run_id).name
    store.save_fold(
        run_id,
        {"model_tag": "test-model", "strategy": "partial", "repeat": 0, "fold": 0},
        {
            "device": "cuda:0",
            "device_name": "NVIDIA GeForce RTX 3090",
            "compute_precision": "float32",
            "image_size": 224,
            "num_workers": 0,
            "train_patients": 80,
            "validation_patients": 10,
            "test_patients": 10,
            "selected_learning_rate": 1e-4,
            "selected_batch_size": 8,
            "selected_weight_decay": 1e-4,
            "selected_best_epoch": 2,
            "selected_epochs_trained": 4,
            "selected_validation_auc": 0.88,
            "selected_setup_seconds": 1.0,
            "selected_training_seconds": 12.0,
            "selected_validation_seconds": 2.0,
            "selected_candidate_total_seconds": 15.0,
            "hyperparameter_search_seconds": 120.0,
            "test_setup_seconds": 0.5,
            "test_evaluation_seconds": 1.0,
            "test_evaluation_patients_per_second": 10.0,
            "fold_total_seconds": 121.5,
            "total_parameters": 1000,
            "trainable_parameters": 100,
            "selected_peak_gpu_memory_mb": 500.0,
            "test_peak_gpu_memory_mb": 250.0,
            "accuracy": 0.8,
            "precision": 0.8,
            "sensitivity": 0.8,
            "specificity": 0.8,
            "f1_score": 0.8,
            "auc_roc": 0.9,
            "tn": 4,
            "fp": 1,
            "fn": 1,
            "tp": 4,
            "loss": 0.2,
        },
        "",
        [{"patient_id": "1", "label": 1, "probability": 0.9}],
    )
    store.finish_run(run_id)

    with (store.run_directory(run_id) / "fold_metrics.csv").open(
        newline="", encoding="utf-8-sig"
    ) as stream:
        row = next(csv.DictReader(stream))
    assert row["model_tag"] == "test-model"
    assert float(row["auc_roc"]) == 0.9
    assert float(row["precision"]) == 0.8
    assert row["compute_precision"] == "float32"
    assert row["device_name"] == "NVIDIA GeForce RTX 3090"
    assert float(row["test_evaluation_seconds"]) == 1.0
    assert int(row["selected_batch_size"]) == 8
    assert store.list_runs()[0]["status"] == "completed"


def test_csv_store_resumes_and_clears_only_incomplete_fold_trials(tmp_path: Path) -> None:
    store = CsvResultStore(tmp_path / "results")
    config = {"experiment": {"name": "pilot", "description": "resume"}}
    run_id = store.start_run(config)
    trial = {
        "model_tag": "model",
        "strategy": "partial",
        "repeat": 0,
        "fold": 0,
        "hyperparameters": {
            "learning_rate": 1e-4,
            "batch_size": 8,
            "weight_decay": 1e-4,
        },
        "best_epoch": 2,
        "epochs_trained": 4,
        "validation_loss": 0.3,
        "validation_auc": 0.8,
        "setup_seconds": 1.0,
        "training_seconds": 10.0,
        "validation_seconds": 2.0,
        "candidate_total_seconds": 13.0,
        "peak_gpu_memory_mb": 500.0,
    }
    store.save_trial(run_id, trial)
    predictions_path = store.run_directory(run_id) / "test_predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        writer.writerow(
            {
                "run_id": run_id,
                "model_tag": "model",
                "strategy": "partial",
                "repeat_index": 0,
                "fold_index": 0,
                "patient_id": "patient-1",
                "label": 1,
                "probability": 0.9,
            }
        )
    store.finish_run(run_id, "failed")

    store.resume_run(run_id, config)
    store.clear_trials_for_fold(
        run_id,
        {"model_tag": "model", "strategy": "partial", "repeat": 0, "fold": 0},
    )

    assert store.list_runs()[0]["status"] == "running"
    with (store.run_directory(run_id) / "trials.csv").open(
        newline="", encoding="utf-8-sig"
    ) as stream:
        assert list(csv.DictReader(stream)) == []
    with predictions_path.open(newline="", encoding="utf-8-sig") as stream:
        assert list(csv.DictReader(stream)) == []


def test_csv_store_finds_latest_compatible_interrupted_run(tmp_path: Path) -> None:
    store = CsvResultStore(tmp_path / "results")
    config = {
        "experiment": {"name": "pilot", "description": "automatic resume"},
        "execution": {"model_tags": ["mobilenetv3_small"], "folds_used": 30},
    }
    run_id = store.start_run(config)
    store.finish_run(run_id, "failed")

    assert store.find_compatible_run(config) == run_id
    changed = {
        **config,
        "execution": {"model_tags": ["mobilenetv3_small"], "folds_used": 1},
    }
    assert store.find_compatible_run(changed) is None
