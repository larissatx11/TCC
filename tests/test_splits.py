from pathlib import Path

import pytest

from cimt_experiment.data import PatientRecord
from cimt_experiment.splits import (
    create_repeated_splits,
    load_splits,
    save_splits,
    validate_splits,
)


def _records() -> list[PatientRecord]:
    return [
        PatientRecord(
            patient_id=str(index),
            gender=index % 2,
            thickness=0.8 if index < 10 else 1.0,
            label=0 if index < 10 else 1,
            true_age=50,
            age=0.5,
            right_eye=f"{index}_R.png",
            left_eye=f"{index}_L.png",
        )
        for index in range(20)
    ]


def test_split_manifest_detects_changed_labels(tmp_path: Path) -> None:
    records = _records()
    settings = {"n_splits": 2, "n_repeats": 1, "validation_fraction": 0.2, "seeds": [42]}
    splits = create_repeated_splits(records, **settings)
    validate_splits(splits, {record.patient_id for record in records})
    path = tmp_path / "splits.json"
    save_splits(splits, path, records, settings)
    assert len(load_splits(path, records)) == 2

    changed = list(records)
    first = changed[0]
    changed[0] = PatientRecord(**{**first.to_dict(), "label": 1})
    with pytest.raises(ValueError, match="pacientes ou rotulos mudaram"):
        load_splits(path, changed)
