from pathlib import Path

from cimt_experiment.data import PatientRecord, validate_records


def test_validate_records_accepts_consistent_pair(tmp_path: Path) -> None:
    (tmp_path / "1_R.png").touch()
    (tmp_path / "1_L.png").touch()
    record = PatientRecord("1", 0, 0.8, 0, 50, 0.5, "1_R.png", "1_L.png")
    result = validate_records([record], tmp_path)
    assert result["valid"]
    assert result["patients"] == 1
    assert result["images_expected"] == 2


def test_validate_records_detects_label_inconsistency(tmp_path: Path) -> None:
    (tmp_path / "1_R.png").touch()
    (tmp_path / "1_L.png").touch()
    record = PatientRecord("1", 1, 1.2, 0, 50, 0.5, "1_R.png", "1_L.png")
    result = validate_records([record], tmp_path)
    assert not result["valid"]
    assert any("inconsistente" in error for error in result["errors"])
