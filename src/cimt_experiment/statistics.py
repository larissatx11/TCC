"""Comparações pareadas a partir dos CSVs produzidos pelos experimentos."""

from __future__ import annotations

import csv
import itertools
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

from .results import CsvResultStore

def compare_configurations(
    results_directory: str | Path,
    run_ids: str | list[str],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compara AUCs pareadas pelos mesmos índices de repetição e fold."""
    if isinstance(run_ids, str):
        run_ids = [run_ids]
    if not run_ids:
        raise ValueError("Informe ao menos um run_id para a análise.")

    store = CsvResultStore(results_directory)
    runs = {row["run_id"]: row for row in store.list_runs()}
    missing = [run_id for run_id in run_ids if run_id not in runs]
    if missing:
        raise ValueError(f"Execuções não encontradas: {missing}")

    scores: dict[str, dict[tuple[int, int], float]] = {}
    for run_id in run_ids:
        metrics_path = store.run_directory(run_id) / "fold_metrics.csv"
        if not metrics_path.exists():
            raise ValueError(f"A execução {run_id} ainda não possui métricas por fold.")
        with metrics_path.open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            if len(run_ids) == 1:
                name = f"{row['model_tag']}:{row['strategy']}"
            else:
                experiment = runs[run_id]["experiment"]
                name = f"{experiment}[{run_id[:8]}]/{row['model_tag']}:{row['strategy']}"
            key = (int(row["repeat_index"]), int(row["fold_index"]))
            scores.setdefault(name, {})[key] = float(row["auc_roc"])

    comparisons: list[dict[str, Any]] = []
    raw_p_values: list[float] = []
    for configuration_a, configuration_b in itertools.combinations(sorted(scores), 2):
        keys_a, keys_b = set(scores[configuration_a]), set(scores[configuration_b])
        if keys_a != keys_b:
            raise ValueError(
                f"{configuration_a} e {configuration_b} não possuem os mesmos folds."
            )
        shared = sorted(keys_a)
        if len(shared) < 2:
            raise ValueError("O teste pareado requer ao menos dois folds compartilhados.")
        values_a = np.array([scores[configuration_a][key] for key in shared])
        values_b = np.array([scores[configuration_b][key] for key in shared])
        differences = values_a - values_b
        p_value = 1.0 if np.allclose(differences, 0) else float(wilcoxon(differences).pvalue)
        comparisons.append(
            {
                "configuration_a": configuration_a,
                "configuration_b": configuration_b,
                "n_pairs": len(shared),
                "mean_a": float(values_a.mean()),
                "mean_b": float(values_b.mean()),
                "p_value": p_value,
            }
        )
        raw_p_values.append(p_value)

    if not comparisons:
        raise ValueError("São necessárias ao menos duas configurações para comparar.")
    corrected = _holm_bonferroni(raw_p_values)
    for row, corrected_p in zip(comparisons, corrected):
        row["p_value_holm"] = float(corrected_p)
        row["significant"] = bool(corrected_p < alpha)

    analysis_id = store.save_comparison_analysis(run_ids, comparisons, "auc_roc", alpha)
    return {"analysis_id": analysis_id, "run_ids": run_ids, "comparisons": comparisons}

def _holm_bonferroni(p_values: list[float]) -> list[float]:
    count = len(p_values)
    order = sorted(range(count), key=p_values.__getitem__)
    corrected = [1.0] * count
    running_max = 0.0
    for rank, index in enumerate(order):
        running_max = max(running_max, (count - rank) * p_values[index])
        corrected[index] = min(1.0, running_max)
    return corrected