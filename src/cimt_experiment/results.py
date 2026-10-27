"""Armazenamento simples e legível dos experimentos em arquivos CSV."""

from __future__ import annotations

import csv
import os
import re
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

class _CrossProcessLock:
    """Lock pequeno, sem dependências, para o índice compartilhado de execuções.

    O lock evita corrupção caso duas sessões tentem atualizar ``runs.csv`` ao
    mesmo tempo. Usa ``flock`` no Linux do contêiner e ``msvcrt`` quando o
    projeto é aberto no Windows. O ``RLock`` permite que métodos protegidos
    chamem outros métodos protegidos no mesmo processo sem deadlock.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._thread_lock = threading.RLock()
        self._local = threading.local()

    @contextmanager
    def acquire(self):
        with self._thread_lock:
            depth = getattr(self._local, "depth", 0)
            if depth:
                self._local.depth = depth + 1
                try:
                    yield
                finally:
                    self._local.depth -= 1
                return

            self.path.parent.mkdir(parents=True, exist_ok=True)
            stream = self.path.open("a+b")
            try:
                if os.name == "nt":
                    import msvcrt

                    # msvcrt.locking exige pelo menos um byte no arquivo.
                    stream.seek(0, os.SEEK_END)
                    if stream.tell() == 0:
                        stream.write(b"\0")
                        stream.flush()
                    stream.seek(0)
                    while True:
                        try:
                            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                            break
                        except OSError:
                            time.sleep(0.05)
                else:
                    import fcntl

                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX)

                self._local.depth = 1
                try:
                    yield
                finally:
                    self._local.depth = 0
                    if os.name == "nt":
                        stream.seek(0)
                        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
            finally:
                stream.close()

RUN_FIELDS = [
    "run_id",
    "result_path",
    "experiment",
    "description",
    "started_at",
    "completed_at",
    "status",
]
TRIAL_FIELDS = [
    "run_id",
    "model_tag",
    "strategy",
    "repeat_index",
    "fold_index",
    "learning_rate",
    "batch_size",
    "weight_decay",
    "best_epoch",
    "epochs_trained",
    "validation_loss",
    "validation_auc",
    "setup_seconds",
    "training_seconds",
    "validation_seconds",
    "candidate_total_seconds",
    "peak_gpu_memory_mb",
]
FOLD_FIELDS = [
    "run_id",
    "model_tag",
    "strategy",
    "repeat_index",
    "fold_index",
    "device",
    "device_name",
    "distributed",
    "distributed_backend",
    "world_size",
    "global_batch_size",
    "batch_size_per_device",
    "workers_per_rank",
    "sync_batchnorm",
    "ddp_broadcast_buffers",
    "torch_version",
    "cuda_runtime_version",
    "cudnn_version",
    "nccl_version",
    "monitoring_file",
    "ddp_log_directory",
    "compute_precision",
    "image_size",
    "num_workers",
    "train_patients",
    "training_sampler_padding",
    "validation_patients",
    "test_patients",
    "selected_learning_rate",
    "selected_batch_size",
    "selected_weight_decay",
    "selected_best_epoch",
    "selected_epochs_trained",
    "selected_validation_auc",
    "selected_setup_seconds",
    "selected_training_seconds",
    "selected_validation_seconds",
    "selected_candidate_total_seconds",
    "hyperparameter_search_seconds",
    "test_setup_seconds",
    "test_evaluation_seconds",
    "test_evaluation_patients_per_second",
    "fold_total_seconds",
    "total_parameters",
    "trainable_parameters",
    "selected_peak_gpu_memory_mb",
    "test_peak_gpu_memory_mb",
    "accuracy",
    "precision",
    "sensitivity",
    "specificity",
    "f1_score",
    "auc_roc",
    "tn",
    "fp",
    "fn",
    "tp",
    "loss",
    "checkpoint_path",
]
PREDICTION_FIELDS = [
    "run_id",
    "model_tag",
    "strategy",
    "repeat_index",
    "fold_index",
    "patient_id",
    "label",
    "probability",
]

class CsvResultStore:
    """Cria uma pasta por execução e acrescenta uma linha por resultado.

    Estrutura produzida::

        resultados/results/
        ├── runs.csv
        └── <arquitetura>/<data_e_experimento>/
            ├── config.yaml
            ├── trials.csv
            ├── fold_metrics.csv
            └── test_predictions.csv

    Os CSVs são atualizados ao final de cada tentativa ou fold. Assim, resultados
    já concluídos continuam no disco mesmo se o notebook for interrompido.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._index_lock = _CrossProcessLock(self.root / ".runs.lock")
        with self._index_lock.acquire():
            self._upgrade_runs_index()

    def run_directory(self, run_id: str) -> Path:
        # O ID continua sendo a chave estável do índice, mas não precisa fazer
        # parte do nome visível da pasta. Registros antigos, sem result_path,
        # continuam funcionando no formato resultados/results/<run_id>.
        with self._index_lock.acquire():
            for row in self.list_runs():
                if row.get("run_id") == run_id:
                    return self.root / (row.get("result_path") or run_id)
        return self.root / run_id

    def start_run(self, config: dict[str, Any]) -> str:
        with self._index_lock.acquire():
            run_id = uuid.uuid4().hex
            result_path = self._new_result_path(config, run_id)
            run_directory = self.root / result_path
            run_directory.mkdir(parents=True, exist_ok=False)

            # O YAML permite reproduzir exatamente a configuração da execução.
            serializable = {
                key: value for key, value in config.items() if not key.startswith("_")
            }
            (run_directory / "config.yaml").write_text(
                yaml.safe_dump(serializable, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
            experiment = config.get("experiment", {})
            _append_csv(
                self.root / "runs.csv",
                RUN_FIELDS,
                {
                    "run_id": run_id,
                    "result_path": result_path.as_posix(),
                    "experiment": experiment.get("name", "sem_nome"),
                    "description": experiment.get("description", ""),
                    "started_at": _now(),
                    "completed_at": "",
                    "status": "running",
                },
            )
        return run_id

    def find_compatible_run(
        self,
        config: dict[str, Any],
        statuses: set[str] | None = None,
    ) -> str | None:
        """Encontra a execução mais recente com a mesma configuração salva.

        É isso que permite ao notebook continuar automaticamente após uma
        interrupção: não dependemos do usuário copiar ou memorizar o run_id.
        """
        with self._index_lock.acquire():
            expected = {key: value for key, value in config.items() if not key.startswith("_")}
            allowed = statuses or {"running", "failed"}
            for row in reversed(self.list_runs()):
                if row.get("status") not in allowed:
                    continue
                config_path = self.run_directory(row["run_id"]) / "config.yaml"
                if not config_path.is_file():
                    continue
                saved = yaml.safe_load(config_path.read_text(encoding="utf-8"))
                if saved == expected:
                    return row["run_id"]
        return None

    def resume_run(self, run_id: str, config: dict[str, Any]) -> None:
        """Reabre uma execução interrompida somente com a mesma configuração."""
        with self._index_lock.acquire():
            run_directory = self.run_directory(run_id)
            config_path = run_directory / "config.yaml"
            if not config_path.is_file():
                raise ValueError(f"Execução desconhecida ou sem config.yaml: {run_id}")
            saved_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            current_config = {
                key: value for key, value in config.items() if not key.startswith("_")
            }
            if saved_config != current_config:
                raise ValueError(
                    "A configuração atual difere da configuração salva. "
                    "Não é seguro retomar este run_id."
                )
            rows = self.list_runs()
            found = False
            for row in rows:
                if row["run_id"] == run_id:
                    if row["status"] == "completed":
                        raise ValueError(f"A execução {run_id} já foi concluída.")
                    row["status"] = "running"
                    row["completed_at"] = ""
                    found = True
            if not found:
                raise ValueError(f"Execução ausente em runs.csv: {run_id}")
            _write_csv(self.root / "runs.csv", RUN_FIELDS, rows)

    def completed_folds(self, run_id: str) -> set[tuple[str, str, int, int]]:
        """Retorna as configurações/folds que já possuem métrica final salva."""
        rows = _read_csv(self.run_directory(run_id) / "fold_metrics.csv")
        return {
            (
                row["model_tag"],
                row["strategy"],
                int(row["repeat_index"]),
                int(row["fold_index"]),
            )
            for row in rows
        }

    def clear_trials_for_fold(self, run_id: str, identity: dict[str, Any]) -> None:
        """Limpa artefatos parciais antes de refazer somente aquele fold.

        ``fold_metrics.csv`` é o marcador de commit e só é escrito por último.
        Portanto, este método é chamado apenas quando o fold não foi concluído;
        também remove predições que possam ter sido escritas antes de uma falha.
        """

        def belongs_to_fold(row: dict[str, str]) -> bool:
            try:
                return (
                    row.get("model_tag") == identity["model_tag"]
                    and row.get("strategy") == identity["strategy"]
                    and int(row.get("repeat_index", -1)) == identity["repeat"]
                    and int(row.get("fold_index", -1)) == identity["fold"]
                )
            except (TypeError, ValueError):
                return False

        for filename, fields in (
            ("trials.csv", TRIAL_FIELDS),
            ("test_predictions.csv", PREDICTION_FIELDS),
        ):
            path = self.run_directory(run_id) / filename
            rows = _read_csv(path)
            if rows:
                _write_csv(path, fields, [row for row in rows if not belongs_to_fold(row)])

    def finish_run(self, run_id: str, status: str = "completed") -> None:
        with self._index_lock.acquire():
            rows = self.list_runs()
            found = False
            for row in rows:
                if row["run_id"] == run_id:
                    row["completed_at"] = _now()
                    row["status"] = status
                    found = True
            if not found:
                raise ValueError(f"Execução desconhecida: {run_id}")
            _write_csv(self.root / "runs.csv", RUN_FIELDS, rows)

    def save_trial(self, run_id: str, row: dict[str, Any]) -> None:
        hyperparameters = row["hyperparameters"]
        _append_csv(
            self.run_directory(run_id) / "trials.csv",
            TRIAL_FIELDS,
            {
                "run_id": run_id,
                "model_tag": row["model_tag"],
                "strategy": row["strategy"],
                "repeat_index": row["repeat"],
                "fold_index": row["fold"],
                "learning_rate": hyperparameters["learning_rate"],
                "batch_size": hyperparameters["batch_size"],
                "weight_decay": hyperparameters["weight_decay"],
                "best_epoch": row["best_epoch"],
                "epochs_trained": row.get("epochs_trained", ""),
                "validation_loss": row["validation_loss"],
                "validation_auc": row["validation_auc"],
                "setup_seconds": row.get("setup_seconds", ""),
                "training_seconds": row.get("training_seconds", ""),
                "validation_seconds": row.get("validation_seconds", ""),
                "candidate_total_seconds": row.get("candidate_total_seconds", ""),
                "peak_gpu_memory_mb": row.get("peak_gpu_memory_mb", ""),
            },
        )

    def save_fold(
        self,
        run_id: str,
        identity: dict[str, Any],
        metrics: dict[str, Any],
        checkpoint_path: str,
        predictions: list[dict[str, Any]],
    ) -> None:
        common = {
            "run_id": run_id,
            "model_tag": identity["model_tag"],
            "strategy": identity["strategy"],
            "repeat_index": identity["repeat"],
            "fold_index": identity["fold"],
        }
        # Predições vêm primeiro. A métrica do fold é gravada por último e
        # funciona como marcador de conclusão para uma retomada sem duplicatas.
        _append_many_csv(
            self.run_directory(run_id) / "test_predictions.csv",
            PREDICTION_FIELDS,
            [{**common, **prediction} for prediction in predictions],
        )
        _append_csv(
            self.run_directory(run_id) / "fold_metrics.csv",
            FOLD_FIELDS,
            {**common, **metrics, "checkpoint_path": checkpoint_path},
        )

    def list_runs(self) -> list[dict[str, str]]:
        with self._index_lock.acquire():
            return _read_csv(self.root / "runs.csv")

    def _new_result_path(self, config: dict[str, Any], run_id: str) -> Path:
        """Cria um caminho legível sem perder a unicidade entre experimentos."""
        execution = config.get("execution", {})
        tags = execution.get("model_tags", [])
        architecture = tags[0] if len(tags) == 1 else "pipeline_completo"
        experiment = config.get("experiment", {}).get("name", "experimento")
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        directory_name = f"{timestamp}_{_slug(experiment)}"
        candidate = Path(_slug(architecture)) / directory_name
        if (self.root / candidate).exists():
            candidate = candidate.with_name(f"{directory_name}_{run_id[:8]}")
        return candidate

    def _upgrade_runs_index(self) -> None:
        """Acrescenta novas colunas ao runs.csv sem invalidar projetos antigos."""
        path = self.root / "runs.csv"
        if not path.is_file():
            return
        rows = _read_csv(path)
        if not rows or set(RUN_FIELDS).issubset(rows[0]):
            return
        for row in rows:
            row.setdefault("result_path", row.get("run_id", ""))
        _write_csv(path, RUN_FIELDS, rows)

    def save_comparison_analysis(
        self,
        run_ids: list[str],
        rows: list[dict[str, Any]],
        metric: str = "auc_roc",
        alpha: float = 0.05,
    ) -> str:
        analysis_id = uuid.uuid4().hex
        path = self.root / "comparisons" / f"{analysis_id}.csv"
        fields = [
            "analysis_id",
            "created_at",
            "run_ids",
            "metric",
            "alpha",
            "configuration_a",
            "configuration_b",
            "n_pairs",
            "mean_a",
            "mean_b",
            "p_value",
            "p_value_holm",
            "significant",
        ]
        for row in rows:
            _append_csv(
                path,
                fields,
                {
                    "analysis_id": analysis_id,
                    "created_at": _now(),
                    "run_ids": ";".join(run_ids),
                    "metric": metric,
                    "alpha": alpha,
                    **row,
                },
            )
        return analysis_id

def _append_csv(path: Path, fields: list[str], row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)

def _append_many_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    """Acrescenta várias predições abrindo o arquivo uma única vez."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerows(rows)

def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))

def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()

def _slug(value: str) -> str:
    """Mantém nomes de pastas curtos, legíveis e portáveis entre Windows/Linux."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("._-")
    return cleaned or "sem_nome"
