"""Planeja e retreina modelos finais a partir da validação, nunca do teste.

Uso: python -m cimt_experiment.final_models [--execute] [--device cuda:0]
Sem --execute apenas valida os trials e grava o plano para conferência.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import signal
import statistics
import subprocess
import sys
from pathlib import Path

HP = ("learning_rate", "batch_size", "weight_decay")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def select_candidates(rows, config, tag, strategy, fold_rows):
    """Conta escolhas já registradas; médias de validação servem só ao desempate.

    fold_metrics é a fonte das escolhas, inclusive empates resolvidos no treino.
    trials fornece as médias de todas as combinações nos mesmos folds.
    Nenhuma coluna de desempenho de teste é consultada.
    """
    cv = config["cross_validation"]
    expected = set(itertools.product(range(cv["n_repeats"]), range(cv["n_splits"])))
    grid = config["training"]["grid"]
    candidates = {tuple(values): {} for values in itertools.product(*(grid[key] for key in HP))}
    run_ids = set()
    for row in rows:
        if row["model_tag"] != tag or row["strategy"] != strategy:
            continue
        run_ids.add(row["run_id"])
        key = (float(row["learning_rate"]), int(row["batch_size"]), float(row["weight_decay"]))
        fold = (int(row["repeat_index"]), int(row["fold_index"]))
        auc, loss = float(row["validation_auc"]), float(row["validation_loss"])
        if not math.isfinite(auc) or not 0 <= auc <= 1 or not math.isfinite(loss) or loss < 0:
            raise ValueError(f"{tag}/{strategy}: métricas de validação inválidas.")
        if key not in candidates or fold not in expected or fold in candidates[key]:
            raise ValueError(f"{tag}/{strategy}: combinação/fold inesperado ou duplicado.")
        candidates[key][fold] = (auc, loss)
    if len(run_ids) != 1 or any(set(folds) != expected for folds in candidates.values()):
        raise ValueError(f"{tag}/{strategy}: trials incompletos ou de execuções misturadas; exige grade completa.")
    run_id = next(iter(run_ids))
    winners = {}
    counts = dict.fromkeys(candidates, 0)
    for row in fold_rows:
        if row["model_tag"] != tag or row["strategy"] != strategy:
            continue
        fold = (int(row["repeat_index"]), int(row["fold_index"]))
        key = (float(row["selected_learning_rate"]), int(row["selected_batch_size"]),
               float(row["selected_weight_decay"]))
        if row["run_id"] != run_id or fold not in expected or fold in winners or key not in candidates:
            raise ValueError(f"{tag}/{strategy}: escolha de fold duplicada, inesperada ou de outro run.")
        auc = float(row["selected_validation_auc"])
        trial_auc = candidates[key][fold][0]
        max_auc = max(values[fold][0] for values in candidates.values())
        if not math.isfinite(auc) or not math.isclose(auc, trial_auc, abs_tol=1e-12, rel_tol=1e-10) or not math.isclose(
            trial_auc, max_auc, abs_tol=1e-12, rel_tol=1e-10
        ):
            raise ValueError(f"{tag}/{strategy}: escolha registrada não corresponde à melhor AUC de validação do fold.")
        winners[fold] = key
        counts[key] += 1
    if set(winners) != expected:
        raise ValueError(f"{tag}/{strategy}: faltam escolhas em fold_metrics.csv.")
    ranking = []
    for key, folds in candidates.items():
        values = list(folds.values())
        ranking.append({
            "hyperparameters": dict(zip(HP, key)), "folds": len(values),
            "selection_count": counts[key],
            "selection_fraction": counts[key] / len(expected),
            "mean_validation_auc": statistics.mean(v[0] for v in values),
            "mean_validation_loss": statistics.mean(v[1] for v in values),
        })
    ranking.sort(key=lambda item: (-item["selection_count"], -item["mean_validation_auc"], item["mean_validation_loss"],
                                   tuple(item["hyperparameters"][k] for k in HP)))
    return next(iter(run_ids)), ranking


def build_plan(config, run_dirs=None, models=None, strategies=("full", "partial")):
    from .config import load_config, resolve_path

    root = Path(config["_root"])
    directories = [Path(p).resolve() for p in run_dirs] if run_dirs else sorted(
        p.parent for p in resolve_path(config, "results").glob("*/*/trials.csv")
    )
    entries = {}
    for directory in directories:
        saved = load_config(directory / "config.yaml")
        with (directory / "trials.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        with (directory / "fold_metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
            fold_rows = list(csv.DictReader(stream))
        tags = sorted({r["model_tag"] for r in rows})
        for tag in tags:
            if models and tag not in models:
                continue
            for strategy in strategies:
                key = f"{tag}_{strategy}"
                if key in entries:
                    raise ValueError(f"Mais de uma execução para {key}; selecione as pastas com --runs.")
                run_id, ranking = select_candidates(rows, saved, tag, strategy, fold_rows)
                clean = {k: v for k, v in saved.items() if not k.startswith("_")}
                clean.pop("execution", None)
                entry = {
                    "model_tag": tag, "strategy": strategy, "source_run_id": run_id,
                    "source_directory": str(directory), "source_trials_sha256": digest(directory / "trials.csv"),
                    "source_config_sha256": digest(directory / "config.yaml"),
                    "source_fold_metrics_sha256": digest(directory / "fold_metrics.csv"),
                    "selection_rule": "most_selected_folds_then_mean_validation_auc_then_mean_validation_loss_then_hp_tuple",
                    "selection_count": ranking[0]["selection_count"],
                    "selection_folds": ranking[0]["folds"],
                    "frequency_tie": sum(item["selection_count"] == ranking[0]["selection_count"] for item in ranking) > 1,
                    "ranking": ranking, "hyperparameters": ranking[0]["hyperparameters"],
                    "config": clean, "project_root": str(root), "checkpoint": f"{key}.pt",
                }
                entry["selection_id"] = hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()
                entries[key] = entry
    if not entries:
        raise ValueError("Nenhuma execução encontrada. Confira --results, --runs ou --models.")
    if models and set(models) != {entry["model_tag"] for entry in entries.values()}:
        raise ValueError("Nem todos os modelos solicitados têm resultados disponíveis.")
    return entries


def worker(entry, output, device):
    # Importação tardia: o planejamento funciona sem PyTorch e sem GPU.
    from .config import resolve_path
    from .data import load_records
    from .training import train_final_model, validate_training_setup

    config = entry["config"]
    config["_root"] = entry["project_root"]
    records = load_records(resolve_path(config, "metadata"))
    validate_training_setup(config, records, model_tags=[entry["model_tag"]],
                            strategies=[entry["strategy"]], grid=[entry["hyperparameters"]])
    train_final_model(config, records, entry["model_tag"], entry["strategy"],
                      entry["hyperparameters"], output, device,
                      provenance={k: v for k, v in entry.items() if k != "config"})


def completed_checkpoints(directory, configurations=None, *, allow_empty=False):
    """Mapa aceito pelo benchmark; inclui apenas checkpoints concluídos e íntegros."""
    directory = Path(directory)
    checkpoints = {}
    requested = None if configurations is None else set(configurations)
    names = None if requested is None else {f"{tag}_{strategy}" for tag, strategy in requested}
    for receipt in sorted(directory.glob("*.completed.json")):
        key = receipt.name.removesuffix(".completed.json")
        if names is not None and key not in names:
            continue
        entry = json.loads((directory / f"{key}.selection.json").read_text(encoding="utf-8"))
        done = json.loads(receipt.read_text(encoding="utf-8"))
        path = directory / entry["checkpoint"]
        if key != f"{entry['model_tag']}_{entry['strategy']}" or path.name != f"{key}.pt" or path.parent != directory:
            raise ValueError(f"Identificação incompatível: {receipt}")
        if done["selection_id"] != entry["selection_id"] or digest(path) != done["sha256"]:
            raise ValueError(f"Checkpoint inconsistente: {path}")
        checkpoints[(entry["model_tag"], entry["strategy"])] = path
    if not checkpoints and not allow_empty:
        raise FileNotFoundError(f"Nenhum checkpoint final concluído em {directory}.")
    return checkpoints


def ensure_final_checkpoints(config, output, run_directories, *, device="cuda:0"):
    """Gera só os pesos ausentes, usando as execuções escolhidas no notebook.

    Não pesquisa outras execuções (inclusive tentativas interrompidas) nem refaz
    a busca em grade. Pesos existentes só são reutilizados após validação.
    Arquivos parcialmente copiados/corrompidos não são sobrescritos.
    """
    output = Path(output).resolve()
    requested = set(run_directories)
    if not requested:
        raise ValueError("Selecione ao menos uma configuração com resultados completos.")
    for tag, strategy in requested:
        if strategy not in ("full", "partial") or Path(tag).name != tag:
            raise ValueError(f"Configuração inválida: {tag}/{strategy}")
        paths = [output / f"{tag}_{strategy}{suffix}" for suffix in
                 (".pt", ".json", ".selection.json", ".completed.json")]
        # Um plano sem pesos pode ser retomado; artefatos de treino incompletos
        # exigem revisão, pois podem ser a única cópia de pesos já treinados.
        if any(p.exists() for p in (paths[0], paths[1], paths[3])) and not all(p.is_file() for p in paths):
            raise FileExistsError(
                f"Artefatos incompletos de {tag}_{strategy}. Nenhum peso será sobrescrito. "
                "Confira a cópia dos arquivos ou escolha outra pasta de saída."
            )
    existing = completed_checkpoints(output, requested, allow_empty=True)
    for (tag, strategy), path in existing.items():
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        entry = json.loads(path.with_suffix(".selection.json").read_text(encoding="utf-8"))
        if (not meta.get("weights_trained") or meta.get("strategy") != strategy
                or meta.get("model_settings", {}).get("tag") != tag
                or meta.get("selection_provenance", {}).get("selection_id") != entry["selection_id"]):
            raise ValueError(f"Metadados incompatíveis: {path}")
        with (Path(run_directories[(tag, strategy)]) / "fold_metrics.csv").open(
            encoding="utf-8-sig", newline=""
        ) as stream:
            run_ids = {r["run_id"] for r in csv.DictReader(stream)
                       if r["model_tag"] == tag and r["strategy"] == strategy}
        if run_ids != {entry["source_run_id"]}:
            raise ValueError(f"{tag}/{strategy}: pesos e resultados selecionados têm origens diferentes.")
    print(f"{len(existing)} checkpoints íntegros preservados; {len(requested - existing.keys())} ausentes.", flush=True)
    plan = {}
    # Valida a grade completa de todos os ausentes ANTES de iniciar o treino.
    for tag, strategy in sorted(requested - existing.keys()):
        plan.update(build_plan(config, [run_directories[(tag, strategy)]], [tag], [strategy]))
    if plan:
        print("Será feito holdout para épocas e retreino final, não uma nova validação cruzada.", flush=True)
        execute_plan(plan, output, config["_config_path"], device, execute=True)
    result = completed_checkpoints(output, requested)
    if set(result) != requested:
        raise RuntimeError("Geração incompleta dos pesos finais; consulte os logs de treinamento.")
    return result


def execute_plan(plan, output, config_path, device, *, execute=False):
    """Executa um plano validado; compartilhado entre CLI e notebook."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".final_models.lock"
    # Não deixa dois launchers escreverem os mesmos pesos ao mesmo tempo.
    with lock.open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()))
    try:
        # Confere TODOS os destinos antes de escrever qualquer plano ou iniciar treino.
        for key, entry in plan.items():
            entry_path = output / f"{key}.selection.json"
            if entry_path.exists():
                previous = json.loads(entry_path.read_text(encoding="utf-8"))
                if previous["selection_id"] != entry["selection_id"]:
                    raise ValueError(f"Seleção mudou para {key}. Use outra pasta --output; nada será sobrescrito.")
            path = output / entry["checkpoint"]
            receipt = output / f"{key}.completed.json"
            if path.exists() or receipt.exists():
                if not entry_path.exists() or not path.exists() or not receipt.exists():
                    raise FileExistsError(f"Artefatos incompletos de {key}; revise manualmente ou use outra pasta.")
                done = json.loads(receipt.read_text(encoding="utf-8"))
                if done.get("selection_id") != entry["selection_id"] or done.get("sha256") != digest(path):
                    raise ValueError(f"Checkpoint inconsistente de {key}; nenhum treinamento iniciado.")
        for key, entry in plan.items():
            entry_path = output / f"{key}.selection.json"
            if not entry_path.exists():
                write_json(entry_path, entry)
            tie = " | empate de frequência resolvido pela validação" if entry["frequency_tie"] else ""
            print(f"{key}: {entry['hyperparameters']} | escolhida em {entry['selection_count']}/{entry['selection_folds']} folds"
                  f" | AUC val. média={entry['ranking'][0]['mean_validation_auc']:.4f}{tie}", flush=True)
        if not execute:
            print(f"Plano salvo em {output}. Confira os .selection.json e use --execute para treinar.")
            return
        for key, entry in plan.items():
            path = output / entry["checkpoint"]
            receipt = output / f"{key}.completed.json"
            if path.exists():
                if receipt.exists():
                    done = json.loads(receipt.read_text(encoding="utf-8"))
                    if done.get("selection_id") == entry["selection_id"] and done.get("sha256") == digest(path):
                        print(f"{key}: checkpoint já concluído, pulando.", flush=True)
                        continue
                raise FileExistsError(f"{path}: arquivo sem comprovante válido; use outra pasta ou revise manualmente.")
            env = os.environ.copy()
            env.setdefault("OMP_NUM_THREADS", "4")
            env["PYTHONFAULTHANDLER"] = "1"
            if entry["model_tag"] == "retfound":
                env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            env["PYTHONPATH"] = os.pathsep.join(filter(None, [
                str(Path(entry["project_root"]) / "src"), env.get("PYTHONPATH", "")]))
            print(f"\nTreinando {key} em processo independente...", flush=True)
            with (output / f"{key}.log").open("a", encoding="utf-8") as log:
                process = subprocess.Popen(
                    [sys.executable, "-u", "-m", "cimt_experiment.final_models", "--config", str(Path(config_path).resolve()),
                     "--worker", str(output / f"{key}.selection.json"), "--output", str(output), "--device", device],
                    cwd=entry["project_root"],
                    env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                    start_new_session=(os.name != "nt"),
                )
                try:
                    for line in process.stdout:
                        print(line, end="", flush=True)
                        log.write(line)
                        log.flush()
                    if process.wait() != 0:
                        raise RuntimeError(f"Falha em {key}; confira {key}.log. Modelos anteriores foram preservados.")
                finally:
                    if process.poll() is None:
                        if os.name != "nt":
                            os.killpg(process.pid, signal.SIGTERM)
                        else:
                            process.terminate()
                        try:
                            process.wait(timeout=20)
                        except subprocess.TimeoutExpired:
                            if os.name != "nt":
                                os.killpg(process.pid, signal.SIGKILL)
                            else:
                                process.kill()
                            process.wait()
            write_json(receipt, {"selection_id": entry["selection_id"], "sha256": digest(path)})
    finally:
        lock.unlink()


def main():
    from .config import load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--results", help="Pasta de resultados copiados da máquina de treino")
    parser.add_argument("--runs", nargs="+", help="Pastas contendo config.yaml, trials.csv e fold_metrics.csv")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--strategies", nargs="+", choices=["full", "partial"], default=["full", "partial"])
    parser.add_argument("--output", default="resultados/modelos_frequencia")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    config = load_config(args.config)
    output = Path(args.output)
    if not output.is_absolute():
        output = Path(config["_root"]) / output
    if args.worker:
        entry = json.loads(Path(args.worker).read_text(encoding="utf-8"))
        worker(entry, output / entry["checkpoint"], args.device)
        return
    if args.results:
        config["paths"]["results"] = args.results
    plan = build_plan(config, args.runs, args.models, args.strategies)
    execute_plan(plan, output, args.config, args.device, execute=args.execute)


if __name__ == "__main__":
    main()
