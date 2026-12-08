"""Benchmark de inferência bilateral com pesos treinados, sem reavaliar acurácia."""

import csv
import hashlib
import json
import os
import platform
import random
import statistics
from datetime import datetime, timezone
from io import BytesIO
from math import ceil, floor
from pathlib import Path
from time import perf_counter

from .config import resolve_path
from .data import load_records


def _stats(values, prefix):
    ordered = sorted(values)
    rank = 0.95 * (len(ordered) - 1)
    lo, hi = floor(rank), ceil(rank)
    p95 = ordered[lo] + (rank - lo) * (ordered[hi] - ordered[lo])
    return {
        f"{prefix}_mean_ms": statistics.mean(ordered),
        f"{prefix}_sd_ms": statistics.stdev(ordered) if len(ordered) > 1 else None,
        f"{prefix}_median_ms": statistics.median(ordered),
        f"{prefix}_p95_ms": p95,
    }


def _select_cases(config, patients, seed):
    records = sorted(load_records(resolve_path(config, "metadata")), key=lambda row: row.patient_id)
    if len({row.patient_id for row in records}) != len(records):
        raise ValueError("Há pacientes duplicados nos metadados.")
    if patients > len(records):
        raise ValueError(f"Foram solicitados {patients} pacientes, mas só há {len(records)}.")
    image_dir = resolve_path(config, "raw_images")
    cases = []
    for number, record in enumerate(random.Random(seed).sample(records, patients), start=1):
        paths = (image_dir / record.right_eye, image_dir / record.left_eye)
        if not all(path.is_file() for path in paths):
            raise FileNotFoundError(
                f"Par de imagens brutas ausente no caso {number}. Confira a base em {image_dir}."
            )
        cases.append((number, record, paths))
    return cases


def _measure_round(config, settings, specification, checkpoint, cases, warmups, device):
    import torch
    from PIL import Image

    from .dataset import build_transform
    from .models import build_model
    from .preprocessing import preprocess_pil

    tag, strategy = specification
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload.get("weights_trained") is not True:
        raise ValueError(f"{checkpoint.name}: checkpoint não identificado como treinado.")
    model_settings = payload["model_settings"]
    if model_settings.get("tag") != tag or payload.get("strategy") != strategy:
        raise ValueError(f"O checkpoint {checkpoint.name} não corresponde a {tag}/{strategy}.")
    for key in ("image_size", "age_min", "age_max"):
        if payload.get(key) != config["data"][key]:
            raise ValueError(f"{checkpoint.name}: {key} difere da configuração do benchmark.")
    if "preprocessing_settings" in payload and payload["preprocessing_settings"] != settings:
        raise ValueError(f"{checkpoint.name}: pré-processamento diferente da configuração atual.")

    model = build_model(model_settings, pretrained=False)
    model.load_state_dict(payload["model_state"], strict=True)
    del payload
    model.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    transform = build_transform(config, training=False)
    is_cuda = device.type == "cuda"
    if is_cuda:
        stream = torch.cuda.current_stream(device)
        start_event, stop_event = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        # Eventos CUDA são inicializados no primeiro record; isso fica fora da medição.
        start_event.record(stream)
        stop_event.record(stream)

    def infer(case):
        number, record, paths = case
        encoded = [path.read_bytes() for path in paths]
        started = perf_counter()
        images = []
        for contents in encoded:
            with Image.open(BytesIO(contents)) as image:
                images.append(transform(preprocess_pil(image, settings)).unsqueeze(0).to(device))
        gender = float(record.gender)
        metadata = torch.tensor([[record.age, 1.0 - gender, gender]],
                                dtype=torch.float32, device=device)

        if is_cuda:
            start_event.record(stream)
            logits = model(*images, metadata)
            stop_event.record(stream)
        else:
            forward_started = perf_counter()
            logits = model(*images, metadata)
            forward_ms = (perf_counter() - forward_started) * 1_000

        # item() aguarda o resultado da GPU e equivale à entrega da probabilidade ao servidor.
        probability = torch.softmax(logits, dim=1)[0, 1].item()
        if not 0 <= probability <= 1:
            raise FloatingPointError(f"{tag}/{strategy}: probabilidade não finita na inferência.")
        server_ms = (perf_counter() - started) * 1_000
        if is_cuda:
            forward_ms = start_event.elapsed_time(stop_event)
        return {"case": number, "forward_ms": forward_ms, "server_ms": server_ms}

    with torch.inference_mode():
        for index in range(warmups):
            infer(cases[index % len(cases)])
        if is_cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        rows = [infer(case) for case in cases]
    peak_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if is_cuda else None
    del model
    if is_cuda:
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
    return rows, peak_mib


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def benchmark_application(
    config, checkpoints, *, patients=100, rounds=3, warmups=20, seed=42,
    device_name=None, log=print,
):
    """Mede um paciente por vez, com os mesmos casos para todas as arquiteturas."""
    if not checkpoints or patients < 1 or rounds < 1 or warmups < 1:
        raise ValueError("Informe os checkpoints e valores positivos de casos, rodadas e aquecimento.")

    paths = {spec: Path(checkpoint) for spec, checkpoint in checkpoints.items()}
    missing = [path for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Forneça checkpoints treinados antes de rodar o benchmark:\n"
            + "\n".join(str(path) for path in missing)
        )
    cases = _select_cases(config, patients, seed)

    import torch

    from .preprocessing import preprocessing_settings

    device = torch.device(device_name or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Selecione cpu ou cuda:N.")
    if device.type == "cuda" and (
        not torch.cuda.is_available()
        or (device.index is not None and device.index >= torch.cuda.device_count())
    ):
        raise ValueError(f"GPU solicitada ({device}) indisponível. Confira o dispositivo do notebook.")
    settings = preprocessing_settings(config)
    now = datetime.now(timezone.utc)
    output = (resolve_path(config, "resultados") / "inference_application_benchmark"
              / now.strftime("%Y%m%d_%H%M%S_%f_utc"))
    output.mkdir(parents=True, exist_ok=False)
    # Uma sessão sem status completed nunca é usada automaticamente pelo notebook.
    (output / "status.json").write_text(json.dumps({"status": "running"}), encoding="utf-8")
    log(f"Sessão de medição: {output}")
    specifications = list(paths)
    random.Random(seed).shuffle(specifications)
    case_rng = random.Random(seed)
    measurements, round_rows = [], []
    for index in range(rounds):
        order = cases.copy()
        case_rng.shuffle(order)
        offset = index % len(specifications)
        candidates = specifications[offset:] + specifications[:offset]
        for model_order, spec in enumerate(candidates, start=1):
            tag, strategy = spec
            log(f"Rodada {index + 1}/{rounds} | {tag} / {strategy} | {patients} pacientes")
            rows, peak = _measure_round(config, settings, spec, paths[spec], order, warmups, device)
            identity = {"model_tag": tag, "strategy": strategy, "round": index + 1,
                        "model_order": model_order}
            measurements.extend({**identity, **row} for row in rows)
            round_rows.append({
                **identity, "measurements": len(rows), "gpu_peak_allocated_mib": peak,
                **_stats([row["forward_ms"] for row in rows], "forward"),
                **_stats([row["server_ms"] for row in rows], "server"),
            })
            # Preserva as rodadas já concluídas mesmo se uma rede posterior falhar.
            _write_csv(output / "measurements.csv", measurements)
            _write_csv(output / "round_summary.csv", round_rows)

    summary = []
    for tag, strategy in paths:
        rows = [row for row in measurements if (row["model_tag"], row["strategy"]) == (tag, strategy)]
        peaks = [row["gpu_peak_allocated_mib"] for row in round_rows
                 if (row["model_tag"], row["strategy"]) == (tag, strategy)]
        summary.append({
            "model_tag": tag, "strategy": strategy, "patients": patients,
            "rounds": rounds, "measurements": len(rows),
            "gpu_peak_allocated_mib": max((peak for peak in peaks if peak is not None), default=None),
            **_stats([row["forward_ms"] for row in rows], "forward"),
            **_stats([row["server_ms"] for row in rows], "server"),
        })

    checkpoint_info = []
    for (tag, strategy), path in paths.items():
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        checkpoint_info.append({"model_tag": tag, "strategy": strategy,
                                "file": path.name, "sha256": digest,
                                "checkpoint_mib": path.stat().st_size / 1024**2})

    _write_csv(output / "measurements.csv", measurements)
    _write_csv(output / "round_summary.csv", round_rows)
    _write_csv(output / "summary.csv", summary)
    protocol = {
        "schema_version": 2,
        "measured_at_utc": now.isoformat(),
        "platform": platform.platform(),
        "started_on_device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "pytorch": str(torch.__version__),
        "pytorch_cuda": torch.version.cuda if device.type == "cuda" else None,
        "torch_cpu_threads": torch.get_num_threads(),
        "cuda_launch_blocking": os.getenv("CUDA_LAUNCH_BLOCKING", "0"),
        "cudnn_v8_api_disabled": os.getenv("TORCH_CUDNN_V8_API_DISABLED", "0"),
        "precision": "float32",
        "batch_patients": 1,
        "image_size": config.get("data", {}).get("image_size"),
        "age_min": config.get("data", {}).get("age_min"),
        "age_max": config.get("data", {}).get("age_max"),
        "patients": patients,
        "rounds": rounds,
        "warmups_per_model_per_round": warmups,
        "seed": seed,
        "same_patients_reused_in_all_rounds": True,
        "preprocessing_pipeline": config["preprocessing"].get("selected_pipeline"),
        "preprocessing_settings": settings,
        "checkpoints": checkpoint_info,
        "timing_forward": "Somente modelo, com entradas no dispositivo (eventos CUDA ou perf_counter).",
        "timing_server": (
            "Dos bytes em memória até a probabilidade da classe positiva: decodificação, "
            "pré-processamento, transferência, forward e softmax. Não inclui disco, "
            "upload, interface, carregamento do checkpoint nem aquecimento."
        ),
    }
    backends = getattr(torch, "backends", None)
    cudnn = getattr(backends, "cudnn", None)
    matmul = getattr(getattr(backends, "cuda", None), "matmul", None)
    protocol.update({
        "cudnn_benchmark": getattr(cudnn, "benchmark", None),
        "cudnn_deterministic": getattr(cudnn, "deterministic", None),
        "cudnn_allow_tf32": getattr(cudnn, "allow_tf32", None),
        "matmul_allow_tf32": getattr(matmul, "allow_tf32", None),
    })
    (output / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    (output / "status.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
    return output
