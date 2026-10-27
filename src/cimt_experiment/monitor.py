"""Monitor leve para registrar GPU e memória do host durante treinos longos."""

from __future__ import annotations

import argparse
import csv
import os
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


GPU_FIELDS = [
    "index",
    "name",
    "pci.bus_id",
    "temperature.gpu",
    "utilization.gpu",
    "utilization.memory",
    "memory.used",
    "memory.total",
    "power.draw",
    "power.limit",
    "clocks.current.sm",
    "clocks.current.memory",
    "pstate",
]
CSV_FIELDS = [
    "recorded_at_utc",
    "gpu_index",
    "gpu_name",
    "pci_bus_id",
    "temperature_c",
    "gpu_utilization_percent",
    "memory_utilization_percent",
    "memory_used_mib",
    "memory_total_mib",
    "power_draw_w",
    "power_limit_w",
    "sm_clock_mhz",
    "memory_clock_mhz",
    "pstate",
    "load_1m",
    "load_5m",
    "load_15m",
    "memory_available_gib",
    "swap_free_gib",
    "monitor_error",
]


def _memory_info() -> tuple[float, float]:
    values: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            key, raw = line.split(":", 1)
            values[key] = int(raw.strip().split()[0])
    except (OSError, ValueError, IndexError):
        return float("nan"), float("nan")
    return (
        values.get("MemAvailable", 0) / 1024**2,
        values.get("SwapFree", 0) / 1024**2,
    )


def _gpu_rows() -> list[list[str]]:
    command = [
        "nvidia-smi",
        f"--query-gpu={','.join(GPU_FIELDS)}",
        "--format=csv,noheader,nounits",
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=15, check=True)
    return [
        [part.strip() for part in line.split(",")]
        for line in result.stdout.splitlines()
        if line.strip()
    ]


def monitor(output: Path, interval_seconds: float) -> None:
    """Grava e faz flush a cada coleta para preservar dados antes de travamentos."""
    output.parent.mkdir(parents=True, exist_ok=True)
    running = True

    def stop(_signum, _frame) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        stream.flush()
        while running:
            recorded_at = datetime.now(timezone.utc).isoformat()
            load_1m, load_5m, load_15m = os.getloadavg()
            memory_available, swap_free = _memory_info()
            try:
                rows = _gpu_rows()
                for gpu in rows:
                    values = (gpu + [""] * len(GPU_FIELDS))[: len(GPU_FIELDS)]
                    writer.writerow(
                        dict(
                            zip(
                                CSV_FIELDS,
                                [
                                    recorded_at,
                                    *values,
                                    load_1m,
                                    load_5m,
                                    load_15m,
                                    memory_available,
                                    swap_free,
                                    "",
                                ],
                            )
                        )
                    )
            except Exception as error:
                writer.writerow(
                    {
                        "recorded_at_utc": recorded_at,
                        "load_1m": load_1m,
                        "load_5m": load_5m,
                        "load_15m": load_15m,
                        "memory_available_gib": memory_available,
                        "swap_free_gib": swap_free,
                        "monitor_error": f"{type(error).__name__}: {error}",
                    }
                )
            stream.flush()
            # O custo é desprezível em uma coleta a cada poucos segundos e
            # aumenta a chance de preservar a última amostra após falha do SO.
            try:
                os.fsync(stream.fileno())
            except OSError:
                # Alguns sistemas de arquivos montados pelo Docker não expõem
                # fsync; o flush acima ainda preserva o comportamento normal.
                pass
            deadline = time.monotonic() + interval_seconds
            while running and time.monotonic() < deadline:
                time.sleep(min(0.25, max(0.0, deadline - time.monotonic())))


def main() -> None:
    parser = argparse.ArgumentParser(description="Monitor de recursos do treinamento")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--interval", type=float, default=5.0)
    arguments = parser.parse_args()
    if arguments.interval <= 0:
        raise ValueError("--interval deve ser positivo.")
    monitor(arguments.output, arguments.interval)


if __name__ == "__main__":
    main()
