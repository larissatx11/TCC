"""Teste curto de CUDA + NCCL + DDP em duas GPUs, sem usar o dataset do TCC.

Execute este arquivo somente por ``torchrun``. Ele não altera configurações nem
resultados científicos: treina uma rede artificial pequena por três épocas e
confere se os dois processos receberam dados distintos e terminaram com pesos
idênticos após a sincronização dos gradientes.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Teste sintético do DDP")
    parser.add_argument(
        "--output",
        type=Path,
        help="Opcional: grava o resumo em JSON; sem este argumento, apenas imprime.",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--expected-gpus", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA não está disponível dentro do contêiner.")

    # torchrun fornece estas variáveis para cada processo.
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    if world_size != arguments.expected_gpus:
        raise RuntimeError(
            f"Esperávamos {arguments.expected_gpus} ranks/GPU(s), mas torchrun iniciou {world_size}."
        )
    if torch.cuda.device_count() < world_size:
        raise RuntimeError(
            f"O PyTorch vê {torch.cuda.device_count()} GPU(s), mas o teste exige {world_size}."
        )

    # A documentação do PyTorch recomenda selecionar a GPU antes de criar o
    # grupo para evitar alocações acidentais ou contenção em cuda:0.
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    initialized = False
    try:
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            timeout=timedelta(seconds=120),
            device_id=device,
        )
        initialized = True
        gpu_name = torch.cuda.get_device_name(device)
        print(
            f"[rank {rank}] iniciado em {device}: {gpu_name}",
            flush=True,
        )

        # O tamanho é divisível por duas GPUs; assim os shards não precisam de
        # padding e podemos verificar exatamente que não houve sobreposição.
        generator = torch.Generator().manual_seed(2026)
        inputs = torch.randn(1024, 1024, generator=generator)
        labels = (inputs[:, :8].sum(dim=1) > 0).long()
        dataset = TensorDataset(inputs, labels)
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=42,
            drop_last=False,
        )
        loader = DataLoader(
            dataset,
            batch_size=32,  # batch global efetivo = 64 com duas GPUs
            sampler=sampler,
            shuffle=False,
            num_workers=0,  # isola CUDA/NCCL/DDP de qualquer problema de I/O
            pin_memory=True,
        )

        # Confere a divisão antes de treinar.
        sampler.set_epoch(0)
        local_indices = list(iter(sampler))
        shards: list[list[int] | None] = [None] * world_size
        dist.all_gather_object(shards, local_indices)
        valid_shards = torch.ones(1, dtype=torch.int32, device=device)
        if rank == 0:
            flattened = [index for shard in shards if shard is not None for index in shard]
            if len(flattened) != len(dataset) or len(set(flattened)) != len(dataset):
                valid_shards.zero_()
        dist.broadcast(valid_shards, src=0)
        if not valid_shards.item():
            raise RuntimeError("DistributedSampler repetiu ou omitiu amostras no teste.")

        # Modelo artificial com parâmetros suficientes para exercitar o
        # all-reduce do NCCL sem pressionar memória ou temperatura da máquina.
        torch.manual_seed(42)
        model = nn.Sequential(
            nn.Linear(1024, 2048),
            nn.GELU(),
            nn.Linear(2048, 256),
            nn.GELU(),
            nn.Linear(256, 2),
        ).to(device)
        model = DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            gradient_as_bucket_view=True,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss().to(device)

        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        started = perf_counter()
        local_samples = 0
        final_loss = float("nan")
        for epoch in range(arguments.epochs):
            sampler.set_epoch(epoch)
            loss_sum = 0.0
            for batch_inputs, batch_labels in loader:
                batch_inputs = batch_inputs.to(device, non_blocking=True)
                batch_labels = batch_labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits = model(batch_inputs)
                loss = criterion(logits, batch_labels)
                loss.backward()  # DDP sincroniza os gradientes nesta etapa.
                optimizer.step()
                loss_sum += loss.item()
                local_samples += batch_labels.shape[0]
            final_loss = loss_sum / len(loader)
            if rank == 0:
                print(
                    f"época {epoch + 1}/{arguments.epochs} | "
                    f"lotes por GPU={len(loader)} | perda_rank0={final_loss:.4f}",
                    flush=True,
                )

        torch.cuda.synchronize(device)
        elapsed = perf_counter() - started

        # Após cada optimizer.step, todas as réplicas devem possuir exatamente
        # os mesmos parâmetros. Comparamos cada rank à cópia do rank 0.
        parameter_vector = torch.nn.utils.parameters_to_vector(
            model.module.parameters()
        ).detach()
        rank_zero_vector = parameter_vector.clone()
        dist.broadcast(rank_zero_vector, src=0)
        max_difference = (parameter_vector - rank_zero_vector).abs().max()
        dist.all_reduce(max_difference, op=dist.ReduceOp.MAX)

        sample_total = torch.tensor(local_samples, dtype=torch.int64, device=device)
        dist.all_reduce(sample_total, op=dist.ReduceOp.SUM)
        peak_memory = torch.tensor(
            torch.cuda.max_memory_allocated(device) / 1024**2,
            dtype=torch.float64,
            device=device,
        )
        peak_memories = [torch.zeros_like(peak_memory) for _ in range(world_size)]
        dist.all_gather(peak_memories, peak_memory)
        gpu_names: list[str | None] = [None] * world_size
        dist.all_gather_object(gpu_names, gpu_name)

        if max_difference.item() > 1e-6:
            raise RuntimeError(
                f"Os pesos divergiram entre os ranks: diferença máxima={max_difference.item():.3e}."
            )
        expected_samples = len(dataset) * arguments.epochs
        if sample_total.item() != expected_samples:
            raise RuntimeError(
                f"Foram processadas {sample_total.item()} amostras; esperávamos {expected_samples}."
            )

        if rank == 0:
            result = {
                "status": "ok",
                "backend": dist.get_backend(),
                "world_size": world_size,
                "gpu_names": gpu_names,
                "epochs": arguments.epochs,
                "batch_size_per_gpu": loader.batch_size,
                "global_batch_size": loader.batch_size * world_size,
                "samples_processed": sample_total.item(),
                "parameter_max_difference": max_difference.item(),
                "elapsed_seconds": elapsed,
                "peak_memory_mib_by_gpu": [value.item() for value in peak_memories],
                "pytorch_version": torch.__version__,
                "cuda_runtime_version": torch.version.cuda,
                "nccl_version": ".".join(map(str, torch.cuda.nccl.version())),
            }
            if arguments.output is not None:
                arguments.output.parent.mkdir(parents=True, exist_ok=True)
                arguments.output.write_text(
                    json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
                )
            print("TESTE DDP APROVADO", flush=True)
            print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)

        dist.barrier(device_ids=[local_rank])
    finally:
        if initialized and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
