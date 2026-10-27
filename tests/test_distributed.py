import torch

from cimt_experiment.training import (
    DistributedContext,
    DistributedEvalSampler,
    _synchronize_model_buffers,
)


class _SizedDataset:
    def __init__(self, size: int) -> None:
        self.size = size

    def __len__(self) -> int:
        return self.size


def test_distributed_eval_sampler_covers_each_item_exactly_once() -> None:
    """Validação/teste não podem repetir pacientes para completar um shard."""
    dataset = _SizedDataset(11)
    shards = [
        list(DistributedEvalSampler(dataset, rank=rank, world_size=3))
        for rank in range(3)
    ]

    assert sorted(item for shard in shards for item in shard) == list(range(11))
    assert sum(len(shard) for shard in shards) == 11
    assert [len(shard) for shard in shards] == [4, 4, 3]


def test_distributed_eval_sampler_handles_more_ranks_than_items() -> None:
    dataset = _SizedDataset(2)
    shards = [
        list(DistributedEvalSampler(dataset, rank=rank, world_size=4))
        for rank in range(4)
    ]

    assert shards == [[0], [1], [], []]


def test_synchronize_model_buffers_is_noop_without_ddp(monkeypatch) -> None:
    """Uma GPU/CPU não deve tentar executar coletivos distribuídos."""
    model = torch.nn.BatchNorm1d(3)

    def unexpected_broadcast(*_args, **_kwargs):
        raise AssertionError("broadcast não deveria ser chamado")

    monkeypatch.setattr("cimt_experiment.training.dist.broadcast", unexpected_broadcast)
    _synchronize_model_buffers(model, DistributedContext())


def test_synchronize_model_buffers_broadcasts_every_buffer(monkeypatch) -> None:
    """BatchNorm possui média, variância e contador que precisam ser iguais."""
    model = torch.nn.Sequential(torch.nn.BatchNorm1d(3), torch.nn.Linear(3, 2))
    broadcasted = []

    def record_broadcast(tensor, src):
        broadcasted.append((tensor, src))

    monkeypatch.setattr("cimt_experiment.training.dist.broadcast", record_broadcast)
    context = DistributedContext(enabled=True, rank=0, local_rank=0, world_size=2, backend="nccl")
    _synchronize_model_buffers(model, context)

    assert len(broadcasted) == len(list(model.buffers())) == 3
    assert all(src == 0 for _, src in broadcasted)
