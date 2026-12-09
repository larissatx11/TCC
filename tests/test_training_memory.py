import torch
from torch import nn

from cimt_experiment.training import (
    _memory_optimization_settings,
    _set_gradient_checkpointing,
)


def test_gradient_checkpointing_is_enabled_only_for_retfound() -> None:
    cuda = torch.device("cuda:0")

    assert _memory_optimization_settings({"tag": "retfound"}, cuda) == {
        "gradient_checkpointing": True,
    }
    assert _memory_optimization_settings({"tag": "resnet50"}, cuda) == {
        "gradient_checkpointing": False,
    }


def test_gradient_checkpointing_does_not_depend_on_device() -> None:
    settings = _memory_optimization_settings(
        {"tag": "retfound"}, torch.device("cpu")
    )

    assert settings["gradient_checkpointing"] is True


class CheckpointBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enabled = False

    def set_grad_checkpointing(self, enable: bool = True) -> None:
        self.enabled = enable


class Wrapper(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = CheckpointBackbone()


def test_gradient_checkpointing_uses_backbone_native_switch() -> None:
    model = Wrapper()

    _set_gradient_checkpointing(model, True)
    assert model.backbone.enabled is True

    _set_gradient_checkpointing(model, False)
    assert model.backbone.enabled is False
