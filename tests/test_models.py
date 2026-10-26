import torch
from torch import nn

from cimt_experiment.models import MultimodalCIMTModel, _backbone_embedding_dim


class DummyBackbone(nn.Module):
    """Backbone mínimo para testar apenas a lógica de fusão."""

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        # Produz quatro características por imagem, como um backbone real faria.
        return image.mean(dim=(2, 3))[:, :1].repeat(1, 4)


def test_image_only_model_ignores_demographic_values() -> None:
    model = MultimodalCIMTModel(
        backbone=DummyBackbone(),
        embedding_dim=4,
        demographic_hidden=[4],
        classifier_hidden=[3],
        classifier_dropout=0.0,
        use_demographics=False,
    ).eval()
    right = torch.ones(2, 3, 8, 8)
    left = torch.full((2, 3, 8, 8), 2.0)
    metadata_a = torch.zeros(2, 3)
    metadata_b = torch.ones(2, 3)

    with torch.inference_mode():
        output_a = model(right, left, metadata_a)
        output_b = model(right, left, metadata_b)

    assert model.demographic is None
    assert output_a.shape == (2, 2)
    assert torch.equal(output_a, output_b)


def test_backbone_output_dimension_prefers_head_projection() -> None:
    backbone = DummyBackbone()
    backbone.num_features = 576
    backbone.head_hidden_size = 1024

    assert _backbone_embedding_dim(backbone) == 1024
