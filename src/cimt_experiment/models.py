from __future__ import annotations

import os
from functools import partial
from pathlib import Path
from typing import Any

import torch
from torch import nn

class DemographicMLP(nn.Module):
    """Transforma idade normalizada e genero one-hot em um embedding clinico."""

    def __init__(self, hidden_sizes: list[int]) -> None:
        super().__init__()
        if not hidden_sizes:
            raise ValueError("A MLP demografica deve possuir ao menos uma camada oculta.")
        layers: list[nn.Module] = []
        input_size = 3  # [idade normalizada, genero feminino, genero masculino]
        for output_size in hidden_sizes:
            layers.extend((nn.Linear(input_size, output_size), nn.ReLU()))
            input_size = output_size
        self.output_size = input_size
        self.layers = nn.Sequential(*layers)

    def forward(self, metadata: torch.Tensor) -> torch.Tensor:
        return self.layers(metadata)

class MultimodalCIMTModel(nn.Module):
    """Fusão tardia de OD e OE, com dados demográficos opcionais.

    O mesmo backbone processa os dois olhos em um único lote concatenado.
    Portanto, os pesos visuais são realmente compartilhados, e não existem
    duas CNNs independentes. O forward visual único também evita executar
    duas vezes o backbone e reduz o custo do processamento bilateral.
    use_demographics=False existe para isolar a contribuição das imagens
    durante a comparação dos pré-processamentos; o experimento principal
    mantém o ramo demográfico ativado.
    """
    
    def __init__(
        self,
        backbone: nn.Module,
        embedding_dim: int,
        demographic_hidden: list[int],
        classifier_hidden: list[int],
        classifier_dropout: float,
        use_demographics: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.use_demographics = use_demographics
        self.demographic = DemographicMLP(demographic_hidden) if use_demographics else None

        demographic_size = self.demographic.output_size if self.demographic else 0
        fusion_size = embedding_dim * 2 + demographic_size
        classifier_layers: list[nn.Module] = []
        input_size = fusion_size
        for output_size in classifier_hidden:
            classifier_layers.extend(
                (nn.Linear(input_size, output_size), nn.ReLU(), nn.Dropout(classifier_dropout))
            )
            input_size = output_size
        classifier_layers.append(nn.Linear(input_size, 2))
        self.classifier = nn.Sequential(*classifier_layers)

    def forward(
        self, right_eye: torch.Tensor, left_eye: torch.Tensor, metadata: torch.Tensor
    ) -> torch.Tensor:
        if right_eye.shape[0] != left_eye.shape[0]:
            raise ValueError("Os lotes de OD e OE devem possuir o mesmo número de pacientes.")

        # OD ocupa a primeira metade e OE a segunda. Assim o backbone, inclusive
        # suas camadas de BatchNorm, é chamado somente uma vez por passo. Depois
        # separamos os embeddings sem alterar a ordem da fusão bilateral usada
        # anteriormente: [embedding_OD, embedding_OE, dados_demográficos].
        patient_count = right_eye.shape[0]
        bilateral_images = torch.cat((right_eye, left_eye), dim=0)
        bilateral_embeddings = self.backbone(bilateral_images)
        right_embedding, left_embedding = bilateral_embeddings.split(patient_count, dim=0)

        embeddings = [right_embedding, left_embedding]
        if self.demographic is not None:
            embeddings.append(self.demographic(metadata))
        fused = torch.cat(embeddings, dim=1)
        return self.classifier(fused)

def _build_retfound_backbone() -> nn.Module:
    """Reproduz o encoder ViT-Large usado pelo RETFound oficial.

    O RETFound não é somente um vit_large_patch16_224 genérico. O código
    oficial usa global average pooling sobre os tokens das regiões da imagem
    e uma normalização fc_norm ao final. Manter esta pequena classe local
    evita depender de uma cópia completa do repositório externo.
    """
    try:
        from timm.models.vision_transformer import VisionTransformer
    except ImportError as exc:
        raise RuntimeError("Instale as dependências do projeto para usar o RETFound.") from exc

    # O timm atual já implementa o pooling usado pelo código oficial: calcula
    # a média somente dos tokens de patches (sem o token CLS) e aplica fc_norm.
    # Usar a implementação nativa também mantém compatibilidade com argumentos
    # recentes do timm, como attn_mask e is_causal.
    return VisionTransformer(
        img_size=224,
        patch_size=16,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        num_classes=0,
        global_pool="avg",
        fc_norm=True,
    )

def resolve_retfound_checkpoint(model_settings: dict[str, Any]) -> Path:
    """Localiza um peso local ou baixa o peso oficial para o cache persistente.

    checkpoint tem prioridade quando informado. Caso contrário, o arquivo é
    obtido do Hugging Face. O repositório é restrito: antes da primeira execução
    a pessoa deve aceitar as condições na página do modelo e definir HF_TOKEN.
    O token nunca é salvo no YAML nem nos resultados do experimento.
    """
    checkpoint = model_settings.get("checkpoint")
    if checkpoint:
        path = Path(checkpoint).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint RETFound não encontrado: {path}")
        return path

    repo_id = model_settings.get("hf_repo_id")
    filename = model_settings.get("hf_filename")
    if not repo_id or not filename:
        raise ValueError(
            "Configure checkpoint ou hf_repo_id/hf_filename para o modelo RETFound."
        )
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError("A dependência huggingface-hub não está instalada.") from exc

    token = os.environ.get("HF_TOKEN") or None
    try:
        return Path(hf_hub_download(repo_id=repo_id, filename=filename, token=token))
    except Exception as exc:
        raise RuntimeError(
            "Não foi possível obter os pesos do RETFound. Aceite as condições em "
            f"https://huggingface.co/{repo_id}, crie um token de leitura e defina "
            "HF_TOKEN no arquivo .env ao lado do docker-compose.yaml."
        ) from exc

def _load_retfound_weights(backbone: nn.Module, checkpoint: str | Path) -> None:
    """Carrega e valida os pesos oficiais do RETFound no encoder visual."""
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(
            "Checkpoint RETFound nao encontrado. Defina models[].checkpoint no config.yaml."
        )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload.get("model", payload.get("state_dict", payload))
    if not isinstance(state, dict):
        raise ValueError("O checkpoint RETFound não contém um state_dict válido.")

    expected = backbone.state_dict()
    compatible: dict[str, torch.Tensor] = {}
    for original_key, value in state.items():
        key = original_key.removeprefix("module.").removeprefix("backbone.")
        if key in expected and expected[key].shape == value.shape:
            compatible[key] = value

    # O checkpoint MAE possui partes do decodificador que não pertencem ao
    # classificador. Elas são ignoradas, mas exigimos que quase todo o encoder
    # tenha sido reconhecido para detectar checkpoint/arquitetura incorretos.
    loaded_parameters = sum(value.numel() for value in compatible.values())
    expected_parameters = sum(value.numel() for value in expected.values())
    loaded_fraction = loaded_parameters / expected_parameters
    critical_keys = {"patch_embed.proj.weight", "pos_embed", "blocks.23.norm2.weight"}
    missing_critical = critical_keys.difference(compatible)
    if loaded_fraction < 0.98 or missing_critical:
        raise ValueError(
            "Checkpoint incompatível com o encoder RETFound: "
            f"{loaded_fraction:.1%} dos parâmetros reconhecidos; "
            f"chaves essenciais ausentes={sorted(missing_critical)}."
        )
    backbone.load_state_dict(compatible, strict=False)

def build_model(model_settings: dict[str, Any], pretrained: bool = True) -> MultimodalCIMTModel:
    """Constroi o backbone e as duas MLPs usando apenas a configuracao recebida."""
    try:
        import timm
    except ImportError as exc:
        raise RuntimeError("Instale as dependencias do projeto para construir os modelos.") from exc
    is_retfound = model_settings["tag"] == "retfound"
    if is_retfound:
        backbone = _build_retfound_backbone()
        if pretrained:
            checkpoint = resolve_retfound_checkpoint(model_settings)
            _load_retfound_weights(backbone, checkpoint)
    else:
        backbone = timm.create_model(
            model_settings["timm_name"], pretrained=pretrained, num_classes=0
        )
    # Alguns modelos do timm, especialmente MobileNetV3, possuem uma projeção
    # final antes da saída sem classificação. Neles num_features descreve
    # o último mapa convolucional (576), enquanto head_hidden_size é a
    # dimensão realmente retornada por forward (1024).
    embedding_dim = _backbone_embedding_dim(backbone)
    architecture = model_settings["architecture"]
    return MultimodalCIMTModel(
        backbone,
        embedding_dim,
        demographic_hidden=architecture["demographic_hidden"],
        classifier_hidden=architecture["classifier_hidden"],
        classifier_dropout=architecture["classifier_dropout"],
        use_demographics=architecture.get("use_demographics", True),
    )

def _backbone_embedding_dim(backbone: nn.Module) -> int:
    """Retorna a dimensão efetivamente produzida por backbone(image)."""
    head_size = getattr(backbone, "head_hidden_size", None)
    feature_size = getattr(backbone, "num_features", None)
    output_size = head_size or feature_size
    if not output_size:
        raise ValueError("O backbone não informa a dimensão do embedding de saída.")
    return int(output_size)

def configure_fine_tuning(model: MultimodalCIMTModel, family: str, strategy: str) -> None:
    """Define quais pesos recebem gradientes nas estrategias full e partial."""
    if strategy not in {"full", "partial"}:
        raise ValueError(f"Estrategia de fine-tuning invalida: {strategy}")
    for parameter in model.parameters():
        parameter.requires_grad = True
    if strategy == "full":
        return
    for parameter in model.backbone.parameters():
        parameter.requires_grad = False

    if family == "transformer":
        transformer_blocks = _transformer_blocks(model.backbone)
        if len(transformer_blocks) < 3:
            raise ValueError("Nao foi possivel identificar os tres blocos finais do Transformer.")
        # A metodologia mantem treinaveis somente os tres blocos finais.
        for block in transformer_blocks[-3:]:
            for parameter in block.parameters():
                parameter.requires_grad = True
        for name in ("norm", "fc_norm"):
            layer = getattr(model.backbone, name, None)
            if layer is not None:
                for parameter in layer.parameters():
                    parameter.requires_grad = True
        return

    stages = _cnn_stages(model.backbone)
    if not stages:
        raise ValueError("Nao foi possivel identificar o ultimo estagio da CNN.")
    # Para CNNs, somente o ultimo estagio convolucional e descongelado.
    for parameter in stages[-1].parameters():
        parameter.requires_grad = True

def _cnn_stages(backbone: nn.Module) -> list[nn.Module]:
    if hasattr(backbone, "layer4"):
        return [backbone.layer4]
    if hasattr(backbone, "features"):
        features = backbone.features
        if hasattr(features, "denseblock4"):
            return [nn.Sequential(features.denseblock4, getattr(features, "norm5", nn.Identity()))]
        if isinstance(features, nn.Sequential):
            return [features[-1]]
    if hasattr(backbone, "blocks"):
        blocks = backbone.blocks
        return [blocks[-1]]
    return []

def _transformer_blocks(backbone: nn.Module) -> list[nn.Module]:
    if hasattr(backbone, "blocks"):
        return list(backbone.blocks)
    if hasattr(backbone, "layers"):
        blocks: list[nn.Module] = []
        for layer in backbone.layers:
            if hasattr(layer, "blocks"):
                blocks.extend(list(layer.blocks))
        return blocks
    return []
