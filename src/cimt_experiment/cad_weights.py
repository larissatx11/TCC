"""Download do checkpoint publicado do CAD, independente da interface."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .cad_inference import CADModelError

DEFAULT_CHECKPOINT = "resultados/modelos_frequencia/swin_t_full.pt"
HF_REPOSITORY = "larissatx/arteria-swin-t"
HF_REVISION = "4e2c810f9b4875d14b00689ad86dc5b6170ecf20"
HF_FILENAME = "swin_t_full.pt"
EXPECTED_SHA256 = "3aad5adc89bb7ba49aff088a9576e7230d6ca13d9b22d453d713f4fa9edc48f2"


def download_default_checkpoint() -> Path:
    """Reutiliza o cache do Hub e valida os bytes antes de carregar o modelo.

    Versão e hash correspondem ao recibo verificado na publicação.
    Não envia tokens nem escreve no volume resultados (somente leitura).
    """
    try:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(
            repo_id=HF_REPOSITORY,
            filename=HF_FILENAME,
            revision=HF_REVISION,
            token=False,
        ))
        with path.open("rb") as stream:
            actual_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    except Exception as exc:
        # A causa fica nos logs, não na mensagem apresentada ao usuário.
        raise CADModelError(
            f"Não foi possível obter {HF_FILENAME} de {HF_REPOSITORY}. "
            "Confira a conexão com o Hugging Face e a permissão de escrita no cache."
        ) from exc
    if actual_hash != EXPECTED_SHA256:
        raise CADModelError(
            "O checkpoint baixado não corresponde ao SHA-256 esperado. "
            "O modelo não será carregado; confira ou remova a cópia corrompida do cache."
        )
    return path
