"""Estilo e exportação comuns às figuras dos notebooks do TCC."""

from pathlib import Path

import matplotlib.pyplot as plt


CORES_CLASSE = {"Normal": "#C7EBA7", "Espessado": "#EBA7A7"}
CONTORNOS_CLASSE = {"Normal": "#426B32", "Espessado": "#994040"}
CORES_AJUSTE = {"full": "#BFA7EA", "partial": "#EAA7DE"}
CORES_FAMILIA = {"cnn": "#A7DAEB", "transformer": "#BFA7EA"}


def configurar_figuras() -> None:
    """Usa a fonte padrão de Matplotlib e linhas pretas discretas."""
    plt.style.use("default")
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": "black",
            "grid.alpha": 0.14,
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "pdf.fonttype": 42,
        }
    )


def mostrar_figura(fig, pasta: Path, nome: str) -> None:
    """Salva o PDF com fonte incorporada e exibe a figura no notebook."""
    pasta.mkdir(parents=True, exist_ok=True)
    fig.savefig(pasta / f"{nome}.pdf", bbox_inches="tight", pad_inches=0.07)
    plt.show()
