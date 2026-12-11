# O wheel CUDA do PyTorch já inclui cuDNN, cuBLAS e as demais bibliotecas
# necessárias em espaço de usuário. Portanto, não usamos uma segunda cópia
# dessas bibliotecas em uma imagem-base nvidia/cuda.
#
# O driver continua vindo do Windows/Linux hospedeiro por meio do NVIDIA
# Container Toolkit configurado pelo Docker Desktop.
FROM python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

# Somente bibliotecas de execução. Compilador, headers de Python e uma segunda
# instalação de Python não são necessários porque as dependências possuem
# wheels prontos para Python 3.11.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Copiar primeiro os arquivos de dependências preserva o cache desta camada
# quando apenas notebooks ou código do projeto forem alterados.
COPY requirements.txt pyproject.toml ./
COPY src ./src

# Instala explicitamente a variante CUDA 12.8 do PyTorch 2.8. Ao
# processar depois o requirements.txt, pip reconhece estas mesmas versões como
# já satisfeitas. O driver NVIDIA vem do hospedeiro e pode ser mais recente.
# PIP_NO_CACHE_DIR impede que os wheels baixados permaneçam dentro da imagem.
RUN python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install \
        --no-cache-dir \
        --retries 10 \
        --timeout 120 \
        --index-url https://download.pytorch.org/whl/cu128 \
        torch==2.8.0 torchvision==0.23.0 \
    && python -m pip install \
        --no-cache-dir \
        -r requirements.txt \
    && python -m pip install --no-cache-dir --no-deps -e .

EXPOSE 8888

# O token é fornecido pelo docker-compose.yaml, não gravado dentro da imagem.
CMD ["sh", "-c", "jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root --ServerApp.root_dir=/workspace --IdentityProvider.token=${JUPYTER_TOKEN}"]
