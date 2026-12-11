FROM python:3.11-slim-bookworm

ARG PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

RUN python -m pip install --index-url "${PYTORCH_INDEX_URL}" \
    torch==2.8.0 torchvision==0.23.0

COPY pyproject.toml ./
COPY src ./src
RUN python -m pip install ".[cad]"

COPY config.yaml ./
# Os pesos treinados são fornecidos pelo volume resultados, somente para leitura.
# Não gerar um modelo aleatório durante o build.
COPY .streamlit/config.toml ./.streamlit/config.toml
COPY apps/cad/app.py apps/cad/theme.css ./apps/cad/
COPY apps/cad/logo/ ./apps/cad/logo/
COPY apps/cad/static/ ./apps/cad/static/

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3).close()"]

CMD ["python", "-m", "streamlit", "run", "apps/cad/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--server.maxUploadSize=12", "--browser.gatherUsageStats=false"]
