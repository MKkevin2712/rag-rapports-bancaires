# Image de l'application Streamlit. Ollama tourne en dehors du conteneur (sur la machine hôte),
# et les données (PDF, base Chroma, résultats) sont montées depuis le disque : voir docker-compose.yml.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.0 /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1

WORKDIR /app

# 1. Les dépendances d'abord : cette couche reste en cache tant que pyproject.toml et uv.lock ne changent pas
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

# 2. Puis le code du projet
COPY src ./src
COPY scripts ./scripts
COPY streamlit_app.py ./
COPY data/evaluation ./data/evaluation
RUN uv sync --locked --no-dev

ENV PATH="/app/.venv/bin:$PATH" \
    RAG_RACINE=/app \
    OLLAMA_URL=http://host.docker.internal:11434

EXPOSE 8501
CMD ["streamlit", "run", "streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
