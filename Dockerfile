# Mimic in a container: the dashboard, the demo app, and a headless Chromium for the agent.
# The models run in the "ollama" service of docker-compose.yml (on the GPU when there is one).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright

COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /uvx /bin/
# Playwright's own Node.js needs libatomic, which the slim image does not have.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libatomic1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app

# Dependencies first: they change less often than the code, so this layer stays cached.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --extra ml --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev --extra ml \
    && uv run playwright install --with-deps chromium \
    && rm -rf /root/.cache

RUN useradd --create-home --uid 1000 mimic && mkdir /data && chown mimic /data
USER mimic

# The dashboard has no sign-in: inside the container it listens on every interface, and the
# compose file publishes it on 127.0.0.1 of the host only.
ENV PATH=/app/.venv/bin:$PATH \
    MIMIC_HOME=/data \
    MIMIC_BIND=0.0.0.0 \
    MIMIC_TRACKING=off \
    OLLAMA_HOST=http://ollama:11434

VOLUME /data
EXPOSE 8765 8001
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/metrics')"
CMD ["mimic", "start", "--no-open"]
