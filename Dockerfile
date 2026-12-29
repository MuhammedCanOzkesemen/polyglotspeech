# The product for a processor: the page, its server, and the engines of all three languages. The
# models are not in the image; the first start downloads them into /models. How to use it:
# docs/deployment.md. Both images below are pinned by their content.
FROM ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f AS uv

FROM python:3.12-slim-trixie@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76 AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE THIRD_PARTY_NOTICES.md ./
COPY requirements requirements
RUN uv sync --locked --extra asr --no-dev --no-install-project --no-cache \
    && uv pip install --no-cache --constraint requirements/notebook-constraints.txt --requirement requirements/engines.txt
COPY src src
RUN uv sync --locked --extra asr --no-dev --no-editable --inexact --no-cache

FROM python:3.12-slim-trixie@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76
RUN useradd --uid 10001 --create-home app && install -d -o app -g app /models
COPY --from=build /app/.venv /app/.venv
COPY LICENSE THIRD_PARTY_NOTICES.md /app/
ENV PATH=/app/.venv/bin:$PATH HF_HOME=/models HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
USER app
WORKDIR /app
VOLUME /models
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20m --start-interval=5s \
    CMD ["python", "-c", "import urllib.request as r; r.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"]
ENTRYPOINT ["polyglotspeech", "serve", "--host", "0.0.0.0"]
CMD ["--route", "pl=cohere-transcribe-2", "--route", "en=cohere-transcribe-2", "--sound-check", "en"]
