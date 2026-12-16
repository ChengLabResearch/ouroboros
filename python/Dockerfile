FROM python:3.11.12-slim-bookworm@sha256:dbf1de478a55d6763afaa39c2f3d7b54b25230614980276de5cacdde79529d0c AS builder

ENV POETRY_NO_INTERACTION=1 \
    POETRY_VIRTUALENVS_IN_PROJECT=1 \
    POETRY_VIRTUALENVS_CREATE=1 \
    POETRY_CACHE_DIR=/tmp/poetry_cache \
    DCONF_DISABLE_ASYNC=1

RUN apt-get update -y \
    && apt-get install -y --no-install-recommends \
    g++ \
    libpq-dev \
    cargo \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Install the build tool outside the server's locked virtual environment.
RUN python -m venv /opt/poetry \
    && /opt/poetry/bin/pip install --no-cache-dir poetry==2.1.3 \
    && ln -s /opt/poetry/bin/poetry /usr/local/bin/poetry \
    && groupadd --gid 1000 nonroot \
    && useradd --uid 1000 --gid 1000 --no-create-home --shell /bin/bash nonroot

WORKDIR /app

COPY poetry.lock pyproject.toml ./
RUN touch README.md

RUN poetry install --without dev --no-root && rm -rf $POETRY_CACHE_DIR

ENV VIRTUAL_ENV=/app/.venv \
    PATH="/app/.venv/bin:$PATH"

COPY ./ouroboros ./ouroboros

ENTRYPOINT ["python", "-m", "ouroboros.docker_server"]
