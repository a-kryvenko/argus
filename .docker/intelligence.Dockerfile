FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/

RUN apt-get update \
    && apt-get install -y --no-install-recommends wget \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /var/www/apps/intelligence

COPY apps/intelligence/pyproject.toml apps/intelligence/uv.lock ./

RUN uv sync --frozen --no-cache --no-install-local

COPY packages/intelligence-core /var/www/packages/intelligence-core
COPY packages/common /var/www/packages/common

COPY apps/intelligence/src ./src
COPY apps/intelligence/alembic.ini ./alembic.ini

RUN uv sync --frozen --no-cache

ENV PATH="/var/www/apps/intelligence/.venv/bin:$PATH"

CMD ["intelligence", "serve"]
