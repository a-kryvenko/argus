FROM python:3.12-slim

WORKDIR /var/www/apps/dashboard

COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/

RUN apt-get update \
    && apt-get install -y --no-install-recommends wget \
    && rm -rf /var/lib/apt/lists/*

COPY apps/dashboard/pyproject.toml apps/dashboard/uv.lock ./

RUN uv sync --frozen --no-cache --no-install-local

COPY packages/common /var/www/packages/common
COPY packages/gic /var/www/packages/gic

COPY apps/dashboard/src ./src
COPY apps/dashboard/alembic.ini ./alembic.ini

RUN uv sync --frozen --no-cache

ENV PATH="/var/www/apps/dashboard/.venv/bin:$PATH"

EXPOSE 8000

CMD ["dashboard", "serve"]
