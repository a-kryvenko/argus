FROM python:3.12-slim

WORKDIR /var/www/apps/api

COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/

COPY apps/api/pyproject.toml apps/api/uv.lock ./

RUN uv sync --frozen --no-cache --no-install-local

COPY packages/common /var/www/packages/common
COPY packages/clio-contracts /var/www/packages/clio-contracts
COPY apps/prophet/api-go/publicforecast/catalog.json /var/www/apps/prophet/api-go/publicforecast/catalog.json

COPY apps/api/src ./src
COPY apps/api/alembic.ini ./alembic.ini

RUN uv sync --frozen --no-cache

ENV PATH="/var/www/apps/api/.venv/bin:$PATH"

EXPOSE 8000

CMD ["api", "serve"]
