# Clio Go API

From the repository root, run `./argus compose up -d --build clio`. The dev API listens on `127.0.0.1:8001`.

For `go run .` apply the Clio migrations and set the five `CLIO_DB_*` variables and `OBSERVATIONS_SERVICE_TOKEN`. Set `S3_PUBLIC_BUCKET` and `S3_PUBLIC_BASE_URL` to serve SDO images. Use the same bucket for the Clio worker. `CLIO_HTTP_ADDR` defaults to `:8000`.

HTTP timestamps use RFC3339 in UTC. Responses use the `Z` suffix.

`/internal/v1/observations/history` returns normalized hourly observations with RFC3339 `from` and `to` and optional `metrics`. `/internal/v1/observations/latest` returns the latest measurement by `observed_at` in `data.samples`, keyed by metric.

`GET /internal/v1/observations/operational?metrics=v,n,bx,by,bz,bt&max_age_minutes=240` returns stored measurements dated at or after the request time minus `max_age_minutes`. The default age is 240 minutes and the supported range is 1–527040 minutes. Both `/latest` and `/operational` accept the same `metrics` filter and default to all supported metrics.

`/internal/v1/files?observation=goes,gong` returns the latest file for each requested observation. Supply one observation with `start` and `end` for file history.

Test with `go test ./...`. For PostgreSQL contract checks, set `TEST_DATABASE_ADMIN_DSN` to an isolated PostgreSQL server and run `apps/clio/.venv/bin/python -m pytest --rootdir=. --confcutdir=. --import-mode=importlib apps/clio/tests/integration/test_go_api.py` from the repository root.
