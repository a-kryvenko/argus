# Commands

`./argus help` and `./argus <service> --help` list options.
The wrapper selects dev/prod Compose and loads env files.
Compose files live in `.infra/`. The wrapper merges `docker-compose.yml` with `docker-compose.dev.yml` or `docker-compose.prod.yml`.
Production uses the installed Compose files; `.active-color` selects blue/green services.
[First startup](../README_DEPLOY.md#local-development).

## Service processes

```bash
./argus compose up -d --wait
pnpm dev                         # Local frontend
./argus compose restart ouroboros clio-worker        # Python source changes
./argus compose up -d --build ouroboros clio-worker # Dependency changes
./argus compose up -d --build public-api-blue # Go source changes
./argus compose down
```

Restart all affected Python services after editing shared packages.

Public API docs are at `http://localhost:8003/api/v1/docs`. The dashboard API listens on port 8000.
Edit the Go routes and types to update the generated `/api/v1/openapi.json`.

## Databases

Services: `api`, `clio`, `prophet`, `intelligence`.

| Command | Purpose |
| --- | --- |
| `./argus db provision [--apply]` | Preview/create owners and databases |
| `./argus db backup` | Upload dumps of all databases to S3; [setup and restore](../README_DEPLOY.md#database-backups) |
| `./argus db migrate` | Upgrade all services; stop on first error |
| `./argus <service> migrate` | Upgrade one service to head |
| `./argus <service> migration create -m "description"` | Create a migration; dev only |
| `./argus <service> migration current` / `history` | Inspect revisions |
| `./argus <service> migration downgrade <revision>` | Downgrade; may delete data |

API/Clio creation supports `--autogenerate`; Prophet/Intelligence use handwritten migrations.
Manual migrations do not stop writers or create backups.

## Clio

Backfill fills missing native slots within `clio.observations.*.backfill_days`.
Published means need only a recent release.
Cleanup uses `clio.retention`; restored originals must match their SHA256.
Live collection: `ouroboros`. Scheduler: `clio-worker`. Logs: `./argus logs clio`.

## Prophet

| Command | Purpose |
| --- | --- |
| `./argus prophet serve [--host HOST] [--port 8000]` | Serve published forecasts |
| `./argus prophet generation [product]` | Generate and publish active products by default |
| `./argus prophet summary` | Prepare local summary and upload SVGs to S3 |
| `./argus prophet verification [product]` | Verify saved releases against observations |
| `./argus prophet verification-summary` | Refresh the prepared rolling verification response |
| `./argus prophet cleanup [--apply]` | Preview or clear run diagnostics older than 7 days |
| `./argus prophet cleanup --artifacts [--apply]` | Preview or expire unpublished artifacts after 30 days and orphaned S3 objects after 24 hours |

Generation products: [catalog](../apps/prophet/README.md#products), `all`, or `regular` (all except `solar-wind-events`).
Successes publish independently; any selected failure produces a nonzero exit.
Verification defaults to speed; window: `prophet.verification_days` (30 days).
Artifact cleanup preserves all published releases and runs daily.

## Intelligence

| Command | Purpose |
| --- | --- |
| `./argus intelligence worker` | Refresh spacecraft assessments |
| `./argus intelligence check [atmospheric-density\|solar-wind-events]` | Check forecast input integrity |

Risk assessment uses [density-advisory HTTP routes](density-advisory.md#service-contract).

## Diagnostics

| Route | Purpose |
| --- | --- |
| Clio `/internal/v1/observations/latest`, `/internal/v1/files` | Latest numeric and file observations |
| Prophet `/internal/v1/forecasts/status` | All products: release freshness and latest attempt |
| API `/api/v1/health/live`, `/api/v1/health/ready` | HTTP process/readiness |
| Clio, Prophet `/health/ready` | HTTP readiness |
| Intelligence `/health/live`, `/health/ready` | HTTP process/readiness |

Internal data routes require service tokens. Reads do not collect or generate.

## Users

```bash
./argus api user --help
```

## Logs

```bash
./argus logs [service] [--tail N] [-f]
```

Default: last 100 lines; no service selects all. `clio` selects the HTTP service;
`prophet` includes HTTP. Processes can also be selected individually.
Production adds `frontend`, `nginx` and `alloy`.

[Historical demo](demo-mode.md) · [Deployment](../README_DEPLOY.md)
