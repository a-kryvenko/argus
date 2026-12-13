# Development and deployment

## Local development

Requires Docker Compose v2, Node.js 20.9+, pnpm 9, private `forecast-core` and
`intelligence-core`.

Configure `.env` / `.env.local` (local values override):

| Variables | Purpose |
| --- | --- |
| `DB_HOST/PORT/NAME/USER/PASSWORD` | Administrator; provisioning only |
| `API_DB_*`, `CLIO_DB_*`, `PROPHET_DB_*`, `INTELLIGENCE_DB_*` | Separate service owners: `HOST`, `PORT`, `NAME`, `USER`, `PASSWORD` |
| `OBSERVATIONS_SERVICE_TOKEN` | Clio, Prophet and API |
| `FORECASTS_SERVICE_TOKEN` | Prophet, Intelligence and API |
| `INTELLIGENCE_SERVICE_TOKEN` | Intelligence and API |
| `SDO_EMAIL` | SDO requests |
| `DASHBOARD_ORIGINS`, `DASHBOARD_COOKIE_SECURE` | Local: `http://localhost:3000`, `false` |

Use three distinct service tokens. Passwords are raw; single-quote values containing `$`.
Host tools use PostgreSQL at `127.0.0.1:5432`.
```bash
pnpm install --frozen-lockfile
mkdir -p data
./argus compose build
./argus compose up -d --wait postgres redis storage
./argus db provision --apply
./argus db migrate
./argus compose up -d --wait
pnpm dev
```

Frontend/API/Clio/Prophet: localhost ports 3000/8000/8001/8002.
Dev uses SeaweedFS (`storage`, persistent `seaweed-data` volume), with automatic
`argus-private`/`argus-public` buckets and separate writer/reader keys. Public files:
`http://localhost:8333/argus-public`; override with `DEV_S3_PORT` and `DEV_S3_PUBLIC_BASE_URL`.
Services use S3 directly in both environments. Production uses `S3_ENDPOINT_URL`,
`S3_ACCESS_KEY_ID`, `S3_SECRET_ACCESS_KEY` and optional `S3_REGION` (default `auto`).
Prophet workers need list and delete access under `argus-private/prophet/forecasts/`.
The Prophet API and PROSWIN use `S3_READ_ACCESS_KEY_ID` and `S3_READ_SECRET_ACCESS_KEY`.

One-time local archive migration (after migrating Clio):
```bash
./argus compose run --rm --no-deps -v ./data/observations:/legacy/observations:ro clio-worker .venv/bin/python -m clio.migrate_local_files --root /legacy/observations
./argus compose run --rm --no-deps -v ./data/observations:/legacy/observations:ro clio-worker .venv/bin/python -m clio.migrate_local_files --root /legacy/observations --apply
```
Scientific SDO migration selects only AIA171/AIA211 in the latest 96 hourly slots; other NPZs are counted as `skipped`.
Both commands accept `--kind` and `--limit`. Errors produce exit code 1; reruns preserve uploaded objects. Local files are retained.

[Manual commands](docs/commands.md) · [Service ownership](docs/architecture.md#runtime-ownership) · [Agent workflow](.harness/workflow.md)

### Development checks

```bash
./dev check --explain            # Show affected checks and the files that selected them
./dev check                      # Run them, stopping on the first failure
./dev check --base origin/master # Include committed changes on the current branch
```

## Production setup

Server: Bash, Python 3.10+, Docker Compose v2, rsync, flock; operator env files in `/var/www`.
Compose must support `pull --policy missing` and `up --wait`.
Local deployment installs `/var/www/deploy.sh`. It reads the release ID from `.release`, the manifest from `.release_manifest`, and applies `incoming/<release_id>`.

- Configure distinct DB owners, three service tokens, HTTPS dashboard origin and secure cookies.
- Preserve existing PostgreSQL credentials/volumes. Provisioning creates missing owners/databases; it does not rotate passwords.
- Configure SSH/private-checkout secrets from [argus-deploy.yml](.github/workflows/argus-deploy.yml). Authenticate server Docker to GHCR with `read:packages` access to all six images.
- Install release files, start PostgreSQL/Redis, provision and migrate before starting applications. Normal releases do not provision.
- `DEPLOY_MIN_AVAILABLE_MIB` defaults to 1024; each HTTP replacement requires this much available host RAM.

Keep API internal. Login limits: nginx 10 immediate attempts/IP, then one per
10 seconds; API 10 attempts/username per 15 minutes. nginx trusts client IPs only
from `172.20.0.0/16`; deploy edge and API changes together.

## Release

```bash
./deploy.sh                         # Checks and diagram generation
./deploy.sh -m "message"             # Also commits and pushes; no release
./deploy.sh patch|minor|major -m "message"       # Also uploads the bundle and tags the release
./deploy.sh patch -m "message" --maintenance    # Stops traffic and writers during migration
```

`minor`/`major` also require `-m`. Checks include web lint/types, Node, Playwright
and Python (`uv` required).

Diagrams require Python 3.10+, Java 21+ and curl. [Diagram commands](docs/architecture/README.md).

Rolling deployments migrate with workers paused, smoke-test the opposite blue/green slot, switch nginx, and drain the old slot. The deployment lock waits up to `DEPLOY_LOCK_TIMEOUT` seconds (default 600). Migrations have a 5s lock timeout and a 5min statement timeout.

Use `--maintenance` for the first deployment and for incompatible schema changes, including Clio `20261127_split_file_observations` and Prophet `20261213_artifact_s3_only`. Maintenance saves the three latest PostgreSQL backups. Verify S3 backup coverage separately.

[Grafana traffic dashboard](docs/monitoring/website-traffic.json)

## Maintenance and recovery

Run server commands from `/var/www` with `./argus` so Compose targets the active slot. Preserve `.active-color` and the stopped slots for recovery.

### Prophet S3 migration

1. On the old release, confirm `remaining=0` with `./argus prophet artifacts migrate-storage --dry-run`. Confirm the worker can list and delete in the forecast prefix.
2. Deploy with `--maintenance`. Check current and historical forecasts, then preview deletion with `./argus prophet cleanup --artifacts`. The worker applies retention daily.
3. In a maintenance window, connect to the database named by `PROPHET_DB_NAME` in `psql` as its owner or a DB admin. Run the following to reclaim space and compare relation sizes.

```sql
SET lock_timeout = '5s';
SELECT pg_total_relation_size('prophet.forecast_artifact');
VACUUM (FULL, ANALYZE) prophet.forecast_artifact;
SELECT pg_total_relation_size('prophet.forecast_artifact');
```

To restore the previous Prophet release, stop writers, run `./argus prophet migration downgrade 20261212_artifact_object_key`, and set the old writer to `PROPHET_ARTIFACT_STORAGE=s3`.

### Recovery

A failed maintenance migration keeps HTTP 503 active. Use `.maintenance-recovery.json` to find the verified backup and previous state. Restore and verify both before clearing the checkpoint and running `./argus compose stop maintenance`. To recover an interrupted rolling switch, rerun the same release.
