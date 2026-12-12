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
Compose sets internal URLs and DB hosts; host tools use `127.0.0.1:5432`.
Service SQL uses unqualified table names with `<service>, public` in `search_path`.
Tables and Alembic version records remain in the existing service schemas until the next migration.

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
Clio stores file observations in S3: private SDO under `argus-private/images/SDO`,
public AIA under `argus-public/images/AIA`, other sources under `argus-private/observations`.
`clio.files` stores object references; `clio.file_observation` stores their context. Catalogs read metadata from PostgreSQL; file content stays in S3.
After updating Clio, event reads require one successful DONKI collection to prepare normalized metadata.
DONKI keeps current events by source ID; successful polls replace each endpoint's set without accumulating DB snapshots.
Production `S3_PUBLIC_BASE_URL` defaults to `https://media.argussun.com`. Prophet commands use
`S3_ACCESS_KEY_ID`/`S3_SECRET_ACCESS_KEY` with read/write access; charts use `argus-public/forecasts/summary/`.
PROSWIN and the Go Prophet API use `S3_READ_ACCESS_KEY_ID`/`S3_READ_SECRET_ACCESS_KEY`.
The Go API reads forecast objects from `argus-private` and the prepared summary from
the read-only `data/prophet` mount.
Forecast writes default to `prophet.artifact_storage: database`. Set
`PROPHET_ARTIFACT_STORAGE=s3` for Prophet jobs and the worker after updating all
readers and checking that verification can read from `argus-private`.

One-time local archive migration (after migrating Clio):
```bash
./argus compose run --rm --no-deps -v ./data/observations:/legacy/observations:ro clio-worker .venv/bin/python -m clio.migrate_local_files --root /legacy/observations
./argus compose run --rm --no-deps -v ./data/observations:/legacy/observations:ro clio-worker .venv/bin/python -m clio.migrate_local_files --root /legacy/observations --apply
```
Scientific SDO migration selects only AIA171/AIA211 in the latest 96 hourly slots; other NPZs are counted as `skipped`.
Both commands accept `--kind` and `--limit`. Errors produce exit code 1; reruns preserve uploaded objects. Local files are retained.

Hourly cleanup retains scientific SDO for 96 hours, latest public AIA per channel, GONG/GOES for their configured backfill windows, and DONKI/ENLIL for `clio.solar_wind_events.retention_days` (30 by default).
DONKI stores unchanged polls without duplicate payloads; cleanup also compacts existing duplicates. Unreferenced objects older than 15 minutes are deleted in batches of up to 1000 per source; failed deletions are retried.

Workers collect and generate automatically. [Manual commands](docs/commands.md).

Data mounts follow [service ownership](docs/architecture.md#runtime-ownership).
Prophet demo caches use `data/demo`;

### Agent-assisted development

Open the repository root in VS Code. Start a task with its [specialist](.harness/agents.md)
and expected result. The agent submits every task for [independent review](.harness/workflow.md) before reporting completion.
Keep task state in its issue or handoff using the [task template](.harness/task.md).

> Have clio investigate duplicate observation receipts after a retry.
> Preserve the original file reference.

Project profiles live in [`.codex/agents/`](.codex/agents/) and [`.claude/agents/`](.claude/agents/).
Antigravity reads the root `AGENTS.md`.

### Development checks

```bash
./dev check --explain            # Show affected checks and the files that selected them
./dev check                      # Run them, stopping on the first failure
./dev check --base origin/master # Include committed changes on the current branch
```

The default includes staged, unstaged and untracked files in the main Git repository.
Before review, `./dev check` runs Ruff on changed Python files, gofmt on changed Go files,
`go vet` on their packages and ESLint on changed web sources. Changing the web lint configuration
triggers a full web lint. The first Python lint run uses uv to fetch the pinned Ruff version.
Files without a matching check are listed. Private checkouts have their own Git history.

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

A release installs its bundle in the project root and pulls `latest` images.
Rolling deployments start all HTTP services in the opposite blue/green color. After readiness and smoke
checks, one nginx reload switches traffic. Old containers stop after requests drain.
Workers remain single-instance and update separately.
One `internal-router` nginx serves Clio/Prophet/Intelligence/API/frontend on ports
8101–8105, bound to their service networks.

Smoke checks cover HTML/static assets, observations, forecasts and
Intelligence reads. No inference runs. Models/metrics use verified artifact bundles;
configs are versioned. Demo data remains worker-owned; old frontend assets are retained.

Rolling is the default. Use `--maintenance` if a migration requires downtime.
Clio migration `20261127_split_file_observations` requires `--maintenance` because the previous Clio release uses the removed `source_id` column.
Each deployment runs `alembic upgrade head` for all four databases. In rolling
mode, workers pause while HTTP stays online. Migrations use a 5s lock timeout
and 5min statement timeout.

Deployment waits up to 600s for running jobs to release `.deployment.lock` (`DEPLOY_LOCK_TIMEOUT`); timeout exits with status 75.

Maintenance creates a DB backup after stopping writers. Successful maintenance
retains the three newest backups. Failed backups remain `.partial`.
Keep operator env files and generated image references intact.
Production stores the active color in `.active-color`. The first deployment must
use `--maintenance`; maintenance always starts green and writes this marker.
`./argus` defaults to dev; production sets `.argus-mode` to `prod`.

`internal-router` uses upstream keep-alive with Nginx 1.27.3+. Releases reuse the router container.

Local deployment uploads the bundle, then `.release` and `.release_manifest`. CI runs `/var/www/deploy.sh`. The bundle includes models, metrics and `demo/current.json`; deployment verifies its checksum before installation.

Import the [Website traffic dashboard](docs/monitoring/website-traffic.json) into Grafana and select the existing Loki source. It shows requests that reach Argus Nginx after deployment.

## Maintenance and recovery

Maintenance serves a page with HTTP 503 and `Retry-After: 60`. If a migration fails, the page stays active. `.maintenance-recovery.json` records the previous state and verified backup. Restore and verify the database and previous services before clearing the checkpoint and running `./argus compose stop maintenance`.

Use `/var/www/argus` in production. Manual schema commands lock operations but do
not stop writers or back up DBs; do both first. Credential changes require container recreation.

Failed HTTP replacements restore the previous route; completed replacements remain
active. Rerun the same release to recover an interrupted switch and finish deployment.
Use `argus` for production commands/logs; it selects active HTTP slots. Bare
`docker compose up` bypasses this state. DB rollback is manual. Preserve `.active-color`
and stopped previous slots for recovery.

[Commands](docs/commands.md) · [Architecture](docs/architecture.md)

Clio serves HTTP from `clio` and runs collection and migrations from `clio-worker`. Logs: `./argus logs clio`.
Deployment installs `cronjobs.txt` for Nginx bootstrap. Prophet and Intelligence run scheduled jobs in their workers.
