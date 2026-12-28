# Development and deployment

## Local development

Use Bash, Python 3 and Docker Compose v2 with `up --wait` and service-specific
`down`. Check out the private repositories in `packages/forecast-core` and
`packages/intelligence-core`. Map `argus.local` to `127.0.0.1`.

```bash
printf 'dev\n' > .argus-mode
```

Keep the trailing newline. Without the file, `./argus` selects production and
`./dev` refuses to run. Compose reads `.env`, `.env.local`, then `.env.release`.
Put local credentials and overrides in `.env.local`.

| Settings | Local values |
| --- | --- |
| `DB_USER`, `DB_PASSWORD` | PostgreSQL administrator |
| `API_DB_*`, `CLIO_DB_*`, `PROPHET_DB_*`, `INTELLIGENCE_DB_*` | Set a distinct user and password per database. Dashboard uses `API_DB_*`. |
| `OBSERVATIONS_SERVICE_TOKEN`, `FORECASTS_SERVICE_TOKEN`, `INTELLIGENCE_SERVICE_TOKEN` | Three distinct, nonempty tokens |
| `DASHBOARD_ORIGINS`, `DASHBOARD_COOKIE_SECURE` | `http://argus.local`, `false` |
| `TURNSTILE_SITE_KEY`, `TURNSTILE_SECRET_KEY` | [Test keys](https://developers.cloudflare.com/turnstile/troubleshooting/testing/) `1x00000000000000000000AA`, `1x0000000000000000000000000000000AA` |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_TLS`, `MAIL_FROM` | `mailpit`, `1025`, `false`, `noreply@argus.local`. Read the mail at <http://127.0.0.1:8025>. |
| `S3_ENDPOINT_URL`, `S3_PUBLIC_BASE_URL` | `http://storage:8333`, `http://argus.local:8333/argus-public` |
| `S3_ACCESS_KEY_ID`, `S3_SECRET_ACCESS_KEY` | `clio-dev` credentials from [SeaweedFS](.docker/seaweedfs/s3.json) |
| `S3_READ_ACCESS_KEY_ID`, `S3_READ_SECRET_ACCESS_KEY` | `models-dev` credentials from the same file |
| `BACKUP_S3_ACCESS_KEY_ID`, `BACKUP_S3_SECRET_ACCESS_KEY` | `backup-dev` credentials from the same file |

```bash
./argus compose --profile '*' config -q
./dev build images
./argus up
./argus compose ps
```

Open [Argus](http://argus.local). SeaweedFS creates `argus-private`,
`argus-public` and `argus-backups` on the persistent `seaweed-data` volume. Use `./argus down` to stop.

### Development checks

```bash
./dev check --explain
./dev check
./dev check --base origin/master
./dev build schema   # After editing packages/common/variables.json or Clio response models
```

## Production setup

- Prepare `/var/www` with Bash, Python 3, Docker Compose v2, rsync, flock and gzip.
  Leave `.argus-mode` absent. Authenticate Docker to GHCR for all nine Argus images.
- Point the production hostname at the server. Review the ACME email and run
  [nginx-proxy-up.sh](.infra/nginx-proxy-up.sh) once to create the external
  `nginx-proxy-network` and serve ports 80 and 443.
- Prepare `/var/www/.env` using the [repository template](.env). Set `APP_NAME`
  to the hostname, configure database names, owners, passwords and service tokens,
  and keep the HTTPS origin and secure cookie defaults. Preserve existing
  credentials and the `www_postgres_data` volume.
- Create a Cloudflare Turnstile widget for the hostname and set `TURNSTILE_SITE_KEY`
  and `TURNSTILE_SECRET_KEY`. Registration stays closed without both.
- Verify the sender domain in Resend, then set `SMTP_HOST=smtp.resend.com`,
  `SMTP_USER=resend`, `SMTP_PASSWORD` to an API key, `MAIL_FROM` and `MAIL_REPLY_TO`.
  Use `SMTP_PORT=2465` where the host blocks 465. No mail is sent without
  `SMTP_HOST` and `MAIL_FROM`.
- Set `VAPID_PRIVATE_KEY` to the output of `./argus dashboard push-key`. Push stays
  off without it. Keep the key: replacing it disconnects every subscribed browser.
- Links in emails use the first address in `DASHBOARD_ORIGINS`.
- Configure production S3 endpoints, public URL and separate writer and reader
  keys. Prophet workers need list and delete access under
  `argus-private/prophet/forecasts/`. Set the Loki, Prometheus and monitoring
  credentials for Alloy.
- Set GitHub Actions secrets `FORECAST_CORE_DEPLOY_KEY`, `INTELLIGENCE_CORE_DEPLOY_KEY`,
  `PROD_HOST`, `PROD_USER`, `PROD_SSH_KEY` and repository variable `PROD_FINGERPRINT`.

## Release

Run from the development checkout. Install the test and [diagram](docs/architecture/README.md)
dependencies. With `-m`, the script stages **all changes** and pushes `notebooks`,
both private packages and the main repository. For a version bump, configure
the SSH alias `argus` for the production host, `uuidgen` and rsync with `--mkpath`.

```bash
./dev deploy                              # Schemas, tests, diagrams and image builds
./dev deploy -m "message"                 # Also commit and push
./dev deploy patch -m "message"           # Also upload data and push a v* tag
./dev deploy minor -m "message" --maintenance
```

Local uploads put demo data, metrics, models and the `.release` maintenance
setting in `/var/www/releases/<RELEASE_ID>/`. Actions adds `.infra`, `configs`,
`argus` and `.env.release`. A bundle's `.release` overrides the workflow input.

## Database backups

Create a private `argus-backups` bucket on the `S3_ENDPOINT_URL` account and set
`BACKUP_S3_ACCESS_KEY_ID` and `BACKUP_S3_SECRET_ACCESS_KEY` in `/var/www/.env.local`
to a read and write key limited to it. Releases overwrite `/var/www/.env`.
Dumps are stored as `<database>/<UTC time>.dump`. Set retention with a bucket
lifecycle rule per `<database>/` prefix.

Add to the crontab of a user with Docker access:

```cron
0 3 * * * cd /var/www && ./argus db backup >> "$HOME/argus-db-backup.log" 2>&1
```

`.env.local` and S3 objects are not included. Keep a separate copy of the credentials.

To restore, download the dump, then replace the database. This **drops its current data**.
For a lost server, download and restore all four databases before `./argus up`.

```bash
./argus compose run --rm -T db-backup lsf backup:argus-backups/argus_api/
./argus compose run --rm -T db-backup cat backup:argus-backups/argus_api/<UTC time>.dump > argus_api.dump
./argus maintenance
./argus db up
./.infra/deployment/db-setup.sh --apply
./argus compose exec -T postgres sh -c \
  'pg_restore -U "$POSTGRES_USER" -d postgres --clean --if-exists --create --exit-on-error' < argus_api.dump
./argus up
```

## Maintenance and recovery

The [deployment hook](.infra/deployment/hook) waits up to 600 seconds
for the lock, syncs the release, removes all host images without a container
and pulls new ones.

- **First deployment or incompatible changes** — back up existing databases with
  `./argus db backup` and S3 separately, and use `--maintenance`. The hook runs
  `./argus up`, which serves HTTP 503, stops the stack behind nginx-front, provisions databases, migrates
  and starts all HTTP services on blue before restoring traffic.
- **Rolling deployment** — migrations run with existing workers active. Each
  HTTP service with a new image starts on the opposite color. After readiness
  and nginx validation, the script reloads nginx and stops the old container.
  Workers and PROSWIN update last.

Inspect failures from `/var/www`. Each service has its own `active.conf` link.

```bash
./argus compose --profile '*' ps -a
./argus compose --profile '*' logs --tail 100
ls -l .infra/.docker/nginx-*/upstreams/*/active.conf
```

Run `./argus rollback` to swap the live and previous application versions.
Keep both snapshots referenced by `releases/state.json` in `releases/.saved/`.
Rolling failures restore the last successful application when available.
Rollback leaves database revisions and `data/` unchanged. Use compatible migrations.

First deployment and maintenance failures require manual recovery. Check database
revisions and backups before retrying `RELEASE_ID=<id> python3 .infra/deployment/hook`.
