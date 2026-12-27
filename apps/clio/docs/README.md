# Clio

Backfill and retention: [project.yaml](../../../configs/project.yaml). Live feed priorities: [catalog.json](../src/clio/observationcatalog/catalog.json).
`./dev report sources` serves the report at `http://127.0.0.1:8765`. Use `--output FILE` for an HTML snapshot.

- `sources.historical`: backfill products in priority order; omit an observation to disable its backfill.
- `backfill_days`: historical recovery window; `goes_backfill_days`: the same for hourly GOES means. File windows cannot exceed `retention.live_days`.
- `retention.live_days` applies to raw samples and file links; `retention.mean_days` to raw 81-day means; `retention.normalized_days` to hourly values and their FITS files.
- `resolution_minutes`: historical sampling interval. NRT FITS intervals must be multiples of its native hour.

SDO collects AIA 171 and 211 Å. To enable another channel, uncomment it in `sdo_aia_nrt.py`; for HMI, rename `_sdo_aia_hmi_nrt.py` without the underscore.
Originals live in S3; PostgreSQL stores file references and observation metadata.
`GET /internal/v1/files?observation=aia_171_nrt&start=…&end=…` returns stored originals for a file observation.
Files are downloaded to `tmp`, uploaded to S3, recorded in `file_observation`, then removed from `tmp`.

`clio` serves authenticated HTTP; `ouroboros` collects live sources continuously; `clio-worker` schedules hourly file backfill, normalization and cleanup.
Scouts poll every minute, or every `POLL_INTERVAL` if set, and skip busy slots. Warmup runs backfill once, then normalizes.
Hourly normalization reads `raw_observations` and writes `observations` by raw metric and closed UTC hour.
`value` holds the mean of valid samples or the `files.id` of the first valid FITS in that hour.
The API reads `observations` for history and files, and `raw_observations` for the latest and minute values.
Backfill fills missing hours, or missing raw samples for metrics finer than an hour. For files it only records links; the next normalization downloads them.
Migration `20261225_drop_retired_tables` cannot be downgraded; restore a backup instead.
To recover gaps manually, run `./argus compose run --rm clio-worker python -m clio.backfill.main`.
Health: `/health/ready`. Logs: `./argus logs clio`.

[Setup](../../../README_DEPLOY.md#local-development) · [Commands](../../../docs/commands.md#clio)
