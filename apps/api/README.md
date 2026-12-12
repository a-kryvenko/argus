# API

Both services use `/api/v1`. Public Go API schemas are at `/api/v1/docs`.

| Path | Purpose |
| --- | --- |
| `/observations` | Latest measurements and optional `trends=true` |
| `/observations/history` | Normalized hourly observations and coverage |
| `/observations/catalog` | Metric identifiers, units and native cadence |
| `/summary` | Published summary with S3 image URLs |
| `/forecasts/{target}` | Published forecasts, metrics and verification |
| `/risks/leo-drag` | [LEO drag calculator](../../docs/leo-drag.md) |
| `/dashboard/*` | Python API for accounts, monitoring and saved assessments |

Use `time_basis=l1` or `time_basis=near_earth` to filter hourly wind by its stored time basis. Current GOES flux measurements identify the source product and spacecraft.

Dashboard cookie-authenticated writes and CORS use `DASHBOARD_ORIGINS`.

[Setup](../../README_DEPLOY.md#local-development) · [Commands](../../docs/commands.md)
