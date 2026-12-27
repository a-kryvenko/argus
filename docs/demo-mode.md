# Historical demo

`/demo`: hourly replay T−96…T+72 around the
[G4 onset, January 19, 2026, 19:38 UTC](https://swpc-drupal.woc.noaa.gov/news/g4-severe-geomagnetic-storm-levels-reached-19-jan-2026).
It renders the site's own pages at simulated time. Each observation appears only once it was published (Kp/ap per 3 h, radiation indices daily, others hourly).
Not archived: Accuracy, Sun images, solar wind temperature and European GIC stations.
Measurements come from `data/demo/<event>/observations.json`; without it the event does not open. Add it to published events with `notebooks/.venv/bin/python -m notebooks.workflows.demo.history`.
`/demo/conditions/solar-events`: archived ENLIL arrivals and CME speed scenarios.
`/demo/impacts/satellite-drag`: JB2008/DTM2020 with fixed or forecast geomagnetic drivers, +1…+48 h.
`/demo/impacts/power-grid`: 24-hour outlook for an illustrative line in western Montana from the replay Kp forecast.

```bash
./argus demo
./argus demo --refresh-data   # Refresh OMNI only
./argus demo --refresh-fast-l1 # Replay Fast L1 on the existing bundle
./argus demo --export-only    # Regenerate hourly JSON from the existing bundle
```

Requires the research checkout, `notebooks/.venv`, both private cores, installed
models, a licensed local DTM2020 build and pinned OMNI/SWPC L1/GOES/GRACE-C/PROSWIN caches.
Supports `january-2026`; cache overrides: `./argus demo --help`.
Update model hashes and cutoff evidence in `configs/demo/january-2026.json` after model changes.

The research bundle is `data/demo/current.json`. The frontend reads versioned JSON
files under `data/demo/hourly`, generated on rebuild and included in deployments.
Local publication keeps the current and previous bundle and hourly versions, plus
the current bundle's run artifacts. Refreshing a legacy bundle without an evidence
run ID keeps its existing run directories. If hourly publication fails, run
`./argus demo --export-only` to finish publishing the saved bundle.

Retrospective archives use assumed availability; this previously inspected event
is not a blind holdout. Training/calibration must end before T−96.
Fast L1 uses pinned minute data with a 15-minute receipt delay after minute close.
Its Kp/ap updates apply to matching future intervals in Now, Conditions & forecast and Power grid.
LEO thresholds: 2×/4× the observed median over 72 h before replay; research rules,
not spacecraft safety limits.

ENLIL uses the pinned `enlil-notifications.json` in the January demo cache.
Availability follows notification publication, not recorded Argus receipts;
ambiguous multi-CME notifications are excluded. CME context remains separate from density.
CME speed correction v2 uses a triangular peak increment: zero at early arrival,
full at expected arrival, zero at late arrival +12 h; existing background rise is deducted.

See the [GIC storm replay and verification](accuracy/frozen/2026-12-13-gic-reference-line/README.md).
GIC uses the pinned Newport minute archive in `configs/demo/january-2026.json`.
Download its `source_url`, compress with `gzip -n` and verify the configured
SHA-256 before rebuilding. `data/demo/current.json` contains the minute estimates
and per-window scorecard in `gic`. Warnings use a 20% probability cutoff.
The overlay shows modelled three-hour current peaks, with gaps for incomplete windows.

`GET /api/v1/risk/gic` includes the UTC window in progress and the next eight full
windows. Future windows use the forecast at their UTC start. For the active
window, the forecast uses the closest valid hour at or after now, or the last
available earlier hour in that window. Probabilities apply to the entire window.
