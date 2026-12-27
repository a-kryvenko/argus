# Observation collection and preparation

The [model observation requirements](../../observation-requirements.md) inventory
sources, sampling, history, provenance and validation datasets, including DTM2020.

Arrows show data movement. Clio owns source history and original-file receipts.
Prophet derives model features from downloaded originals and owns a disposable
derivative cache. Public reads do not trigger collection or preparation.

```mermaid
flowchart TD
    providers["External observation providers"] --> collect["Ouroboros<br/>Live collection"]
    providers --> backfill["Clio worker<br/>Historical backfill and file downloads"]
    collect -->|Parsed measurements and receipts| raw[("Clio DB<br/>Measurements and archive receipts")]
    collect -->|Snapshot originals| files[("Clio original file archive<br/>AIA / HMI / GONG / DONKI")]
    backfill -->|Historical measurements and file links| raw
    backfill -->|Original files| files
    raw --> prepare["Clio worker<br/>Aggregation and normalization"]
    prepare --> prepared[("Clio DB<br/>Aggregates and normalized observations")]
    raw --> http["Clio HTTP<br/>Stored observations and original-file API"]
    prepared --> http
    files -->|Metadata and checksum-verified originals| http
    http -->|Forecast inputs| prophet["Prophet<br/>Input preparation and derivative cache"]
    http -->|Observation contracts| api["Public API"]
```

See [Clio](../../../apps/clio/docs/README.md),
[Prophet](../../../apps/prophet/README.md) and the
[architecture overview](../README.md).
