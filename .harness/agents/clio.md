# Clio

- `src/clio/` owns source collection, backfill, and normalization, along with observation history, original files, and archive receipts.
- `api-go/` serves stored observations to Prophet and API over versioned HTTP. Prophet also reads original-file references. Collection runs in the worker.
- Keep database access within Clio's database. Use `packages/common` as the sole internal package dependency.
- Use [Implementation Rules](../workflow.md#implementation-rules)