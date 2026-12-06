# Prophet

- `src/prophet/` owns forecast input preparation, frozen input snapshots, product generation and publication, and forecast verification.
- Read observations and original-file references through Clio's versioned HTTP API. Keep database access within Prophet's database.
- `api-go/` serves stored releases, status, and verification to API and Intelligence. Generation and publication run as scheduled or manual jobs.
- Limit internal package dependencies to `packages/common`, `packages/forecast`, and `packages/forecast-core`.
- Use [Implementation Rules](../workflow.md#implementation-rules)