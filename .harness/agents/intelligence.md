# Intelligence

- `src/intelligence/` owns the HTTP service and worker for spacecraft impact assessments, including density advisories and LEO drag. Keep spacecraft profiles, immutable assessments, retained forecast inputs, and the review journal in the Intelligence database.
- Consume published density and CME releases from Prophet and serve assessments to API through versioned HTTP contracts.
- Limit shared dependencies to `packages/common` and the `intelligence_core.api` facade. Keep impact calculations and risk policy in the private `packages/intelligence-core` checkout.
- Use [Implementation Rules](../workflow.md#implementation-rules)
