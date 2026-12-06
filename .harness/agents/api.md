# API

- `api-go/` owns the public Go endpoints for observations, forecasts, verification, and LEO drag. Update the routes and response types to change their generated OpenAPI contract.
- `src/api/` owns dashboard authentication, accounts, sessions, and authenticated access to profiles and assessments. It also serves the public `/api/v1/risk/gic` route.
- Use the versioned HTTP interfaces of Clio, Prophet, and Intelligence for their data and operations. Keep SQL access within the API's own database.
- Use [Implementation Rules](../workflow.md#implementation-rules)
