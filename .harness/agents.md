# Specialist ownership

Assign each change to the specialist who owns the behavior. Give each implementer explicit edit paths. Specialists may inspect consumers and report follow-up work outside those paths. Follow the [repository instructions](../AGENTS.md) and [service boundaries](../docs/architecture.md).

| Role | Responsibility | Local instructions |
| --- | --- | --- |
| `clio` | Python collection and normalization, observation history and original files, Go observation API | [Clio](./agents/clio.md) |
| `prophet` | Python forecast inputs, generation and verification, Go release API, inference in `packages/forecast` and private `packages/forecast-core` | [Prophet](./agents/prophet.md) |
| `public-api` | Go public routes and OpenAPI, Python dashboard accounts, sessions, assessment access and public GIC route | [API](./agents/api.md) |
| `intelligence` | Spacecraft assessments, retained inputs and journal, impact calculations and risk policy in private `packages/intelligence-core` | [Intelligence](./agents/intelligence.md) |
| `web` | Next.js public pages, dashboard and demo, including charts, forms and browser behavior | [Web](./agents/web.md) |
| `researcher` | Research methods, experiments, historical evaluation and reproducible findings in `notebooks/` | [Research](./agents/researcher.md) |
| `reviewer` | Independently inspect each task's result and evidence. Return a verdict and any blocking findings. Do not modify files. | [Reviewer](./agents/reviewer.md) |

For `packages/common` and shared configuration, assign one writer by domain and identify affected consumers. For example, `clio` owns observation definitions in the [observation catalog](../packages/clio-contracts/src/clio_contracts/observationcatalog/catalog.json). A units change can affect both Go APIs and Python readers. `prophet` owns the [forecast catalog](../packages/common/src/common/publicforecast/catalog.json) shared by both forecast-serving Go APIs and Python release schemas. Assign any consumer edits to its specialist.

Private cores and research notebooks have their own Git checkouts. Inspect the diff and run the relevant checks in each affected checkout.

For repository-wide tooling, CI or deployment, the current task's implementer owns the change and requests the same independent review.

