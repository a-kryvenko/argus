# Agent instructions

## Development workflow

Every project task requires independent `reviewer` approval before completion, including documentation and investigations. For repository changes, run `./dev check` on the final diff and resolve lint or test failures before requesting review. The agent handling the user request initiates review and reports the verdict with the result.

Choose the [specialist](.harness/agents.md) who owns the behavior and follow the [development workflow](.harness/workflow.md). Derive acceptance criteria from the request. Give each specialist its own edit scope when work spans services.

## Application scope

Before editing code under `apps/`, read the `AGENTS.md` in each affected app. For changes that cross app boundaries, use the [architecture guide](docs/architecture.md) to identify the owner and consumers of the affected contract.

## Code style

- Follow the naming, formatting, and patterns of nearby code with the same responsibility.
- Use descriptive names and straightforward control flow. Reuse existing types and helpers where they fit.
- Use comments to explain domain assumptions and compatibility constraints, such as what a timestamp represents.
- Apply formatters only to files changed for the task.
- In Python, annotate new public interfaces and reuse existing schemas at API boundaries.
- In Go, run `gofmt` on changed files and pass the request context to upstream calls.
- In TypeScript, follow the web app's strict settings, reuse its components, and preserve the [dashboard style scope](apps/web/src/app/dashboard/_components/ui/README.md).

## Documentation style

The README and any documentation should be extremely concise. Write only what is necessary for use and support. Remove repetitions, obvious explanations, introductions and conclusions. Do not turn the documentation into a report on the work done. Add details only upon direct request.
