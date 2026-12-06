# Agent instructions

## Development workflow

Every project task requires independent `reviewer` approval before completion, including documentation and investigations. For repository changes, run `./dev check` on the final diff and resolve lint or test failures before requesting review. The agent handling the user request initiates review and reports the verdict with the result.

Choose the [specialist](.harness/agents.md) who owns the behavior and follow the [development workflow](.harness/workflow.md). Derive acceptance criteria from the request. Give each specialist its own edit scope when work spans services.

## Implementation rules

Make the smallest coherent change that meets the requirements. Preserve
existing public behavior unless the task explicitly changes it.

- KISS: Start with a direct solution. Add an abstraction, option, or extension
  point only when a current requirement justifies it.
- DRY: Keep each business rule in one place. Do not couple independent behavior
  just because two implementations look alike.
- Explicitness: Make required inputs, dependencies, side effects, and failure
  modes clear at the call site or interface. Avoid hidden state and undocumented
  setup steps.
- Readability: Organize control flow so a reader can trace the normal path,
  error paths, and state changes. Extract helpers when a name clarifies a
  distinct operation, not just to shorten a function.
- Tests: Exercise observable behavior through the public interface. Assert the
  specific outcome that matters. For example, when an API promises a status
  and an error code but allows wording to change, assert the status and code,
  not the message text. When exact wording is required, assert it exactly.
  Do not weaken a meaningful assertion to “not empty” or “did not throw.”

Before handing off, review your own diff and run the relevant checks.
For a bug fix, verify that the regression test fails on the old behavior
and passes on the fix where practical. State what you ran and what you
could not verify.

## Code style

- Follow the repository's formatter, linter, and documented conventions. For choices they leave open, match the naming, formatting, and patterns of nearby code with the same responsibility.
- Use descriptive names and straightforward control flow. Reuse existing types and helpers where they fit.
- Use comments to explain domain assumptions and compatibility constraints, such as what a timestamp represents.
- Apply formatters only to files changed for the task. Avoid unrelated reformatting or refactoring.
- In Python, annotate new public interfaces and reuse existing schemas at API boundaries.
- In Go, run `gofmt` on changed files and pass the request context to upstream calls.
- In TypeScript, follow the web app's strict settings, reuse its components, and preserve the [dashboard style scope](apps/web/src/app/dashboard/_components/ui/README.md).

## Documentation style

The README and any documentation should be extremely concise. Write only what is necessary for use and support. Remove repetitions, obvious explanations, introductions and conclusions. Do not turn the documentation into a report on the work done. Add details only upon direct request.
