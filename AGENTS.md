# Agent instructions

## Development workflow

Every task that involve code changing, require `reviewer` approval before completion. For repository changes, run `./dev check` on the final diff and resolve lint or test failures before requesting review. The agent handling the user request initiates review and reports the verdict with the result.

## Implementation rules

Make the smallest coherent change that meets the requirements. Preserve
existing public behavior unless the task explicitly changes it.

- KISS: Start with a direct solution. Add an abstraction, option, or extension
  point only when a current requirement justifies it.
- DRY: Keep each business rule in one place. Do not couple independent behavior
  just because two implementations look alike.
- Explicitness: Make required inputs, dependencies, side effects, and failure
  modes clear at the call site or interface.
- Readability: Organize control flow so a reader can trace the normal path,
  error paths, and state changes. Extract helpers when a name clarifies a
  distinct operation, not just to shorten a function.
- Tests: Exercise observable behavior through the public interface. Assert the
  specific outcome that matters.

Before handing off, review your own diff and run the relevant checks.
For a bug fix, verify that the regression test fails on the old behavior
and passes on the fix where practical. State what you ran and what you
could not verify.

## Code style

- For Python, follow PEP8. Annotate new public interfaces at API boundaries. 
- In Go, run `gofmt` on changed files
- Use descriptive names and straightforward control flow. Reuse existing types and helpers where they fit.
- Use comments to explain domain assumptions and compatibility constraints.
- In TypeScript, follow the web app's strict settings, reuse its components, and preserve the [dashboard style scope](apps/web/src/app/dashboard/_components/ui/README.md).

## Documentation style

The README and any documentation should be extremely concise. Write only what is necessary for use and support. Remove repetitions, obvious explanations, introductions and conclusions.
