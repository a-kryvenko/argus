# Development workflow

In the original chat, post `task · active owner · stage` at assignment, when verification starts and at each handoff. If the main agent takes a specialist role itself, label it `main (clio)`, for example. Name a delegated agent once it has actually been assigned.

1. **Assign.** The user describes the observable result in a VS Code chat. The agent handling the request selects the [owner](agents.md). Use the [task template](task.md) when handing work to another session. For cross-service changes, identify readers in the [architecture guide](../docs/architecture.md) and assign edit paths to each owner. If a change would break compatibility, show the affected callers and migration options for the user to decide.
2. **Implement, debug or refactor.** Trace the existing entry point and choose the smallest change that satisfies the task. For a bug, reproduce the failure and rerun the case after the fix. For a refactor, check the same behavior before and after. Follow the affected apps' `AGENTS.md`.
3. **Verify.** For repository changes, run `./dev check` on the final diff. Use `--base <ref>` when the task includes commits. The command lints changed sources first, then runs the affected checks. Fix failures and rerun before requesting review. Exercise uncovered acceptance criteria and record results and gaps.
4. **Request review.** On every task, the agent handling the request sends the goal, acceptance criteria and final result to an independent `reviewer`. For changes, include the diff base, patch including new files, successful check output and relevant regression tests. The reviewer returns changes for verification if lint evidence for the submitted code is missing. For an investigation, send the conclusions and supporting evidence. If the named profile is unavailable, assign the reviewer role to a fresh agent or separate editor chat. If an independent review cannot run, report `pending review` and leave the task open.
5. **Close after approval.** The reviewer inspects the result without editing and returns `approved` or `changes requested` with concrete findings. The owner fixes blockers, reruns affected checks and submits the updated result for review. Approval applies only to the version reviewed. Include the final verdict in the handoff to the user.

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
- Style: Follow the repository's formatter, linter, and documented conventions.
  For choices they do not cover, match the surrounding code. Avoid unrelated
  reformatting or refactoring.
- Tests: Exercise observable behavior through the public interface. Assert the
  specific outcome that matters. For example, when an API promises a status
  and an error code but allows wording to change, assert the status and code,
  not the message text. When exact wording is required, assert it exactly.
  Do not weaken a meaningful assertion to “not empty” or “did not throw.”

Before handing off, review your own diff and run the relevant checks.
For a bug fix, verify that the regression test fails on the old behavior
and passes on the fix where practical. State what you ran and what you
could not verify.

## What blocks review

- **Correctness.** Give a failing example or trace a supported input, caller, retry or failure path to a wrong result. For an unverified acceptance criterion, state exactly what evidence is missing.
- **Tangled code.** Identify disconnected branches, duplicated decisions or hidden mutations that govern the same behavior. Show which sites must stay in sync and what breaks if they diverge. Suggest the smallest fix. Record style preferences as optional.
