# Development workflow

In the original chat, post `task · active owner · stage` at assignment, when verification starts and at each handoff. If the main agent takes a specialist role itself, label it `main (clio)`, for example. Name a delegated agent once it has actually been assigned.

The main agent can explore hypotheses and possible methods in conversation. Submit a research plan or conclusion for review when it becomes a deliverable the team will rely on. Assign empirical investigations to `researcher`.

1. **Assign.** The user describes the observable result in a VS Code chat. The agent handling the request selects the [owner](agents.md). Use the [task template](task.md) when handing work to another session. For cross-service changes, identify readers in the [architecture guide](../docs/architecture.md) and assign edit paths to each owner. If a change would break compatibility, show the affected callers and migration options for the user to decide.
2. **Implement, debug or refactor.** Trace the existing entry point and choose the smallest change that satisfies the task. For a bug, reproduce the failure and rerun the case after the fix. For a refactor, check the same behavior before and after.
3. **Verify.** For repository changes, run `./dev check` on the final diff. Use `--base <ref>` when the task includes commits. The command lints changed sources first, then runs the affected checks. Fix failures and rerun before requesting review. Exercise uncovered acceptance criteria and record results and gaps.
4. **Request review.** On every task, the agent handling the request sends the goal, acceptance criteria and final result to an independent `reviewer`. For changes, include the diff base, patch including new files, successful check output and relevant regression tests. The reviewer returns changes for verification if lint evidence for the submitted code is missing. For an investigation, send the conclusions and supporting evidence. If the named profile is unavailable, assign the reviewer role to a fresh agent or separate editor chat. If an independent review cannot run, report `pending review` and leave the task open.
5. **Close after approval.** The reviewer inspects the result without editing and returns `approved` or `changes requested` with concrete findings. The owner fixes blockers, reruns affected checks and submits the updated result for review. Approval applies only to the version reviewed. Include the final verdict in the handoff to the user.

## What blocks review

- **Research validity.** Check whether the method can answer the question and the evidence supports the stated conclusion. For historical forecasts, verify input availability at forecast time, comparable evaluation samples and adherence to the blind-test protocol.

- **Correctness.** Give a failing example or trace a supported input, caller, retry or failure path to a wrong result. For an unverified acceptance criterion, state exactly what evidence is missing.
- **Tangled code.** Identify disconnected branches, duplicated decisions or hidden mutations that govern the same behavior. Show which sites must stay in sync and what breaks if they diverge. Suggest the smallest fix. Record style preferences as optional.
