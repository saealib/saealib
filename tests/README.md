# Writing tests

Choose one place for each behavior.

| Directory | Question | Approach |
| --- | --- | --- |
| `unit/<module>/` | Does one module transform its inputs correctly? | Use small deterministic examples. Only these tests may use that module’s private names. |
| `conformance/` | Does a component fulfill its role? | Register every new component in the inventory. Use shared contract checks and invalid inputs. |
| `combinations/` | Do components work together in a run? | Cover interacting settings with short pairwise runs. |
| `stateful/` | Do operations preserve the rules across steps? | Add each new public operation to the state machine. Exercise failures and retries. |
| `scenarios/` | Can a user complete a workflow? | Reproduce examples and reported problems through the public API. |

Use public entry points, observations and callbacks outside unit tests. Keep shared builders and assertions in `tests/_support/`. Never import another test file. Use the `checked_runtime` fixture for runs. It takes an optimizer and the same keyword arguments as `create_runtime` and checks events, published state and cleanup.

Name tests for observable behavior. For a bug fix, write the smallest test that catches the cause. For interactions, extend the relevant pairwise factors or state machine rules and inputs. Remove the rule in a scratch copy, verify that the test fails, and record the mutation and result in the change report.

Avoid sleeps, wall-clock dependencies and saved reference outputs. If unavoidable, explain why and mark the test. Prefer injected clocks, explicit readiness conditions and independent expectations.

Run `uv run pytest` for the default suite or `uv run pytest -n 4` for parallel execution. Mark expensive cases with `slow`, operation sequences with `stateful`, and opt-in extended searches with `deep`. Run the latter explicitly with `uv run pytest -m deep`. Library runtime warnings fail tests. Assert intended warnings locally with `pytest.warns`.
