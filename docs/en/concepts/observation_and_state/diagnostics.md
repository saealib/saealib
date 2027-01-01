---
primary_layer: cross
related_layers: [layer2, layer3, layer4]
page_type: concept
---

# Diagnostics and observation

Different kinds of problems and runtime information belong to different reporting mechanisms.
The following boundaries keep programming errors, user-actionable notices, runtime messages, structured data, and {term}`preparation <preparation>` diagnostics distinct.

| Purpose | Owner |
|---|---|
| Incorrect usage or an invalid configuration that indicates the developer should fix the code | Exception |
| Notice of a problem that the user should fix in code or configuration | `warnings.warn` |
| Diagnosis, progress, and numerical anomalies during execution | Standard `logging` with `saealib.*` loggers |
| Structured per-generation numerical records for analysis and visualization | {term}`History tables <history table>` |
| Execution {term}`observation <observation>` and extension points | `CallbackManager` |
| Preparation findings with severity, code, path, and resolutions | `Diagnostic` / `Severity` |

## Runtime logging

saealib does not configure logging output handlers. It installs only a `NullHandler`.
Whether log messages are displayed therefore depends on the user's `logging` configuration.
See [Logging Progress](../../tutorials/logging.md) for examples of enabling levels and adding handlers.

`verbose=False` suppresses the progress callback output for a high-level run by unregistering `logging_generation`.
It is independent of logging output configuration and does not install, remove, or reconfigure logging handlers.

Typical runtime messages include INFO entries for run start and finish, DEBUG entries for the resolved configuration and runtime activity, and WARNING entries for numerical issues.
The wording of logging messages and their fields is not guaranteed as a stable API; consumers should configure levels and logger namespaces rather than parse individual messages.

## Structured history and callbacks

Use History tables for structured numerical records collected across generations and intended as input to analysis or visualization.
This keeps data consumers from depending on human-readable log messages.

`CallbackManager` is the observation and extension boundary for execution events.
It can run progress handlers, custom logging, and history collection, but it is not a substitute for exceptions or user-facing warnings.
See [CallbackManager](callbacks.md) for event registration and observation details.

## Preparation diagnostics

`Optimizer.diagnose()` prepares a copy of the optimizer and returns a tuple of `Diagnostic` values for every severity.
`Optimizer.validate()` returns only the ERROR findings formatted as strings, and an empty list means the prepared configuration has no error-level finding.
Each diagnostic carries a `Severity` (`ERROR`, `WARNING`, or `INFO`), a code, a message, a path, and optional resolutions.

Use `optimizer.diagnose()` when you need the structured stream, including warnings or informational default selections, and `optimizer.validate()` when you only need blocking errors before a run.
Preparation diagnostics are not runtime log messages and should not be routed through `logging`.
See [Runtime](../../framework/runtime.md) for when preparation runs and [Component](../../framework/component.md) for component-level rules.
