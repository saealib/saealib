---
primary_layer: layer4
related_layers: [layer3]
page_type: reference
---

# Execution API

The Execution API exposes the runtime handle, islands, history, and the
commands and transitions applied at a commit point.

See [Evaluation](evaluation.md) and [Initialization](initialization.md) for
evaluators and initializers, and [Runtime](../framework/runtime.md) for the
run lifecycle, controller registration, and commit-point commands.

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.Runtime
   saealib.execution.History
   saealib.SetParameter
   saealib.ReplaceComponent
   saealib.ReplaceInPopulation
   saealib.transition.Transition
   saealib.transition.TransitionContext
   saealib.transition.Chain
   saealib.transition.EvaluateRows
   saealib.transition.EvaluatedRows
   saealib.transition.StagedColumns
   saealib.execution.step_status.StepStatus
```
