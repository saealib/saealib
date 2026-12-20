---
primary_layer: layer4
related_layers: [layer3]
page_type: reference
---

# Execution API

The Execution API exposes evaluators, initializers, and the asynchronous evaluation scheduler.
`Runner` is an internal implementation and is not included in this public listing.

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.execution.AsyncEvaluationScheduler
```

See [Evaluation](evaluation.md) and [Initialization](initialization.md) for details about evaluators, evaluation Requests, and initializers.
