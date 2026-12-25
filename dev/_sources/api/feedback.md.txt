---
primary_layer: layer4
related_layers: [layer2, layer3]
page_type: reference
---

# Feedback API

The Feedback namespace exposes the values a strategy builds for an algorithm's
`tell()` call and the policies that choose which observations fill them.

## Feedback builders

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.FeedbackBuilder
   saealib.TrueOnlyFeedback
   saealib.PredictedFeedback
   saealib.MixedFeedback
   saealib.NoFeedback
   saealib.ComparatorWorstFallback
```

`TrueOnlyFeedback` uses only true evaluations, `PredictedFeedback` uses the
surrogate objective predictions with `evaluated_mask` false for every row,
`MixedFeedback` prefers true values and fills missing rows from predictions,
and `NoFeedback` returns an empty feedback result. `ComparatorWorstFallback` wraps another builder and applies its
fallback policy when a candidate has no usable value.

## Policies

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.feedback.SelectionPolicy
   saealib.feedback.FallbackPolicy
```

`SelectionPolicy` orders competing observation records for the same quantity by
source, fidelity, sequence, status, and batch index. `FallbackPolicy` decides
which source labels and masks are used for candidates that remain missing.

## Feedback result

`FeedbackResult` is the dense value passed to `Algorithm.tell()`. Candidate IDs
are unique, and `f`, `g`, `cv`, `evaluated_mask`, `source`, and `artifacts`
follow the same row-count and shape rules.

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.FeedbackResult
```
