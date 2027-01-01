---
primary_layer: layer4
related_layers: [layer2, layer3]
page_type: concept
---

# Feedback

{term}`Feedback <feedback>` is the value that passes {term}`observations <observation>` associated with candidates in a form the Algorithm can use.
It matches records by candidate ID and keeps the source and evaluated mask of each row, rather than assuming that a result row corresponds to a proposal row by position.

## Feedback's role

`sl.feedback.FeedbackBuilder` builds a `FeedbackResult` from the candidates of a proposal, the surrogate prediction (when one exists), and the true evaluation result (when one exists).
The builder does not generate candidate {term}`representations <representation>` or reevaluate the objective; it selects and materializes the values the algorithm's `tell()` call consumes.

The build boundary is:

```python
build(
    candidates,
    prediction,
    evaluation,
    evaluated_indices,
    problem=None,
    *,
    population,
    comparator,
) -> FeedbackResult
```

`candidates` carries candidate IDs, `evaluation` carries true values with their own candidate IDs, and `evaluated_indices` names rows with true results. `population` and `comparator` give the builder access to the working {term}`collection <collection>` and the active comparison when a fallback needs them.

## FeedbackResult

`FeedbackResult` is the dense value passed to `sl.algorithm.Algorithm.tell()`.
Each row is identified by `candidate_ids`; IDs are unique, and `f`, `g`, `cv`, `evaluated_mask`, `source`, and `artifacts` follow the same row-count and shape rules.
`evaluated_mask` marks rows with a completed evaluation and `source` records the objective-source code for each row, so later algorithms and training data can distinguish true values from predictions or imputed values.

| Field | Information held |
|---|---|
| `candidate_ids` | Unique candidate ID for each row |
| `f` | Objective values, shape `(n, n_obj)` |
| `g` | Raw constraint values, optional |
| `cv` | Aggregated constraint violations, optional |
| `evaluated_mask` | Boolean mask of rows with a true evaluation |
| `source` | Objective-source codes aligned with rows |
| `artifacts` | Optional per-row arrays carried through feedback |

## True, predicted, mixed, and empty feedback

`sl.feedback.TrueOnly` returns only rows completed by true evaluation.
A true evaluation that returns `+inf` or `-inf` is a value: `sl.feedback.TrueOnly` and `sl.feedback.Mixed` keep it with `evaluated_mask` true and the true source, and only NaN makes a true value unusable.
`sl.feedback.Predicted` returns the objective {term}`prediction quantity <predicted quantity>` for all candidates with `evaluated_mask` false for every row, and requires an `"objective"` quantity in the prediction. A run whose surrogate predicts labels, ranks, or constraint values is refused with it.
`sl.feedback.Mixed` gives priority to true evaluation and fills the remaining rows with objective predictions. An infinite prediction remains unusable, so `sl.feedback.Mixed` does not use it; `sl.feedback.Predicted` still returns predictions as they are.
When the surrogate predicts something other than objective values, a builder receives a prediction without the `"objective"` quantity. `sl.strategy.IndividualBased` then passes only the rows that have a value to `sl.algorithm.Algorithm.tell()`, and calls it for no row if none was evaluated.
`sl.algorithm.PSO` receives a row for every particle from every strategy and every builder; a particle the builder gives no value has NaN in `f` and `g` and an infinite `cv` (see [sl.algorithm.Algorithm](../search_algorithms/algorithm.md)).
With such a surrogate, `sl.algorithm.Pymoo` and `sl.algorithm.DeapGenerateUpdate` need every candidate evaluated unless `allow_partial_tell=True`, so a plan that skips one is refused. DEAP's `cma.Strategy` and `cma.StrategyOnePlusLambda` have a fixed number of candidates; with a built-in evaluation planner and a built-in surrogate manager, `create_runtime()` refuses the configuration before any evaluation, and a change during a run is refused when it is applied. Otherwise `ConfigurationError` is raised once the candidates are known: the initial points have been evaluated by then, the candidates of that generation have not.
An explicit `evaluation_planner` takes precedence over `evaluation_ratio`, so with one `evaluation_ratio=1.0` does not evaluate every candidate; use `sl.evaluation_planner.EvaluateAll()`. `allow_partial_tell=True` on the algorithm or `sl.feedback.ComparatorWorstFallback()` also resolves the refusal.
`sl.feedback.NoFeedback` returns an empty feedback result.
`sl.feedback.ComparatorWorstFallback` wraps another builder and fills missing rows with the comparator's worst finite population objective, ignoring population rows whose objective is not finite. It records the rows it fills in a private boolean mask in the feedback artifacts so that only those rows receive a violation floor once, even without constraint predictions; the mask is not carried further and filled rows stay unrecorded in the constraint-source column; see [Constraints](../problem_and_ranking/constraints.md).

These are policies for selecting available observations and placing them in one `FeedbackResult`, not functions that decide which value is correct.
Sources such as `true`, `surrogate`, `human`, and `simulator` remain on the observation side, so later contracts and training data can validate usage conditions.

## Policies

`SelectionPolicy` orders competing records for the same quantity by source priority, {term}`fidelity <fidelity>`, sequence, status, and batch index.
`FallbackPolicy` decides the value, source label, and evaluated mask for a candidate with no usable observation.

## Invariants

Candidate IDs in a `FeedbackResult` are unique and aligned across all arrays; a builder that returns misaligned rows raises `ValidationError`.
Do not prohibit repeated observations for the same candidate ID in the observation side; keep the requested quantities and provided quantities distinct, and preserve each value's source.
The runtime prevents the same evaluation result from being applied twice while the run advances.

## Extending Feedback

When adding a Feedback policy, subclass `sl.feedback.FeedbackBuilder` and implement `build()`, or compose an existing builder with `sl.feedback.ComparatorWorstFallback`.
Preserve observation sources and the evaluated mask when selecting values.
For the asynchronous application boundary, see [Runtime](../../framework/runtime.md).
See the [API reference](../../api/feedback.md) for public import paths.

## Related components

- [sl.algorithm.Algorithm](../search_algorithms/algorithm.md): Consumes Feedback with `tell()`.
- [sl.evaluator.Evaluator](../execution_and_evaluation/evaluation.md): Produces evaluation results.
- [OptimizationState](optimization_state.md): Holds execution state.
- [strategies](../execution_and_evaluation/strategies.md): Selects the feedback builder used by a step.

## References

- {py:class}`saealib.FeedbackResult`
- {py:class}`sl.feedback.FeedbackBuilder`
- {py:class}`saealib.feedback.TrueOnly`
- {py:class}`saealib.feedback.Predicted`
- {py:class}`saealib.feedback.Mixed`
- {py:class}`sl.feedback.NoFeedback`
- {py:class}`sl.feedback.ComparatorWorstFallback`
- {py:class}`saealib.feedback.SelectionPolicy`
- {py:class}`saealib.feedback.FallbackPolicy`
