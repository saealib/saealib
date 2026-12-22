---
primary_layer: layer1
related_layers: [layer2, layer3]
page_type: concept
---

# Problem

`Problem` brings the objective function, objective directions, constraints, comparison method, and SearchSpace together.
`Optimizer` and each component use this `Problem` to refer to the same optimization target.

For a vector representation, `VectorSpace` is created from `lb`, `ub`, or `variables`.
For a non-vector representation, pass a `SearchSpace` to `space`.
The design of `SearchSpace` and Genomes is covered in [SearchSpace](search_space.md).

## Problem's role

The `Problem` constructor accepts the following arguments.

```python
Problem(
    func, dim, n_obj, direction, lb=None, ub=None,
    comparator=None, constraints=None, *,
    eps_cv=None, eps_obj=None, handler=None, cv_aggregator=None,
    variables=None, space=None, evaluation_adapter=None,
)
```

**`func`**: The objective function used by the evaluator.
For a vector problem it normally receives an array of design variables; a non-vector problem may receive the payload produced by its evaluation adapter.
**`dim`**: The number of design-variable dimensions.
It can be omitted when `space` provides `dim`.
**`n_obj`**: The number of objective functions.

**`direction`**: An array of shape `(n_obj,)` giving the optimization direction per objective; each element must be `+1` (maximize) or `-1` (minimize).
Passing any other value raises an exception at construction time.

**`lb`**/**`ub`**: The lower and upper bounds for a vector design space.
They are required when neither `variables` nor `space` supplies the representation.
When `variables` is provided, the bounds are derived from the variables' ranges.

**`comparator`**: Deprecated.
Configure the [Comparator](comparators.md) that compares solutions with the `comparator` argument of `Optimizer`, which keeps it on the optimizer rather than on the problem.
A value passed here emits a `DeprecationWarning` and is adopted as an explicit comparator of the `Optimizer` created for this problem; a comparator passed to `Optimizer` takes precedence over it.
Without an explicit comparator, `Optimizer` selects one from the number of objectives (`SingleObjectiveComparator` when `n_obj == 1`, `NSGA2Comparator` when `n_obj > 1`) and records that choice as a framework default.
`Problem` keeps its own `comparator` attribute as the default derived from this problem; it is not the object a run compares with.
A comparator with an unset (`None`) `direction` receives this problem's `direction` when it enters the optimizer slot.

**`constraints`**: A list of inequality constraints (`InequalityConstraint`).
How to define them is covered in [Constrained Optimization](../../tutorials/constraints.md).

**`eps_cv`**/**`eps_obj`**: Deprecated search-side tolerances.
Feasibility is decided by the constraint definitions, not by `eps_cv`: a solution is feasible when every per-constraint violation is zero after its own tolerance, and `Result`, the history's `best_f` and `feasible_ratio`, training-set labels, and the Pareto archive all use that decision.
Passing a value as `eps_cv` emits a `DeprecationWarning` recommending constraint tolerances or `EpsilonConstraintHandler`.
The value is set as the default handler's search-time relaxation and seeds the default comparator's `FeasibilityFirst` `eps_cv`.
This widens the region the search treats as feasible, but does not change reported feasibility.
Without it the default is `0.0`, which matches the constraint-based decision. The running search-side value is `comparator.constraint_rule.eps_cv`, which `EpsilonSchedule` updates; `handler.feasibility_threshold` stays on the handler.
`eps_obj` likewise only seeds the default comparator; pass the tolerance to the comparator you pass to `Optimizer(problem, comparator=...)` instead.

**`handler`**: The [ConstraintHandler](constraints.md) responsible for aggregating constraint violations and correcting the objective function.
If omitted, `StaticToleranceHandler` is used.

**`cv_aggregator`**: A callable `cv_aggregator(constraints, x, g) -> float` that computes `cv`, replacing `handler.compute_cv`; a plain function works.
The default aggregation is `sum_violation`, the sum of the per-constraint violations, so `cv` is zero exactly when every violation is zero.
See [ConstraintHandler](constraints.md) for the aggregation contract.

**`variables`**: Specifies each design variable's type as a list of `Variable`.
This can be omitted for problems with only continuous variables, in which case every dimension is treated as `ContinuousVariable`.
If you want to mix integer and categorical variables, including `IntegerVariable`/`CategoricalVariable` here makes [Crossover](../search_algorithms/crossover.md)/[Mutation](../search_algorithms/mutation.md) automatically assign a different operator per variable type.

**`space`**: A `SearchSpace` that provides Genome representation and services such as sampling, validation, comparison, and distance calculation.
When `space` is passed and `variables`, `lb`, and `ub` are omitted, `dim` is obtained from the SearchSpace.
A non-vector SearchSpace may not have `lb` and `ub`.

**`evaluation_adapter`**: An `EvaluationAdapter` that converts a `GenomeBatch` into the input accepted by the objective function.
Set it explicitly on `Problem` when the representation and objective-input formats do not match.

```{note}
Older tutorials have examples using a `weight=` argument, but the current `Problem` has no such argument.
Passing `weight=` raises `TypeError`.
```

## What Problem holds

`constraints` decides feasibility through `violation_from_value`: `g(x) <= threshold` for an inequality and `|h(x)| <= tolerance` for an equality, with defaults of `0` and `1e-4`.
This decision is independent of the `cv` aggregation, and `Result`, the history's `best_f` and `feasible_ratio`, training-set labels, and the Pareto archive all apply it.

`direction` is a `±1` array, unified across all of saealib, representing sign only.
`DecompositionComparator` accepts `weights`, non-negative weights for aggregating multiple objectives into a scalar value, independent of direction.
`WeightedSumComparator` has no `weights` parameter and uses `direction` as a signed weight vector.

With `DecompositionComparator`, `weights` represents the allocation used for aggregation.
To adjust the scale of objective values, scale them inside `func`.
`direction` represents sign, and `DecompositionComparator`'s `weights` represents aggregation weights.

## Read-only problem views

Runs expose a `ProblemView` as a component's `problem` and as an observation's `problem`.
It reads attributes and ordinary methods live from the wrapped `Problem`, freezes `direction` and `n_obj`, and makes arrays read-only.
Direct objective entry points are refused: accessing `evaluate`, `evaluate_batch`, or `func` raises `AttributeError` naming the counted route, `self.solve(template, key=..., problem=...)` from an active component role with the default evaluator. Passing `problem=self.problem` makes the child share this problem's evaluation count, so give the child a condition such as `max_gen` rather than its own `max_fe`; to give the child its own `max_fe` budget, pass `problem=self.problem.derive()`.
`constraints` is a tuple of read-only references.
Each reference refuses assignment and deletion while still exposing ordinary public methods and members (values, violations, gradients, custom constraint members) and the wrapped constraint class for `isinstance` checks, including `EqualityConstraint` discrimination in handlers and the pymoo adapter. Copying or deep-copying a reference returns the reference itself, so a component that stores one can be copied by `branch()`. Special methods such as `__call__`, equality between two reads, and pickling are not supported.
`evaluate_constraints`, `space`, `source`, and `derive` keep their usual behavior; `source` and derived problems are ordinary `Problem` values.

Not protected: the `Problem` the user holds, `source` and derived problems, indirect evaluation inside user methods, and other attributes such as `handler`, comparator, and space, which remain live objects read through the view.
Evaluations that must count toward a run should go through the run's evaluator or the counted `solve` route above.

## Invariants

`direction` must be `+1` or `-1` for each objective, and `dim`, variables, and the SearchSpace representation must agree. If they do not, construction-time validation or candidate processing during evaluation fails.

## Extending Problem

### Implementing a custom Variable

`Variable` (an ABC) requires only two properties, `lb`/`ub`, and one method, `repair(x)`.
The built-in `ContinuousVariable`/`IntegerVariable`/`CategoricalVariable` are all thin implementations that simply project a value onto their own domain; if you need a variable type beyond these (a periodic variable, a log-scale variable, etc.), subclass `Variable` directly.

The following example is a variable that wraps around at the boundary instead of clamping the value.
It can be used for a design variable, like an angle, where you want a value exceeding the upper bound to be treated as continuing from the lower bound.

```python
import numpy as np
from saealib import Variable


class PeriodicVariable(Variable):
    def __init__(self, lb: float, ub: float):
        self._lb = float(lb)
        self._ub = float(ub)

    @property
    def lb(self) -> float:
        return self._lb

    @property
    def ub(self) -> float:
        return self._ub

    def repair(self, x):
        span = self._ub - self._lb
        return self._lb + np.mod(np.asarray(x, dtype=float) - self._lb, span)
```

Where `ContinuousVariable.repair()` keeps out-of-range values pinned to the boundary via `np.clip`, this implementation wraps out-of-range values back from the opposite boundary via `np.mod`.
Note that the value `Variable` represents is a value in the "encoded float space" handled on the `Population` array.
For a variable type that needs a correspondence between category values and an internal index, like `CategoricalVariable`, `repair()` should stay confined to index space, with the actual conversion to category values handled by a separate method.

## External library adapters

`PymooProblem(pymoo_problem, *, eq_tolerance=1e-4, **problem_kwargs)` wraps an already-constructed [pymoo](https://pymoo.org/) problem instance (a built-in benchmark, or existing research code) as a `Problem`, forwarding `problem_kwargs` (`comparator`, `handler`, `eps_cv`, `eps_obj`) to `Problem.__init__`; its `eq_tolerance` default is the equality tolerance `1e-4`, and the forwarded `comparator`, `eps_cv`, and `eps_obj` keep the deprecation described above.
`direction` is always all `-1`, since pymoo problems are unconditionally minimization; pymoo's inequality constraints (`G`) map to `InequalityConstraint` and equality constraints (`H`) to `EqualityConstraint`, both verbatim (no sign flip).

pymoo problems batch-evaluate (`_evaluate(X, out)`), and `PymooProblem.evaluate_batch` exploits this directly by calling the wrapped problem's own `evaluate(X, return_as_dictionary=True)` once for the whole batch; `SerialEvaluator` uses this automatically whenever it's available.
For callers that evaluate row-by-row instead (calling `Problem.evaluate`/`evaluate_constraints` directly rather than going through `SerialEvaluator`), a one-slot cache keyed on `x` still keeps this to exactly one pymoo call per candidate — `evaluate_constraints()` and `evaluate()` are called back-to-back for the same `x`, and would otherwise cost one pymoo call per constraint plus one for the objective.

See [Installation](../../getting_started/installation.md) for the `pymoo` extra.

## Related components

- [Comparator](comparators.md): Swaps out how solutions are compared, via the `comparator` argument of `Optimizer`
- [ConstraintHandler](constraints.md): The `handler` and `cv_aggregator` arguments, and the feasibility decision
- [ConstraintHandler](constraints.md): Swaps out how constraint violations are handled, via the `handler` argument
- [Crossover](../search_algorithms/crossover.md) / [Mutation](../search_algorithms/mutation.md): Operators applied per variable type as defined in `variables`
- [Constrained Optimization](../../tutorials/constraints.md): How to define constraints and choose a built-in `ConstraintHandler`

## References

- {py:class}`saealib.Problem`
- {py:class}`saealib.PymooProblem`
- {py:class}`saealib.Variable`
- {py:class}`saealib.ContinuousVariable`
- {py:class}`saealib.IntegerVariable`
- {py:class}`saealib.CategoricalVariable`
