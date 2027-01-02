---
primary_layer: layer1
related_layers: [layer2, layer3]
page_type: concept
---

# Problem

`Problem` brings the objective function, objective directions, constraints, and SearchSpace together.
`Optimizer` and each component use this `Problem` to refer to the same optimization target.

For a vector {term}`representation <representation>`, `VectorSpace` is created from `lb`, `ub`, or `variables`.
For a non-vector representation, pass a `SearchSpace` to `space`.
The design of `SearchSpace` and {term}`Genomes <genome>` is covered in [SearchSpace](search_space.md).

## Problem's role

The `Problem` constructor accepts the following arguments.

```python
Problem(
    func, dim, n_obj, direction, lb=None, ub=None,
    constraints=None, *,
    variables=None, space=None, evaluation_adapter=None,
)
```

**`func`**: The objective function used by the evaluator.
For a vector problem it normally receives an array of design variables; a non-vector problem may receive the payload produced by its evaluation adapter.
An integer-only problem passes an integer array to `func` and constraint functions; continuous, continuous-plus-integer, and categorical problems pass a floating-point array (a continuous-plus-integer value needs `int(x[i])` where an integer is required). On an integer-only problem, design values passed directly to `Problem.evaluate`/`Problem.evaluate_constraints`, initial rows carrying `f`, and stored rows are checked to be integral and converted without rounding (fractional values are refused), while candidates returned by `ask()` and unevaluated initial rows are rounded to integers before evaluation; `EvaluationAdapter` output is passed to `func` and constraint functions unchanged, never converted or rounded.
**`dim`**: The number of design-variable dimensions.
It can be omitted when `space` provides `dim`.
**`n_obj`**: The number of objective functions.

**`direction`**: An array of shape `(n_obj,)` giving the optimization direction per objective; each element must be `+1` (maximize) or `-1` (minimize).
Passing any other value raises an exception at construction time.

**`lb`**/**`ub`**: The lower and upper bounds for a vector design space.
They are required when neither `variables` nor `space` supplies the representation.
When `variables` is provided, the bounds are derived from the variables' ranges.
The bundled vector initializers (`sl.initializer.LHS`, `sl.initializer.Random`, `sl.initializer.Sobol`) sample between the bounds and need finite bounds: a variable without a finite lower or upper bound raises `ValidationError` before the first evaluation. `sl.initializer.Genome` needs finite bounds only when the space's `sample()` draws between the bounds. Give finite bounds, or use an initializer of your own that does not sample between the bounds.

**`constraints`**: A list of constraints (`InequalityConstraint` and `EqualityConstraint`).
How to define them is covered in [Constrained Optimization](../../tutorials/constraints.md).
`Problem` evaluates constraints and decides feasibility from their definitions. It does not aggregate violations or rank solutions.

**`variables`**: Specifies each design variable's type as a list of `Variable`.
This can be omitted for problems with only continuous variables, in which case every dimension is treated as `ContinuousVariable`.
If you want to mix integer and categorical variables, including `IntegerVariable`/`CategoricalVariable` here makes [sl.crossover.Crossover](../search_algorithms/crossover.md)/[sl.mutation.Mutation](../search_algorithms/mutation.md) automatically assign a different operator per variable type.

**`space`**: A `SearchSpace` that provides Genome representation and services such as sampling, validation, comparison, and distance calculation.
When `space` is passed and `variables`, `lb`, and `ub` are omitted, `dim` is obtained from the SearchSpace.
A non-vector SearchSpace may not have `lb` and `ub`.

**`evaluation_adapter`**: An `EvaluationAdapter` that converts a `GenomeBatch` into the input accepted by the objective function.
Set it explicitly on `Problem` when the representation and objective-input formats do not match.

```{note}
Older tutorials have examples using a `weight=` argument, but the current `Problem` has no such argument.
Passing `weight=` raises `ValidationError`.
```

The `comparator`, `handler`, `cv_aggregator`, `eps_cv`, and `eps_obj` arguments were removed in 0.2.0.
Passing one as a constructor keyword raises `ValidationError` naming its replacement and the call to use, and assigning `comparator`, `handler`, `eps_cv`, or `eps_obj` on a `Problem` instance raises the same error:

| Removed argument | Replacement |
|---|---|
| `comparator=` | `Optimizer(problem, comparator=...)`, or `minimize(..., comparator=...)` / `maximize(..., comparator=...)` |
| `handler=` | `Optimizer(problem, repair=..., violation_aggregator=..., comparator=...)`; register `sl.controller.EpsilonSchedule` with `Runtime.add_controller()` for a moving relaxation |
| `cv_aggregator=` | `Optimizer(problem, violation_aggregator=...)` |
| `eps_cv=` | `sl.comparator.constraint_rule.FeasibilityFirst(eps_cv=...)` on the comparator rule passed to `Optimizer(problem, comparator=...)`, or register `sl.controller.EpsilonSchedule` with `Runtime.add_controller()` |
| `eps_obj=` | `eps_obj=...` on the comparator passed to `Optimizer(problem, comparator=...)` |

## Raw evaluation and feasibility

`Problem` holds and evaluates raw values only:

- `Problem.evaluate(x)` returns the raw objective value `f(x)`.
- `Problem.evaluate_constraints(x)` returns the raw constraint values `g(x)`.
- `Problem.evaluate_batch(x)` returns `(f, g)` when the problem supports batch evaluation, otherwise `None`.

Evaluators return those raw `f` and `g` arrays in an `EvaluationResult`.
The runtime derives `cv` from stored `g` with the optimizer's [violation aggregator](constraints.md); `EvaluationResult` has no `cv` field.

`constraints` decides feasibility through `violation_from_value`: `g(x) <= threshold` for an inequality and `|h(x)| <= tolerance` for an equality, with defaults of `0` and `1e-4`.
This decision is independent of how `cv` is aggregated, and `Result`, the history's `best_f` and `feasible_ratio`, training-set labels, and the Pareto archive all apply it.

`repair` projects one solution onto the valid variable domains.
For a problem made with `space=` only, `Problem.repair(x)` clips to the space bounds when the space exposes them; otherwise it leaves the representation unchanged.
Candidate repair parts and the runtime's final clipping and rounding are configured with `Optimizer(repair=...)`.

## What lives on Optimizer

The optimizer owns the three choices that used to sit on `Problem`:

- **`comparator=`**: the [sl.comparator.Comparator](comparators.md) that ranks solutions; its `constraint_rule` child decides tiers and values.
- **`violation_aggregator=`**: the function or [sl.problem.ViolationAggregator](constraints.md) that turns per-constraint violations into `cv`.
- **`repair=`**: one repair part or a sequence of parts applied to each candidate before bounds clipping and rounding.

All three are accepted by `Optimizer`, `minimize`, and `maximize`, can be saved in presets, and have runtime {term}`positions <position>` (`comparator`, `violation_aggregator`, `repair`, or `repair[0]`, `islands[0].repair`, and so on).

`direction` is a `±1` array, unified across all of saealib, representing sign only.
No comparator or acquisition function stores a direction of its own; see [sl.comparator.Comparator](comparators.md).
Weights are a separate concept: `sl.comparator.WeightedSum`, `sl.comparator.Decomposition`, and the acquisition functions that take `weights` read them as the non-negative importance of each objective.

With `sl.comparator.Decomposition`, `weights` represents the allocation used for aggregation.
To adjust the scale of objective values for a comparator, scale them inside `func`. Surrogates and acquisition functions can [scale them on their own](../surrogate_modeling/transforms.md).

## Read-only problem views

Runs expose a `ProblemView` as a component's `problem` and as an {term}`observation <observation>`'s `problem`.
It reads attributes and ordinary methods live from the wrapped `Problem`, freezes `direction` and `n_obj`, and makes arrays read-only.
Direct objective entry points are refused: accessing `evaluate`, `evaluate_batch`, or `func` raises `AttributeError` naming the counted route, `self.solve(template, key=..., problem=...)` from an active component {term}`role <role>` with the default evaluator. Passing `problem=self.problem` makes the child share this problem's evaluation count, so give the child a condition such as `max_gen` rather than its own `max_fe`; to give the child its own `max_fe` budget, pass `problem=self.problem.derive()`.
`constraints` is a tuple of read-only references.
Each reference refuses assignment and deletion while still exposing ordinary public methods and members (values, violations, gradients, custom constraint members) and the wrapped constraint class for `isinstance` checks, including `EqualityConstraint` discrimination in custom aggregators and the pymoo adapter. Copying or deep-copying a reference returns the reference itself, so a component that stores one can be copied by `branch()`. Special methods such as `__call__`, equality between two reads, and pickling are not supported.
`evaluate_constraints`, `space`, `source`, and `derive` keep their usual behavior; `source` and derived problems are ordinary `Problem` values.

Not protected: the `Problem` the user holds, `source` and derived problems, indirect evaluation inside user methods, and other live attributes such as `space`.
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
import saealib as sl
import numpy as np


class PeriodicVariable(sl.Variable):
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

`PymooProblem(pymoo_problem, *, eq_tolerance=1e-4, **problem_kwargs)` wraps an already-constructed [pymoo](https://pymoo.org/) problem instance (a built-in benchmark, or existing research code) as a `Problem`, forwarding `problem_kwargs` such as `source` and `hard_max_fe` to `Problem.__init__`.
Its `eq_tolerance` default is the equality tolerance `1e-4`.
`direction` is always all `-1`, since pymoo problems are unconditionally minimization; pymoo's inequality constraints (`G`) map to `InequalityConstraint` and equality constraints (`H`) to `EqualityConstraint`, both verbatim (no sign flip).

pymoo problems batch-evaluate (`_evaluate(X, out)`), and `PymooProblem.evaluate_batch` exploits this directly by calling the wrapped problem's own `evaluate(X, return_as_dictionary=True)` once for the whole batch; `sl.evaluator.Serial` uses this automatically whenever it's available.
For callers that evaluate row-by-row instead (calling `Problem.evaluate`/`evaluate_constraints` directly rather than going through `sl.evaluator.Serial`), a one-slot cache keyed on `x` still keeps this to exactly one pymoo call per candidate — `evaluate_constraints()` and `evaluate()` are called back-to-back for the same `x`, and would otherwise cost one pymoo call per constraint plus one for the objective.

See [Installation](../../getting_started/installation.md) for the `pymoo` extra.

## Related components

- [sl.comparator.Comparator](comparators.md): Swaps out how solutions are compared, via the `comparator` argument of `Optimizer`
- [Constraints and violation aggregation](constraints.md): Feasibility, `violation_aggregator`, `sl.repair.Repair`, and constraint rules
- [sl.crossover.Crossover](../search_algorithms/crossover.md) / [sl.mutation.Mutation](../search_algorithms/mutation.md): Operators applied per variable type as defined in `variables`
- [Constrained Optimization](../../tutorials/constraints.md): Defining constraints and configuring repair or violation aggregation

## References

- {py:class}`saealib.Problem`
- {py:class}`saealib.PymooProblem`
- {py:class}`saealib.Variable`
- {py:class}`saealib.ContinuousVariable`
- {py:class}`saealib.IntegerVariable`
- {py:class}`saealib.CategoricalVariable`
