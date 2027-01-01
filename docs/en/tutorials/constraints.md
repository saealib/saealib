---
primary_layer: layer1
related_layers: [layer2, layer3]
page_type: tutorial
---

# Constrained Optimization

Solve a problem with constraints on the design variables using `saealib`.

With `minimize()`, you can pass a string or instance for the algorithm, surrogate, and evaluation strategy.
The examples on this page add only problem-specific settings and use defaults for everything else.

:::{admonition} What you'll be able to do
:class: tip

By the end of this page, you'll be able to define constraints on a `Problem`, check feasibility, and configure violation aggregation or repair.
:::

For a simple objective-function optimization, use [Single-objective optimization](single_objective.md). To implement custom constraint handling, see [Custom components](custom_components.md).
This page covers defining constraints on a `Problem`, checking feasibility, and configuring violation aggregation or repair.

## Set up the problem

Assume a problem that, in addition to the objective function, has an inequality constraint `g(x) <= 0` that the solution must satisfy.

```python
import numpy as np


def expensive_func(x):
    return np.sum(x**2)


def g1(x):
    # require the sum of the design variables to be at least 1
    return 1.0 - np.sum(x)


DIM = 5
LB = [-5.0] * DIM
UB = [5.0] * DIM
```

Only solutions satisfying `g1(x) <= 0` are feasible.
On a constrained problem the default surrogate learns the objective and all constraints on the main archive rows; explicit managers are honored and warned about when they omit them, and explicit constraint targets whose model refuses them are rejected before the run. A constraint with its own function can be marked `computed=True` to evaluate it directly for candidates instead of learning it; see [Constraints and violation aggregation](../concepts/problem_and_ranking/constraints.md).

## Define constraints

A constraint is defined with `InequalityConstraint(func, threshold=0.0)` and passed to `Problem`'s `constraints` argument.

```python
import saealib as sl

constraint = sl.InequalityConstraint(g1, threshold=0.0)

problem = sl.Problem(
    func=expensive_func,
    dim=DIM,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=LB,
    ub=UB,
    constraints=[constraint],
)

result = sl.minimize(problem, max_fe=1000, seed=0)
print(result.x, result.f)
print(constraint.violation(result.x))  # 0.0 means the constraint is satisfied
```

To impose a constraint of the form `g(x) >= threshold`, pass `func` with its sign flipped.

For an equality constraint `h(x) = 0`, use `EqualityConstraint(func, tolerance=1e-4)` instead of combining two sign-flipped `InequalityConstraint`s; 1e-4 is the default equality tolerance, matching CEC 2006 and pymoo.

```python
import saealib as sl

def h1(x):
    # require the sum of the design variables to be exactly 1
    return np.sum(x) - 1.0


equality = sl.EqualityConstraint(h1, tolerance=1e-4)
```

`EqualityConstraint` treats solutions satisfying `|h(x)| <= tolerance` as feasible.

## Check feasibility

A solution is feasible when every constraint is satisfied after its own tolerance: `g(x) <= threshold` for an inequality and `|h(x)| <= tolerance` for an equality.

```python
g = result.ctx.archive.get_array("g")
feasible = np.array(
    [
        all(
            c.violation_from_value(float(value)) == 0.0
            for c, value in zip(problem.constraints, row)
        )
        for row in g
    ]
)
print(f"feasible: {feasible.sum()} / {len(feasible)}")
```

`result.feasible` tells whether the solutions in `result.x`/`result.f` satisfy every constraint; when it is `False`, they are the evaluated solutions with the minimum `cv`.
The same decision applies to `result.x`/`result.f`, the history's `best_f` and `feasible_ratio`, training-set labels, and the Pareto archive.
It therefore does not depend on how violations are aggregated into `cv` or on any ε relaxation used during search.
With `sl.strategy.GenerationBased` and `gen_ctrl > 0`, the final population may contain predicted rows with placeholder `g=0`, depending on the algorithm's `tell()` implementation; for example, GA can retain them.
The `feasible_ratio` and `min_cv` in History's `summary` are computed only over the rows of `state.population` that were truly evaluated, so these rows are not counted; both are NaN when no row has been truly evaluated.
True evaluation values remain in the archive.
The default criterion of `result.best()` and `result.front()` uses that decision as well: feasible solutions come first and are then filtered by Pareto dominance.
When no solution is feasible, the default criterion uses the first row with the minimum `cv` for a single-objective problem, and `result.front()` for a multi-objective problem returns the non-dominated solutions among the rows with the minimum `cv`.
A supplied criterion keeps its own constraint rule and ranks the rows with the smallest rule tier.

`Problem.eps_cv` from 0.1.0 no longer exists; the constraint definitions decide reported feasibility (`result.feasible` or the per-constraint check above), and the search-side relaxation is `sl.comparator.constraint_rule.FeasibilityFirst(eps_cv=...)`.

## Customize violation aggregation and repair

`Problem` evaluates constraints and decides feasibility from their definitions. It does not aggregate violations or correct objective values.
The optimizer turns the raw per-constraint violations into `cv` and orders infeasible solutions with it; `cv` does not decide feasibility.

Pass an aggregation function or a `sl.problem.ViolationAggregator` to `minimize(..., violation_aggregator=...)`, `maximize(..., violation_aggregator=...)`, or `Optimizer(problem, violation_aggregator=...)`.
The default sums the per-constraint violations.
The function is always called with all three arguments `f(violations, x, g)`:

- `violations` has shape `(n_rows, n_constraints)`, with each constraint's threshold or tolerance applied and every value non-negative.
- `x` holds the solutions of those rows: the population's `x` column for vector genomes, or the genome batch for other representations.
- `g` holds the raw constraint values, shape `(n_rows, n_constraints)`.

Return one non-negative value per row; positive infinity is allowed, while NaN, negative values, and a wrong shape are refused.
The aggregation contract is `cv == 0` if and only if every violation is zero, and its only role is ordering infeasible solutions.

```python
import saealib as sl
import numpy as np

DIM = 5
LB = [-5.0] * DIM
UB = [5.0] * DIM


def expensive_func(x):
    return np.sum(x**2)


constraint = sl.InequalityConstraint(lambda x: 1.0 - np.sum(x), threshold=0.0)

problem = sl.Problem(
    func=expensive_func,
    dim=DIM,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=LB,
    ub=UB,
    constraints=[constraint],
)


def squared_inequality(violations, x, g):
    del x, g
    return np.sum(violations**2, axis=1)


result = sl.minimize(
    problem,
    max_fe=1000,
    seed=0,
    violation_aggregator=squared_inequality,
)
```

For reusable components, subclass `sl.problem.ViolationAggregator` and implement `aggregate(self, violations, x, g)`.
Replacing an aggregator or changing its parameters at a commit point recomputes `cv` from stored `g` without running evaluations and rolls back on failure.
See [Constraints and violation aggregation](../concepts/problem_and_ranking/constraints.md) for the full contract and the former epsilon aggregation written as a function of raw `g`.

Repair uses the same optimizer-owned pattern: `repair=` takes one `sl.repair.Repair` or a sequence of parts, applies them in order, and then always clips to the bounds and rounds integer and categorical variables.
Built-in parts are `sl.repair.BoundReflect`, `sl.repair.BoundReinit`, and `sl.repair.Gradient(max_iter=1, epsilon=1e-6)`.

| Part | Behavior |
|------|----------|
| `sl.repair.BoundReflect` | Reflects out-of-bounds values back into the bounds |
| `sl.repair.BoundReinit` | Draws out-of-bounds values uniformly inside the bounds with `self.rng` |
| `sl.repair.Gradient` | Moves a violated solution toward feasibility using constraint gradients |

```python
import saealib as sl

result = sl.minimize(
    problem,
    max_fe=1000,
    seed=0,
    repair=[sl.repair.BoundReflect(), sl.repair.Gradient(max_iter=2)],
)
```

`sl.repair.Gradient` refuses an integer-only problem at preparation and on direct repair calls because its finite differences need fractional perturbations; mixed continuous-plus-integer problems keep working and round their integer variables after repair. Non-vector genomes (permutations and sequences) refuse `repair=` at preparation and keep their default behavior.
For a moving search-side relaxation, keep using `sl.comparator.constraint_rule.FeasibilityFirst(eps_cv=...)` on the comparator rule with `sl.controller.EpsilonSchedule`; that relaxation changes neither reported feasibility nor the violation aggregator.

## Related concepts and reference

- {py:class}`saealib.InequalityConstraint` / {py:class}`saealib.EqualityConstraint`
- {py:class}`saealib.Problem`
- {py:class}`sl.problem.ViolationAggregator` / {py:class}`sl.repair.Repair` / {py:class}`sl.repair.BoundReflect` / {py:class}`sl.repair.BoundReinit` / {py:class}`saealib.repair.Gradient`
- {py:func}`saealib.minimize`
