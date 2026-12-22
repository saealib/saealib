---
primary_layer: layer3
page_type: concept
---

# ConstraintHandler

The basic way to define constraints (`InequalityConstraint`/`EqualityConstraint`), how to specify `Problem`'s `handler` argument, and how to choose among the three built-in handlers are covered in [Constrained Optimization](../../tutorials/constraints.md).
This page focuses on writing a custom `ConstraintHandler`, building on that foundation.

## ConstraintHandler's role

`ConstraintHandler` exposes its handling of constraints as a set of swappable lifecycle hooks.

```
Ask            -> [repair(x, constraints, lb, ub)]
               -> evaluate f, g
               -> [compute_cv(constraints, x, g)]        -> cv
               -> [augment_objective(f, constraints, x, g)] -> f'
Tell           -> Comparator with constraint_rule tiers and values
Generation end -> [on_generation_end(gen, population)]
```

Only `compute_cv` is abstract; every other hook has a default implementation.
A custom `ConstraintHandler` only needs to override the hooks it needs.

**`repair(x, constraints, lb, ub)`**: Called after crossover and mutation, before evaluation.
The default is `np.clip(x, lb, ub)` — simply clipping to the bounds.
An override may add trailing keyword arguments of its own; the base accepts none.

**`compute_cv(constraints, x, g)`** (abstract): Aggregates the set of constraints into a single `cv` value.

**`augment_objective(f, constraints, x, g)`**: Transforms the objective value using constraint information.
The default is the identity function (no transformation) — this is where you'd override to implement a penalty-function method or the augmented Lagrangian method.
None of the three built-in handlers override this hook, so it's currently left open as a future extension point.

**`feasibility_threshold`** (property): Defaults to `0.0`.
This value belongs to the handler and does not reach the comparator. The search-time relaxation is `comparator.constraint_rule.eps_cv`: the deprecated `Problem(eps_cv=...)` seeds it on the default `FeasibilityFirst` rule, and `EpsilonSchedule` writes the running value. Neither decides reported feasibility.

**`on_generation_end(gen, population)`**: Called at the end of a generation.
The default is a no-op; used by handlers with internal state that updates an ε value per generation, such as `EpsilonConstraintHandler`.

## Constraint violation and feasibility

Feasibility is decided from the constraint definitions, not from the aggregate `cv`: a solution is feasible when `violation_from_value` returns zero for every constraint after its own tolerance, that is `g(x) <= threshold` for an inequality and `|h(x)| <= tolerance` for an equality.
`Result`, the history's `best_f` and `feasible_ratio`, the `FeasibilityClassificationSet` training set, and the Pareto archive all use this decision, so relaxing a comparator during search never changes what is reported as feasible.
With `GenerationBasedStrategy` and `gen_ctrl > 0`, the final population may contain predicted rows with placeholder `g=0`, depending on the algorithm's `tell()` implementation; for example, GA can retain them.
The `feasible_ratio` and `min_cv` in History's `summary` are computed only over the rows of `state.population` that were truly evaluated, so these rows are not counted; both are NaN when no row has been truly evaluated.
True evaluation values remain in the archive.
To classify rows yourself, apply `violation_from_value` to each row's `g` column: a row is feasible when every result is zero.

The aggregate `cv` has one job: ordering infeasible solutions against each other.
Its contract is `cv == 0` if and only if every per-constraint violation is zero, plus monotonicity.
The default aggregation is `sum_violation`, the sum of the per-constraint violations, which is also what `StaticToleranceHandler` computes.
`Problem(cv_aggregator=...)` replaces it with any callable `cv_aggregator(constraints, x, g) -> float`, including a plain function; without `cv_aggregator`, a handler's `compute_cv` supplies `cv`.

`EpsilonConstraintHandler` is a search-side exception to the aggregation contract: its formula (`|h(x)|` for equalities, `max(0, g(x) - threshold) ** 2` for inequalities) reaches zero only when an equality residual is exactly zero, which is stricter than the constraint tolerance.
That formula is kept for the ε-constrained method; the handler's `feasibility_threshold` stays on the handler and does not reach the comparator. Reported feasibility always comes from the constraint definitions above.

## Hooks overridden by the built-in handlers

| Class | Hooks overridden |
|---|---|
| `StaticToleranceHandler` | `compute_cv` / `feasibility_threshold` |
| `EpsilonConstraintHandler` | `compute_cv` / `feasibility_threshold` / `on_generation_end` |
| `GradientRepairHandler` | `repair` / `compute_cv` |

`EpsilonConstraintHandler` {cite}`mezuramontes2011epsilon` updates ε per generation via a function `schedule(gen) -> float`.
Built-in schedule-generating functions `linear_epsilon_schedule(eps0, n_gen)`/`exponential_epsilon_schedule(eps0, decay)` are also exposed.

`GradientRepairHandler` {cite}`chootinan2006gradientrepair` overrides `repair()` with a simultaneous Moore-Penrose pseudoinverse update over the currently-violated constraints (equality and inequality alike).
Constraints whose `gradient()` returns `None` fall back to a forward-difference numerical approximation rather than being skipped.

## Extension points on InequalityConstraint/EqualityConstraint

`InequalityConstraint` itself also has two extension points.

**`gradient(x)`**: Returns `None` by default.
Override it to return an analytical gradient vector; otherwise `GradientRepairHandler` falls back to a numerical approximation.

**`violation_from_value(g)`**: Defines the conversion from the raw constraint value `g(x)` to a violation amount.
The default is `max(0, g - threshold)`.
`EqualityConstraint` overrides only this method, defining its own conversion, `max(0, |h(x)| - tolerance)`.

## Implementing a custom ConstraintHandler

If you need a custom constraint-handling strategy, subclass `ConstraintHandler` and implement only `compute_cv()`.
The following example is a penalty-function method that adds the constraint violation to the objective value.

```python
from saealib import ConstraintHandler


class PenaltyHandler(ConstraintHandler):
    """Adds the violation amount to the objective value as a penalty."""

    def __init__(self, penalty_coeff: float = 1e3):
        self.penalty_coeff = penalty_coeff

    def compute_cv(self, constraints, x, g):
        return sum(max(0.0, gi) for gi in g)

    def augment_objective(self, f, constraints, x, g):
        cv = self.compute_cv(constraints, x, g)
        return f + self.penalty_coeff * cv
```

While overriding `augment_objective` to add the penalty to the objective value, you can also implement `compute_cv` to always return `0` as the constraint violation, giving a configuration that handles infeasibility purely through the penalty-function method (treating every solution as feasible).

## Constraint rules

A comparator delegates the treatment of constraints to its `constraint_rule`
child component. A rule returns `(tier, values)` from `apply(population)`:
smaller tiers always win, and rows of one tier are compared by `values`. The
first `n_obj` columns of `values` follow the problem's direction; extra columns
are smaller-better. A one-objective problem with an extra violation column runs
as a two-objective Pareto ranking when paired with `NSGA2Comparator`.

```python
import numpy as np
from saealib import (
    ConstraintRule,
    DirectStrategy,
    InequalityConstraint,
    LHSInitializer,
    NSGA2Comparator,
    Optimizer,
    Problem,
    max_fe,
)

problem = Problem(
    func=lambda x: np.asarray([float(np.sum(np.asarray(x) ** 2))]),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
    constraints=[InequalityConstraint(lambda x: 1.0 - float(np.sum(x)))],
)


class ViolationAsObjective(ConstraintRule):
    """Add the constraint violation as a smaller-better value column."""

    def apply(self, population):
        f = np.asarray(population.get_array("f"), dtype=float)
        cv = np.asarray(population.get_array("cv"), dtype=float)
        return np.zeros(len(cv)), np.column_stack([f, cv])


optimizer = Optimizer(
    problem,
    strategy=DirectStrategy(),
    comparator=NSGA2Comparator(
        direction=problem.direction,
        constraint_rule=ViolationAsObjective(),
    ),
    initializer=LHSInitializer(12, 8),
    termination=max_fe(20),
)
with optimizer.create_runtime(seed=0) as runtime:
    state = runtime.run()
print(len(state.archive))
```

Built-in rules are `FeasibilityFirst(eps_cv=0.0)` (the default), `Penalty(weight=10.0)` (one tier, penalized objective values), and
`StochasticRanking(pf=0.45)` (Runarsson and Yao's stochastic ranking, which borrows the comparator's objective ranking through `rank_objectives`).

## Augmented Lagrangian with a controller

A rule can read raw `g` and use the problem constraints' thresholds. Its
multipliers are parameters of the rule; a controller updates them at commit
points with `SetParameter` on `"comparator.constraint_rule"`.

```python
import numpy as np
from saealib import (
    ConstraintRule,
    Controller,
    DirectStrategy,
    InequalityConstraint,
    LHSInitializer,
    Optimizer,
    Problem,
    SetParameter,
    SingleObjectiveComparator,
    max_fe,
)
from saealib.component import Position, runtime_parameters

problem = Problem(
    func=lambda x: float(np.sum(np.asarray(x) ** 2)),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
    constraints=[InequalityConstraint(lambda x: 1.0 - float(np.sum(x)))],
)


@runtime_parameters("lam", "mu")
class AugmentedLagrangian(ConstraintRule):
    def __init__(self, lam, mu=1.0):
        self.lam = np.asarray(lam, dtype=float)
        self.mu = float(mu)

    def apply(self, population):
        f = np.asarray(population.get_array("f"), dtype=float)
        g = np.asarray(population.get_array("g"), dtype=float)
        thresholds = np.array([c.threshold for c in self.problem.constraints])
        c = g - thresholds
        term = (np.maximum(0.0, self.lam + self.mu * c) ** 2 - self.lam**2)
        penalty = term.sum(axis=1) / (2.0 * self.mu)
        return np.zeros(len(c)), f - penalty[:, None] * self.problem.direction


class UpdateMultipliers(Controller):
    def __init__(self, every=1):
        self.every = every

    def decide(self, state):
        if state.gen == 0 or state.gen % self.every:
            return ()
        rule = state.tree[Position.parse("comparator.constraint_rule")]
        archive = state.archive.extract(np.arange(len(state.archive)))
        best = int(state.comparator.sort_population(archive)[0])
        g = np.asarray(archive.get_array("g")[best], dtype=float)
        thresholds = np.array([c.threshold for c in state.problem.constraints])
        lam = np.maximum(0.0, rule.lam + rule.mu * (g - thresholds))
        return (SetParameter("comparator.constraint_rule", "lam", lam),)


optimizer = Optimizer(
    problem,
    strategy=DirectStrategy(),
    comparator=SingleObjectiveComparator(
        direction=-1.0,
        constraint_rule=AugmentedLagrangian([0.0]),
    ),
    initializer=LHSInitializer(20, 20),
    termination=max_fe(400),
)
runtime = optimizer.create_runtime(seed=0)
runtime.add_controller(UpdateMultipliers(every=1))
try:
    state = runtime.run()
    print(len(state.archive), runtime.optimizer.comparator.constraint_rule.lam)
finally:
    runtime.close()
```

## Related components

- [Constrained Optimization](../../tutorials/constraints.md): Defining constraints and basic usage of the built-in handlers
- [Problem](problem.md): How to pass the `handler` and `cv_aggregator` arguments
- [Comparator](comparators.md): The `constraint_rule` whose `eps_cv` carries the search-time relaxation

## References

- {py:class}`saealib.ConstraintHandler`
- {py:class}`saealib.StaticToleranceHandler`
- {py:class}`saealib.EpsilonConstraintHandler`
- {py:class}`saealib.GradientRepairHandler`
- {py:class}`saealib.InequalityConstraint`
- {py:class}`saealib.EqualityConstraint`
- {py:func}`saealib.problem.constraint.sum_violation`
- {py:func}`saealib.linear_epsilon_schedule`
- {py:func}`saealib.exponential_epsilon_schedule`
