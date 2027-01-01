---
primary_layer: layer2
related_layers: [layer3]
page_type: concept
---

# Comparator

`Optimizer` delegates deciding the relative superiority of solutions to `sl.comparator.Comparator`, a swappable top-level component.
Pass it with `Optimizer(problem, comparator=...)` or replace it at runtime with `ReplaceComponent("comparator", comparator)`.

```python
import numpy as np
from saealib import Optimizer, Problem, max_fe
import saealib as sl

problem = Problem(
    lambda x: np.array([x[0], 1.0 - x[0]]),
    dim=1,
    n_obj=2,
    direction=np.array([-1.0, -1.0]),
    lb=[0.0],
    ub=[1.0],
)
optimizer = Optimizer(
    problem,
    comparator=sl.comparator.Hypervolume(),
    termination=max_fe(5),
)
with optimizer.create_runtime(seed=0) as runtime:
    state = runtime.run()
print(state.comparator is not None)
```

The comparator is an optimizer binding slot, not part of the problem.
When no comparator is set, `Optimizer` selects one from the number of objectives (`sl.comparator.SingleObjective` when `n_obj == 1`, `sl.comparator.NSGA2` when `n_obj > 1`) and records that origin as a framework default; a comparator set explicitly always wins.
The comparator ranks in the problem's `direction`; see [Direction](#comparator-direction).
A comparator whose per-objective weights or reference points do not match the problem's objective count is reported by `Optimizer.validate()` or `Optimizer.diagnose()` with diagnostic codes `objective_count_mismatch` and `reference_points_dimension_mismatch`.
During a run every component reads the active comparator through `state.comparator`. The comparator holds a `constraint_rule` child component that decides the feasibility tiers, so the search orders solutions with the same comparator and rule everywhere.

The `Problem(comparator=...)`, `Problem(eps_obj=...)`, and `Problem(eps_cv=...)` arguments were removed; passing them raises `ValidationError` naming `Optimizer(problem, comparator=...)`.
Configure the comparator and its rule on the optimizer or on `minimize`/`maximize`.

Islands each keep their own comparator: the default is created per `Optimizer`, so two islands do not share one. A comparator instance passed to the `comparator` argument of several Optimizers stays shared deliberately, including its constraint rule, so sharing one across islands with different constraint rules is not recommended.

## Comparator's role

`sl.comparator.Comparator` implements `sort_population` and `compare_population` in the base class by applying its `constraint_rule` child once per population, caching one ranking object holding the tier, values, and each tier's rows, group, and order, then ordering each tier with `order` and comparing rows of one tier with `compare`. Sorting and pairwise comparison read the same cached ranking, so they agree even when `order` draws random numbers.

- **`__init__(weights, eps_obj, *, constraint_rule=None)`**: holds `weights`/`eps_obj` and the rule; omitting `constraint_rule` creates `sl.comparator.constraint_rule.FeasibilityFirst()`
- **`sort_population(population, *, direction=None) -> np.ndarray`**: returns the whole population from best to worst
- **`compare_population(population, idx_a, idx_b, *, direction=None) -> int`**: compares two rows of the population (`-1`: a is better, `1`: b is better, `0`: equal)
- **`order(group) -> np.ndarray`**: returns the rows of one-tier `group` from best to worst; `group.f` holds the values from the rule
- **`compare(group, idx_a, idx_b) -> int`**: compares two rows within one tier; the default uses their positions in `order`

A one-row tier does not call `order`. A custom comparator that only implements `order` works with every rule; a custom rule only needs `apply(population)` returning `(tier, values)`, with any columns after the first `n_obj` smaller-better. The base cache key includes the comparator's own attributes and its constraint rule, so changing an attribute such as `self.k` gives a new ranking without overriding `_criterion_key`. Extra value columns after the objectives are refused by default; a custom comparator whose `order` or `compare` uses them sets the class attribute `accepts_extra_values = True`. Rows with NaN in `f` rank behind every row that has a value: the rule sees only the rows with a value, and the others form a last tier. If no row has a value, the rule sees them all.

Having `__init__` be an abstract method is different from other components.
Subclasses implementing a custom `sl.comparator.Comparator` must always call `super().__init__(weights, eps_obj, constraint_rule=...)`. Pass an empty array as `weights` when the comparator has none.

It also provides three concrete methods for population-relative ranking state that must persist across selections rather than being derived fresh from `f`/`cv` each time.
`get_required_attrs` and `prepare_population` have an empty/no-op default; `rank_population` composes the other two and is not itself a no-op:

- **`get_required_attrs(problem) -> list[PopulationAttribute]`**: declares the `PopulationAttribute`s the comparator needs `Population`/`Archive` to carry. Empty by default
- **`prepare_population(population) -> None`**: freshly recomputes and writes those attributes for the given population. No-op by default
- **`rank_population(population, *, direction=None) -> np.ndarray`**: `prepare_population` followed by `sort_population`. Environmental selection on a freshly merged pool calls this so persisted state is recomputed for the new set before ranking

A `sl.comparator.Comparator` that derives its full ranking from the population currently being ranked, without needing to carry state across population extraction, needs none of the three.
`sl.comparator.SPEA2` is the built-in example where ranking state must survive environmental selection: fitness computed on a tier group is written back to the ranked population and reused by a later smaller population.

(comparator-direction)=
## Direction

`Problem.direction` is the only place where a run learns which objectives are maximized. A comparator takes no `direction` in its constructor, and passing one raises `ValidationError`.

`self.direction` is readable in every comparator and cannot be assigned. It is the `direction` passed to the current call, otherwise the direction of the problem being solved. The comparator a run used keeps the direction of its problem after the run has ended. A comparator you create and call yourself has no problem: `self.direction` is then `None` and every objective is minimized.

`sort_population`, `rank_population`, and `compare_population` accept `direction` with one `+1` or `-1` per objective, for calls outside a run and for ranking in another direction. It counts for that call only. A subclass that overrides `order`, `compare`, or one of these three methods does not have to declare it; declare `direction=None` if a static type checker asks for it.

```python
import numpy as np
from saealib import Population, PopulationAttribute
import saealib as sl

population = Population(
    [PopulationAttribute("f", float, (1,)), PopulationAttribute("cv", float, ())], 3
)
population.extend({"f": np.array([[2.0], [1.0], [3.0]]), "cv": np.zeros(3)})
comparator = sl.comparator.SingleObjective()
print(comparator.sort_population(population))  # [1 0 2]
print(comparator.sort_population(population, direction=[+1]))  # [2 0 1]
```

`sl.comparator.SPEA2` stores the direction it computed `spea2_fitness` in next to it, in `spea2_direction`. It uses the stored fitness only when every row was computed in the direction that counts now, and otherwise computes the fitness from the rows it is given. A call that is passed `direction` does not overwrite fitness stored in another direction.

A comparator that holds another comparator passes `direction=self.direction` on. Code that hands work to other threads reads `self.direction` first: a passed direction is not visible in another thread.

## Built-in Comparators

| Class | When to use |
|---|---|
| `sl.comparator.SingleObjective` | Single-objective problems |
| `sl.comparator.WeightedSum` | Scalarization via weighted linear combination. Works for both single- and multi-objective |
| `sl.comparator.ParetoComparator` | Ranks by dominance relation only (no secondary metric such as crowding) |
| `sl.comparator.NSGA2` | Pareto rank + crowding distance {cite}`deb2002nsga2` |
| `sl.comparator.SPEA2` | SPEA2 fitness, which depends on the entire population {cite}`zitzler2001spea2` |
| `sl.comparator.Hypervolume` | Front rank + exclusive HV contribution (SMS-EMOA style) {cite}`beume2007smsemoa` |
| `sl.comparator.EpsilonDominance` | Ranking via ε-dominance {cite}`laumanns2002epsilon` |
| `sl.comparator.NSGA3` | Niche preservation via reference points {cite}`deb2014nsga3` |
| `sl.comparator.RNSGA2` | Preference guidance via user-specified reference points {cite}`deb2006rnsga2` |

`sl.comparator.SingleObjective(*, eps_obj=1e-6, constraint_rule=None)` ranks by the only objective. Omitting `constraint_rule` creates `sl.comparator.constraint_rule.FeasibilityFirst()`.

`sl.comparator.WeightedSum(weights=None, *, eps_obj=1e-6, constraint_rule=None)` ranks by the sum over the objectives of direction × weight × value, higher being better.
`weights` is the importance of each objective, with the same rules as the `weights` of the [acquisition functions](../surrogate_modeling/acquisition_functions.md): finite and non-negative, at least one positive, one per objective. An objective with weight `0` is ignored, and omitting `weights` weighs all objectives equally.

The relaxation tolerance `eps_cv` belongs to the constraint rule: `sl.comparator.constraint_rule.FeasibilityFirst(eps_cv=0.0)` defaults to `0.0`, so `cv == 0` marks a feasible solution. `sl.controller.EpsilonSchedule` writes `comparator.constraint_rule.eps_cv` at every commit point, and that rule must declare `eps_cv`. Pass `eps_cv` to the rule when the comparator is constructed. A rule decides the tiers and values, so changing its parameters changes the comparator's cache key.

`sl.comparator.ParetoComparator(*, eps_obj=1e-6, sorter=non_dominated_sort, dominator=None, constraint_rule=None)` ranks the population by dominance relation alone inside each rule tier.
It's the common base of `sl.comparator.NSGA2`/`sl.comparator.Hypervolume`/`sl.comparator.NSGA3`/`sl.comparator.RNSGA2`/`sl.comparator.EpsilonDominance`, and can also be used standalone as a concrete class.
The `dominator` argument injects a [sl.comparator.dominator.Dominator](dominance.md) and the `sorter` argument injects a [NonDominatedSorter](nondominated_sorting.md) — independent swap points from each other.

`sl.comparator.NSGA2` adds secondary ranking by crowding distance on top of `sl.comparator.ParetoComparator`.
The ranking is stored as one object in `Population`'s cache (`get_cache`/`set_cache`) under the comparator's full ordering criterion and reused within the generation until the population or criterion changes.

### Population-relative Comparators

`sl.comparator.SPEA2` and `sl.comparator.Hypervolume` compute their ordering from the entire tier group, so `order(group)` and `compare(group, idx_a, idx_b)` use the group passed to them.
A value-only comparison of two isolated objective/cv tuples is not part of the API; callers that need pairwise decisions put the rows in one population and call `compare_population()`. PSO compares the new particle rows followed by the personal bests, `sl.surrogate.training_set.PairwiseComparison` applies the rule once to the source rows and compares same-tier pairs as two-row groups, and `sl.surrogate.training_set.ReferencePointComparison` chooses `sort_population(ref_source)[0]` and labels archive rows against it by applying the rule once to the archive rows and that reference row.

`sl.comparator.SPEA2` uses the `get_required_attrs`/`prepare_population` pair described above: `get_required_attrs` declares the persistent attributes `spea2_fitness` and `spea2_direction`, and `prepare_population` computes $S(i)$/$R(i)$/$D(i)$/$F(i)$ from each tier's values, writes it there with its direction, and keeps the ranking valid.
Environmental selection (`sl.survivor_selection.Truncation` calling `rank_population`) recomputes fitness fresh over the merged pool; surviving rows carry their fitness so `compare_population()` during the next generation's mating selection reuses the persisted values.

`sl.comparator.Hypervolume`'s HV computation performs O(N) leave-one-out evaluations per front.
For problems with many objectives, this computational cost grows large.

```{note}
Separate from `sl.comparator.Hypervolume`'s internal implementation, there is a public function `saealib.hypervolume(f, reference_point)`.
This can be used standalone as a performance metric for evaluating results after optimization, and is unrelated to `sl.comparator.Hypervolume`.
See [Utils](../../api/utils.md) for details.
```

### Comparators using reference points

`sl.comparator.NSGA3(reference_points, *, ...)` requires `reference_points` (`shape (n_ref, n_obj)`, points on the unit simplex).
Normally, you pass points generated uniformly via `saealib.uniform_weight_vectors(n_obj, n_divisions)`.
Pass `seed=` to control the random stream used for niche tie-breaking; when omitted, the run provides a stream.

Unlike `sl.comparator.NSGA3`, `sl.comparator.RNSGA2(reference_points, epsilon=0.001, *, ...)` doesn't require the reference points to lie on the unit simplex — you can specify the objective values you actually want (an aspiration point) directly.
`epsilon` is the radius of the ε-clearing that thins out solutions close to the same reference point.

`sl.comparator.EpsilonDominance(eps, mode="additive", *, ...)` is a thin wrapper that simply swaps `sl.comparator.ParetoComparator`'s `dominator` for an [sl.comparator.dominator.Epsilon](dominance.md).

[sl.decomposition.DecompositionComparator](decomposition.md) is a Comparator that ranks using MOEA/D-style scalarization.
See that page for details.

## Implementing a custom Comparator

Subclass `sl.comparator.Comparator`, call `super().__init__(...)`, and implement `order(group)`.
The base class applies the comparator's constraint rule, splits the population
into tiers, sorts each tier with `order`, and derives `compare_population` and
the default pairwise `compare` from the order. Override `compare(group, idx_a,
idx_b)` only when the pairwise result cannot be read from the positions in
`order`.

```python
import numpy as np
import saealib as sl
from saealib import (
    InequalityConstraint,
    Optimizer,
    Problem,
    max_fe,
)


class FirstObjectiveComparator(sl.comparator.Comparator):
    """Order rows by the first objective in the problem's direction."""

    def __init__(self, *, eps_obj=1e-6, constraint_rule=None):
        super().__init__(np.empty(0), eps_obj, constraint_rule=constraint_rule)

    def order(self, group):
        values = np.asarray(group.get_array("f"), dtype=float)
        direction = -1.0 if self.direction is None else self.direction[0]
        return np.argsort(-(values[:, 0] * direction), kind="stable")


problem = Problem(
    func=lambda x: float(np.sum(np.asarray(x) ** 2)),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
    constraints=[InequalityConstraint(lambda x: 1.0 - float(np.sum(x)))],
)
optimizer = Optimizer(
    problem,
    strategy=sl.strategy.Direct(),
    comparator=FirstObjectiveComparator(),
    initializer=sl.initializer.LHS(12, 8),
    termination=max_fe(20),
)
with optimizer.create_runtime(seed=0) as runtime:
    state = runtime.run()
print(len(state.archive))
```

## Related components

- [sl.comparator.dominator.Dominator](dominance.md): The `dominator` argument of the `sl.comparator.ParetoComparator` family
- [NonDominatedSorter](nondominated_sorting.md): The `sorter` argument of the `sl.comparator.ParetoComparator` family
- [sl.decomposition.Decomposition](decomposition.md): The scalarization functions used by `sl.decomposition.DecompositionComparator`
- [Problem](problem.md): Raw objective and constraint evaluation, and why comparator lives on `Optimizer`
- [sl.parent_selection.ParentSelection](../search_algorithms/parent_selection.md) / [sl.survivor_selection.SurvivorSelection](../search_algorithms/survivor_selection.md): Operators that use `sl.comparator.Comparator` to select individuals
- [Population](../observation_and_state/population.md): The `PopulationAttribute` schema that `get_required_attrs` extends

## References

- {py:class}`sl.comparator.Comparator`
- {py:class}`saealib.comparator.SingleObjective`
- {py:class}`saealib.comparator.WeightedSum`
- {py:class}`sl.comparator.ParetoComparator`
- {py:class}`saealib.comparator.NSGA2`
- {py:class}`saealib.comparator.SPEA2`
- {py:class}`saealib.comparator.Hypervolume`
- {py:class}`saealib.comparator.EpsilonDominance`
- {py:class}`saealib.comparator.NSGA3`
- {py:class}`saealib.comparator.RNSGA2`
- {py:func}`saealib.hypervolume`
- {py:class}`sl.comparator.constraint_rule.ConstraintRule`
- {py:class}`sl.comparator.constraint_rule.FeasibilityFirst`
- {py:func}`saealib.comparator.default_comparator`
