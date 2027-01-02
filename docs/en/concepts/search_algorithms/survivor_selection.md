---
primary_layer: layer3
page_type: concept
---

# SurvivorSelection

`sl.algorithm.GA` (`sl.algorithm.GA`) delegates choosing which individuals survive into the next generation from a selection pool to `sl.survivor_selection.SurvivorSelection`, a swappable operator.
To change the generational-replacement scheme, you only need to swap out this `sl.survivor_selection.SurvivorSelection`, not `sl.algorithm.GA` itself.

## SurvivorSelection's role

`sl.survivor_selection.SurvivorSelection` requires only one method, `select(pool, n_survivors, rng=None, *, first_child=None, comparator) -> np.ndarray`, to be implemented.
As with [sl.parent_selection.ParentSelection](parent_selection.md), `comparator` is a trailing, keyword-only, required argument the selection borrows, and `rng` defaults to the generator the run bound to the selection.
`pool` is a combined `Population` built by `sl.algorithm.Algorithm` — for example, the parent and offspring populations together — and it returns the indices of the `n_survivors` individuals that survive from it.
`first_child` is the row index in `pool` where the offspring begin, so a selection can tell offspring from parents without inferring the boundary. `sl.algorithm.GA` places parents first and passes the number of parent rows; the parameter has a default of `None` so a selection written without it keeps working and receives no value.

Whether it's a $(\mu+\lambda)$ scheme (selecting from a pool of parents and offspring combined) or a $(\mu,\lambda)$ scheme (selecting from a pool of offspring only) is determined by how `sl.algorithm.Algorithm` builds `pool` — that is, what it includes.
`sl.survivor_selection.SurvivorSelection`'s interface itself doesn't distinguish between the two schemes.

## Built-in SurvivorSelections

| Class | Parameters | Characteristics |
|---|---|---|
| `sl.survivor_selection.Truncation` | `randomize_ties=False` | Truncation selection: ranks via `comparator.rank_population(pool)` and takes the top `n_survivors` |
| `sl.survivor_selection.RVEA` | `reference_points`, `alpha=2.0` | Reference-vector-guided selection using angle-penalized distance {cite}`cheng2016rvea` |

Setting `randomize_ties=True` shuffles individuals tied at the truncation boundary (where `compare_population` returns `0`) before truncating.
With the default `False`, it's a deterministic truncation that uses the order returned by `rank_population` as-is.
Because this tie-breaking consumes `rng`, note that using `randomize_ties=True` also affects the random state at checkpoint resumption.

`sl.survivor_selection.Truncation` is `@register()`ed, under the registry name `survivor_selection.Truncation`.
`sl.survivor_selection.RVEA` is registered as `survivor_selection.RVEA`.

`sl.survivor_selection.RVEA` translates each objective row by the per-objective minimum after applying the comparator's direction, associates it with the reference direction of smallest acute angle, and ranks candidates by the angle-penalized distance `(1 + M * r^alpha * theta / gamma) * ||f'||`, where `gamma` is the smallest angle between that reference direction and any other configured reference direction and `r` is `self.progress.ratio`.
Reference vectors are fixed: the reference-vector adaptation in Section III-D of Cheng et al. is not included, and a transform on the objectives does not change the selection input.
When objective scales differ, multiply `reference_points` by the objective ranges so the angles and penalties are measured on comparable scales.
For each non-empty niche, constraint handling follows Algorithm 5 of Cheng et al.: if the niche has at least one feasible candidate (`cv <= 0`), it selects the feasible candidate with the smallest APD; otherwise all candidates in that niche are infeasible and it selects the candidate with the smallest constraint violation `cv`. A reference niche containing only infeasible solutions therefore still retains one infeasible solution (the least-violating one), even when feasible solutions are discarded from other niches.
When `n_survivors` differs from the number of non-empty niches, trimming and filling keep feasible candidates by smallest APD ahead of infeasible candidates by smallest `cv`, as documented on the class.
The progress ratio `r` is `self.progress.ratio`, the evaluated-FE fraction `fe / max_fe` clipped to `[0, 1]`, not the paper's generation ratio `t / t_max`.
A bound run using `RVEA` requires a known `max_fe` (from a termination such as `sl.max_fe(...)` or the problem's hard bound); otherwise preparation refuses with `ConfigurationError`.
The `1.0` fallback applies only to an unbound direct call or a `standalone` block without `max_fe`.
Selection is deterministic and ignores `rng` and `first_child`; objective values must be finite and match the reference-point dimension, reference points must be finite 2-D arrays with nonnegative coordinates, positive row norms, and distinct directions, and `alpha` must be a finite positive number also on later assignment.

```python
import numpy as np
import saealib as sl

def two_objective(x):
    values = np.asarray(x, dtype=float)
    return np.array([float(np.sum(values**2)), float(np.sum((values - 1.0) ** 2))])

problem = sl.Problem(
    two_objective,
    dim=2,
    n_obj=2,
    direction=np.array([-1.0, -1.0]),
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
)
reference_points = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
optimizer = sl.Optimizer(
    problem,
    strategy=sl.strategy.Direct(
        algorithm=sl.algorithm.GA(
            crossover=sl.crossover.SBX(prob=0.9, eta=10.0),
            mutation=sl.mutation.Polynomial(prob_var=0.5, eta=10.0),
            parent_selection=sl.parent_selection.Random(),
            survivor_selection=sl.survivor_selection.RVEA(
                reference_points=reference_points
            ),
            population_size=4,
        )
    ),
    initializer=sl.initializer.LHS(4, 4),
    termination=sl.max_fe(16),
)
```

When objective scales differ, multiply the reference points by the objective ranges:

```python
import numpy as np
import saealib as sl

base_reference_points = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
scaled_reference_points = base_reference_points * np.array([1.0, 100.0])

def scaled_objectives(x):
    values = np.asarray(x, dtype=float)
    return np.array([
        float(np.sum(values**2)),
        100.0 * float(np.sum((values - 1.0) ** 2)),
    ])

scaled_problem = sl.Problem(
    scaled_objectives,
    dim=2,
    n_obj=2,
    direction=np.array([-1.0, -1.0]),
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
)
scaled_optimizer = sl.Optimizer(
    scaled_problem,
    strategy=sl.strategy.Direct(
        algorithm=sl.algorithm.GA(
            crossover=sl.crossover.SBX(prob=0.9, eta=10.0),
            mutation=sl.mutation.Polynomial(prob_var=0.5, eta=10.0),
            parent_selection=sl.parent_selection.Random(),
            survivor_selection=sl.survivor_selection.RVEA(
                reference_points=scaled_reference_points
            ),
            population_size=4,
        )
    ),
    initializer=sl.initializer.LHS(4, 4),
    termination=sl.max_fe(16),
)
```

## Implementing a custom SurvivorSelection

If you need a custom generational-replacement scheme, subclass `sl.survivor_selection.SurvivorSelection` and implement only `select()`.
The following example is a survivor selection that always keeps the single best individual, choosing the rest at random.

```python
import numpy as np
import saealib as sl


class ElitistSurvivorSelection(sl.survivor_selection.SurvivorSelection):
    """Always keeps the single best individual, choosing the rest at random."""

    def select(
        self,
        pool,
        n_survivors,
        rng: np.random.Generator | None = None,
        *,
        first_child: int | None = None,
        comparator: sl.comparator.Comparator,
    ):
        del first_child
        rng = self.rng if rng is None else rng
        sorted_idx = comparator.rank_population(pool)
        best = sorted_idx[:1]
        rest_pool = sorted_idx[1:]
        rest = rng.choice(rest_pool, size=n_survivors - 1, replace=False)
        return np.concatenate([best, rest])
```

`pool` is freshly assembled by `sl.algorithm.Algorithm` on every call, so a custom `select()` should rank it via `rank_population`, not `sort_population` directly — see [sl.comparator.Comparator](../problem_and_ranking/comparators.md) for why.
Schemes that don't assume a ranking at all, such as tournament-style survivor selection or age-based replacement, can also be implemented within the same `select()` signature.

## Related components

- [sl.algorithm.Algorithm](algorithm.md): How `sl.algorithm.GA.tell()` builds `pool` and calls `sl.survivor_selection.SurvivorSelection`
- [sl.comparator.Comparator](../problem_and_ranking/comparators.md): Ranking individuals via `rank_population`/`compare_population`

## References

- {py:class}`sl.survivor_selection.SurvivorSelection`
- {py:class}`saealib.survivor_selection.Truncation`
- {py:class}`saealib.survivor_selection.RVEA`
