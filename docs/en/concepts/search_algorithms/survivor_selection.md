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

`sl.algorithm.GA` calls survivor selection on every combined parent/offspring pool and passes `first_child` equal to the number of parent rows. `sl.algorithm.DE`, `sl.algorithm.EnsembleDE`, and `sl.algorithm.GDE3` first apply their replacement policy and call survivor selection only when the replacement pool has more rows than the target size; they pass `first_child=None` because the pool can be parents with extra children appended, not a fixed parents-then-children layout. A custom selection shared between GA and DE should not rely on `first_child` being non-`None` or on a particular row ordering when `first_child=None`.

## Built-in SurvivorSelections

| Class | Parameters | Characteristics |
|---|---|---|
| `sl.survivor_selection.Truncation` | `randomize_ties=False` | Truncation selection: ranks via `comparator.rank_population(pool)` and takes the top `n_survivors` |

Setting `randomize_ties=True` shuffles individuals tied at the truncation boundary (where `compare_population` returns `0`) before truncating.
With the default `False`, it's a deterministic truncation that uses the order returned by `rank_population` as-is.
Because this tie-breaking consumes `rng`, note that using `randomize_ties=True` also affects the random state at checkpoint resumption.

`sl.survivor_selection.Truncation` is `@register()`ed, under the registry name `survivor_selection.Truncation`.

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

- [sl.algorithm.Algorithm](algorithm.md): How `sl.algorithm.GA.tell()` and `sl.algorithm.DE.tell()` build `pool` and call `sl.survivor_selection.SurvivorSelection`
- [Differential Evolution](../../algorithms/differential_evolution.md): Overflow-only survivor selection and target sizing in DE, EnsembleDE, and GDE3
- [sl.comparator.Comparator](../problem_and_ranking/comparators.md): Ranking individuals via `rank_population`/`compare_population`

## References

- {py:class}`sl.survivor_selection.SurvivorSelection`
- {py:class}`saealib.survivor_selection.Truncation`
