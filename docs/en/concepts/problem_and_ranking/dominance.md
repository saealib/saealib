---
primary_layer: layer2
related_layers: [layer3]
page_type: concept
---

# Dominator

Comparators in the [sl.comparator.ParetoComparator](comparators.md) family (`sl.comparator.NSGA2`/`sl.comparator.Hypervolume`/`sl.comparator.NSGA3`/`sl.comparator.RNSGA2`/`sl.comparator.EpsilonDominance`) delegate the definition of the dominance relation itself to `sl.comparator.dominator.Dominator`, a swappable component.
When you want to use a preference relation other than Pareto dominance, you only need to swap out the `dominator` argument, not the Comparator itself.

## Dominator's role

`sl.comparator.dominator.Dominator` requires two methods, `dominance_matrix(f, direction=None)` and `dominates_many(fa, f_matrix, direction=None)`, to be implemented.
`f` is a matrix of objective values with shape `(n, n_obj)`; `dominance_matrix` returns a boolean matrix of shape `(n, n)` where `D[i, j]` indicates "does row `i` dominate row `j`."
`dominates_many` compares one objective vector `fa` with each row of `f_matrix` and returns `(fa_dominates, dominates_fa)`, each a boolean array of shape `(n,)`.
`f`, `fa`, and `f_matrix` are assumed to contain no NaN; the caller is responsible for guaranteeing this.

There's also `dominates(fa, fb, direction=None) -> bool`, which compares just two points.
It is a default implementation derived from `dominates_many`: it calls `dominates_many(fa, fb[None, :], direction)` and returns its first result.
If `fa` contains NaN, it always returns `False` (does not dominate), while NaN on the `fb` side is replaced with `+inf` and treated as an individual that "is always dominated" — an asymmetric treatment.

## Built-in Dominators

| Class | Parameters | Characteristics |
|---|---|---|
| `sl.comparator.dominator.Pareto` | None | Standard Pareto dominance. Considered dominance when at or below on every objective, and strictly less on at least one objective (default) |
| `sl.comparator.dominator.Epsilon` | `eps, mode="additive"` | Quantizes into ε-boxes and then delegates internally to `sl.comparator.dominator.Pareto` |

`sl.comparator.dominator.Epsilon` implements the ε-dominance of {cite}`laumanns2002epsilon`.
There are two quantization modes.

- **additive** (default): Computes each objective's box index as `floor(f_i / eps_i)`
- **multiplicative**: Computes it as `floor(log(f_i) / log(1 + eps_i))`. Assumes all objective values are positive; raises `ValueError` otherwise

`eps` is specified as a scalar or an array of shape `(n_obj,)`, and every element must be positive (otherwise `ValueError` at construction time).

[sl.comparator.EpsilonDominance](comparators.md) is a thin wrapper that simply passes `sl.comparator.dominator.Epsilon(eps, mode)` to `sl.comparator.ParetoComparator`'s `dominator` argument.

```{note}
For new code, use `sl.comparator.dominator.Pareto().dominates(...)`/`sl.comparator.dominator.Pareto().dominance_matrix(...)` directly.
```

## Implementing a custom Dominator

If you need a custom dominance relation, subclass `sl.comparator.dominator.Dominator` and implement both `dominance_matrix()` and `dominates_many()`.
The following example applies a scaling factor to each objective before applying Pareto dominance.

```python
import numpy as np
import saealib as sl


class WeightedDominator(sl.comparator.dominator.Dominator):
    """Applies a scaling factor to each objective, then applies standard Pareto dominance."""

    def __init__(self, scale):
        self.scale = np.asarray(scale, dtype=float)
        self._pareto = sl.comparator.dominator.Pareto()

    def dominance_matrix(self, f, direction=None):
        return self._pareto.dominance_matrix(
            np.asarray(f, dtype=float) * self.scale, direction
        )

    def dominates_many(self, fa, f_matrix, direction=None):
        return self._pareto.dominates_many(
            np.asarray(fa, dtype=float) * self.scale,
            np.asarray(f_matrix, dtype=float) * self.scale,
            direction,
        )
```

As with `sl.comparator.dominator.Epsilon`, delegating to the existing `sl.comparator.dominator.Pareto` on the converted values means you don't have to write the objective-value comparison logic yourself.

## Related components

- [sl.comparator.Comparator](comparators.md): Injects a `sl.comparator.dominator.Dominator` via the `sl.comparator.ParetoComparator` family's `dominator` argument
- [NonDominatedSorter](nondominated_sorting.md): The paired swap point that controls how individuals are sorted into fronts, alongside `sl.comparator.dominator.Dominator`
- [Population](../observation_and_state/population.md): `ParetoArchive` uses `sl.comparator.dominator.Dominator` to determine non-dominated solutions

## References

- {py:class}`sl.comparator.dominator.Dominator`
- {py:class}`saealib.comparator.dominator.Pareto`
- {py:class}`saealib.comparator.dominator.Epsilon`
