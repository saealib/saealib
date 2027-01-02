---
primary_layer: layer2
related_layers: [layer3]
page_type: concept
---

# Decomposition

`sl.comparator.Decomposition` delegates aggregating multiple objectives into a single scalar value to `sl.decomposition.Decomposition`, a swappable component.
Approaches like MOEA/D {cite}`zhang2007moead`, which guide the search using a per-subproblem weight vector, are realized by combining `sl.decomposition.Decomposition` with `sl.comparator.Decomposition`.

## Decomposition's role

`sl.decomposition.Decomposition` requires only one method, `aggregate(f, weights, ideal_point) -> np.ndarray`, to be implemented.
`f` is a matrix of objective values with shape `(N, n_obj)`, `weights` is a non-negative weight vector with shape `(n_obj,)`, and `ideal_point` is the ideal point with shape `(n_obj,)`; it returns a scalar score with shape `(N,)`.
Scores are unified under the convention that lower is better.

`f` is passed already in a minimization frame, with the caller's `sl.comparator.Decomposition` having already applied the `direction` conversion.
When implementing a custom `sl.decomposition.Decomposition`, you don't need to apply the `direction` conversion again inside `aggregate`.

## Built-in Decompositions

All of these are based on the MOEA/D paper {cite}`zhang2007moead`.

| Class | Parameters | Characteristics |
|---|---|---|
| `sl.decomposition.WeightedSum` | None | Linear weighted sum, `score = f @ weights`. Simplest, but cannot reach parts of a non-convex front |
| `sl.decomposition.Tchebycheff` | None | Chebyshev distance, `score = max_j(w_j * \|f_ij - z_j*\|)`. Can also reach non-convex fronts |
| `sl.decomposition.PBI` | `theta=5.0` | `d1 + theta * d2` (projection distance along the weight-vector direction + penalty for orthogonal distance) |

`sl.decomposition.Tchebycheff` internally substitutes `1e-6` for weights that are exactly zero, since using zero directly would degenerate ({cite}`zhang2007moead` Appendix A's convention).

`sl.decomposition.PBI`'s `theta` controls the trade-off between convergence (the projection distance `d1` along the weight-vector direction) and diversity (the penalty on the orthogonal distance `d2`).
A larger value applies a stronger penalty to solutions that deviate from the weight vector's direction.
`theta=5.0` is the default in {cite}`zhang2007moead`.

## Comparator

`sl.comparator.Decomposition` is the comparator; `sl.decomposition.Decomposition` is the scalarization component it ranks with.

`sl.comparator.Decomposition(decomposition, weights, ideal_point=None, *, eps_obj=1e-6, constraint_rule=None)` implements MOEA/D-style ranking as a subclass of [sl.comparator.Comparator](comparators.md); the constraint rule handles feasibility tiers.

The ordering rule prioritizes feasibility (feasibility-first {cite}`deb2000feasibility`), then sorts by ascending aggregated score.

If `ideal_point` is omitted (`None`), `sort_population` dynamically computes the ideal point from the population's feasible individuals.
`compare`, which compares only two points, on the other hand, uses the minimum of those two points' objective values as a local approximation of the ideal point.
These two computation methods may not fully agree.
`sort_population` caches scores on the population under the full comparator criterion, including `direction`, `weights`, `eps_obj`, the decomposition object, `ideal_point`, and the constraint rule criterion; changing any of these on an unchanged population recomputes the order, and comparators with different criteria do not share entries.

A custom `sl.decomposition.Decomposition` is keyed by object identity: changing an array or other attribute inside the same decomposition in place, or assigning a new array to one of its attributes, is not noticed and the cached order is reused. Replace the decomposition with another object, for example with `SetParameter("comparator", "decomposition", new_decomposition)`, to recompute. The comparator's own `weights` and `ideal_point` arrays are keyed by value: changing either in place or assigning a new `weights` array is noticed, and `SetParameter("comparator", "weights", ...)` and `SetParameter("comparator", "ideal_point", ...)` update them; `ideal_point` has no direct setter.

`weights` carries only non-negative magnitude, with the sign (minimize/maximize) expressed by `direction` — a role split corresponding to the `direction`/`weight` role split described in [Problem](problem.md).

## Implementing a custom Decomposition

If you need a custom scalarization function, subclass `sl.decomposition.Decomposition` and implement only `aggregate()`.
The following example is a simple implementation that aggregates via a weighted product (assuming all objectives are positive).

```python
import numpy as np
import saealib as sl


class WeightedProductDecomposition(sl.decomposition.Decomposition):
    """Aggregation via weighted product (a simple example assuming all objectives are positive)."""

    def aggregate(self, f, weights, ideal_point):
        f = np.asarray(f, dtype=float)
        w = np.asarray(weights, dtype=float)
        return np.prod(np.abs(f - ideal_point + 1e-6) ** w, axis=1)
```

Since `f` is passed already converted to a minimization frame, this implementation doesn't need to be aware of `direction`.

## Related components

- [sl.comparator.Comparator](comparators.md): The base class `sl.comparator.Decomposition` inherits from
- [Problem](problem.md): The `direction`/`weights` role split

## References

- {py:class}`sl.decomposition.Decomposition`
- {py:class}`saealib.decomposition.WeightedSum`
- {py:class}`saealib.decomposition.Tchebycheff`
- {py:class}`saealib.decomposition.PBI`
- {py:class}`sl.comparator.Decomposition`
