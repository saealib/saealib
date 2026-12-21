---
primary_layer: layer2
related_layers: [layer3]
page_type: concept
---

# Initializer

At the start of a run, `Optimizer` delegates the proposal of the initial candidate rows to `Initializer`.
To change the sampling method, pass a different Initializer to `Optimizer(problem, initializer=...)`.

## Initializer's role

The implementation boundary for `Initializer` is:

```python
initial_candidates(
    population,
    archive,
    *,
    progress,
    limit,
) -> Population
```

The initializer returns candidate rows only. It does not evaluate them or count evaluations: the runtime evaluates the rows that do not carry objective values in one plan for step 0, then ranks the archive through the resolved comparator and keeps the head of that order as the initial population.
`limit` is the number of rows the step may add to the hard evaluation budget, or `None` when there is no hard budget; built-in initializers draw at most `min(n_init_archive, limit)` candidates.

`progress` gives the step counters of step 0 as a `Progress` object.

## Built-in Initializers

| Class | Sampling method |
|---|---|
| `GenomeInitializer` | Samples Genomes with `Problem.space.sample()` and validates them |
| `LHSInitializer` | `scipy.stats.qmc.LatinHypercube` samples in vector `x` form |
| `RandomInitializer` | `rng.uniform` samples in vector `x` form |
| `SobolInitializer` | `scipy.stats.qmc.Sobol(scramble=True)` samples in vector `x` form |

All four share the constructor `(n_init_archive, n_init_population, seed=None)`.
The vector initializers write candidates into the population's `x` column; `GenomeInitializer` writes `genome` through the problem's `SearchSpace`.
The runtime applies the archive and population sizes after ranking, using `n_init_population` to keep the top candidates.

## Implementing a custom Initializer

To add a custom sampling scheme, subclass `Initializer` and implement `initial_candidates()`.
Return a `Population` with the same schema as the argument `population`, for example with `population.empty_like(capacity=...)` and `extend({"x": rows})`.

```python
import numpy as np
from saealib import Initializer


class StoredSolutions(Initializer):
    """Start a run from stored decision vectors."""

    def __init__(self, x: np.ndarray) -> None:
        self.x = np.array(x, dtype=np.float64, copy=True)

    def initial_candidates(self, population, archive, *, progress, limit):
        rows = self.x if limit is None else self.x[:limit]
        candidates = population.empty_like(capacity=len(rows))
        candidates.extend({"x": rows})
        return candidates
```

Because returned rows are evaluated by the runtime, a candidate may already carry objective values when it must not be evaluated again; in that case the runtime records it in the archive without charging an evaluation.

The start and end of the initial evaluation can be observed through `CallbackManager` with `InitialEvaluationStartEvent` and `InitialEvaluationEndEvent`.
Keep the candidate ID and Genome through the initial proposal instead of converting a non-vector Genome to an `x` array.

Select the initializer with the `Optimizer` constructor:

```python
from saealib import LHSInitializer, Optimizer, Problem, max_fe

problem = Problem(
    lambda x: float(sum(v * v for v in x)),
    dim=2,
    n_obj=1,
    direction=[-1.0],
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
)
optimizer = Optimizer(
    problem,
    initializer=LHSInitializer(8, 4),
    termination=max_fe(16),
)
```

## Related components

- [OptimizationState](../observation_and_state/optimization_state.md): The state the run publishes after each step
- [Population](../observation_and_state/population.md): The `Population`/`Archive`/`ParetoArchive` collections
- [Evaluator](evaluation.md): Evaluates the initial candidates
- [CallbackManager](../observation_and_state/callbacks.md): Observing `InitialEvaluationStartEvent`/`InitialEvaluationEndEvent`
- [Comparator](../problem_and_ranking/comparators.md): Ranks the initial archive

## References

- {py:class}`saealib.Initializer`
- {py:class}`saealib.GenomeInitializer`
- {py:class}`saealib.LHSInitializer`
- {py:class}`saealib.RandomInitializer`
- {py:class}`saealib.SobolInitializer`
