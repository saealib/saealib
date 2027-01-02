---
primary_layer: layer2
related_layers: [layer3]
page_type: concept
---

# Initializer

At the start of a run, `Optimizer` delegates the proposal of the initial candidate rows to `sl.initializer.Initializer`.
To change the sampling method, pass a different Initializer to `Optimizer(problem, initializer=...)`.

## Initializer's role

The implementation boundary for `sl.initializer.Initializer` is:

```python
initial_candidates(
    population,
    archive,
    *,
    limit,
) -> Population
```

The initializer returns candidate rows only. It does not evaluate them or count evaluations: the runtime repairs and evaluates the rows that do not carry objective values in one plan for step 0, then ranks the archive through the resolved comparator and keeps the head of that order as the initial population.
`limit` is the number of rows the step may add to the hard evaluation budget, or `None` when there is no hard budget; built-in initializers draw at most `min(n_init_archive, limit)` candidates.
With `sl.evaluation_planner.Repeated(k)` as the strategy's planner, every initial candidate is evaluated `k` times as well: `limit` is the budget divided by `k`, and a hard budget below `k * n_init_population` is refused before the run starts.

Components read the step counters of step 0 as `self.progress`.

## Built-in Initializers

| Class | Sampling method |
|---|---|
| `sl.initializer.Genome` | Samples {term}`Genomes <genome>` with `Problem.space.sample()` and validates them |
| `sl.initializer.LHS` | `scipy.stats.qmc.LatinHypercube` samples in vector `x` form |
| `sl.initializer.Random` | `rng.uniform` samples in vector `x` form |
| `sl.initializer.Sobol` | `scipy.stats.qmc.Sobol(scramble=True)` samples in vector `x` form |

All four share the constructor `(n_init_archive, n_init_population, seed=None)`.
The three vector initializers sample between the bounds and need finite bounds: a variable without a finite lower or upper bound raises `ValidationError` before the first evaluation. `sl.initializer.Genome` needs finite bounds only when the space's `sample()` draws between the bounds. Use finite bounds or an initializer of your own that does not sample between the bounds.
The vector initializers write candidates into the population's `x` column; `sl.initializer.Genome` writes `genome` through the problem's `SearchSpace`.
The runtime applies the archive and population sizes after ranking, using `n_init_population` to keep the top candidates.
Rounding can turn several candidates of a small discrete space into the same row. The archive stores that row once, and the evaluated duplicates fill the initial population up to `n_init_population`.
`n_init_archive` and `n_init_population` count only the initialization step. Later generations follow the algorithm's own runtime `population_size` (for `sl.algorithm.GA`, an optional positive integer that can be changed with `SetParameter` or `sl.controller.ParameterSchedule`), so the initial row count and the runtime size can differ.

## How the runtime treats initial rows

A row without objective values is repaired before it is evaluated: the parts of `Optimizer(repair=...)` run once, then the row is clipped to the bounds and integer and categorical variables are rounded.
`InitialEvaluationStartEvent.candidates_x` holds the repaired values. Genomes that are not vectors are left unchanged.

A row that already carries `f` is stored as it is, without an evaluation. The runtime checks these rows first, whether `initial_candidates()` returns them or writes them into `archive`. Rows written into `archive` join the initial population only if `initial_candidates()` returns at least one row.

| Stored row | Result |
|---|---|
| Outside the bounds | Kept in the archive with `in_bounds` set to `False`, and one `RuntimeWarning` gives the number of such rows |
| An integer variable holds a fraction, a categorical variable holds an unknown code, or a value is NaN or infinite | `ValidationError` before any evaluation |
| No `g`, or a NaN in `g`, on a constrained problem | `ValidationError` before any evaluation |
| All rows outside the bounds and no row left to evaluate | `ValidationError`; add candidates without `f`, or widen the bounds. With `n_init_population=0` the run starts from these rows without an error |

### The `in_bounds` column

The runtime computes the boolean column `in_bounds` for every row that enters the main archive. Components can read it but cannot declare it. The runtime recomputes the column after every call to the strategy or the initializer, so a value a component writes into it has no effect.
Surrogates train on all rows of the archive. A row with `in_bounds` equal to `False` never enters the initial population or the Pareto archive, and `Result`, the history's `best_f`, and the incumbent of the built-in acquisition functions skip it.
Rows returned by `ask()` are repaired and clipped by the runtime before evaluation, so normally no row outside the bounds enters from an algorithm proposal; a row outside the bounds that enters later through migration or a custom strategy is marked the same way and reported once per run.
An acquisition function or training set of your own that looks for the best row must filter with `archive.get_array("in_bounds")`.

## Implementing a custom Initializer

To add a custom sampling scheme, subclass `sl.initializer.Initializer` and implement `initial_candidates()`.
Return a `Population` with the same schema as the argument `population`, for example with `population.empty_like(capacity=...)` and `extend({"x": rows})`.
A subclass that defines only the removed 0.1.0 `initialize(provider, problem)` hook, including a subclass of a bundled initializer, raises `NotImplementedError` naming `initial_candidates(population, archive, *, limit)` when the run requests initial candidates.
An `initialize()` helper with other parameters does not replace the inherited `initial_candidates()`, and a subclass that implements `initial_candidates()` uses that implementation, even when it also defines the removed hook.

```python
import numpy as np
import saealib as sl


class StoredSolutions(sl.initializer.Initializer):
    """Start a run from stored decision vectors."""

    def __init__(self, x: np.ndarray) -> None:
        self.x = np.array(x, dtype=np.float64, copy=True)

    def initial_candidates(self, population, archive, *, limit):
        rows = self.x if limit is None else self.x[:limit]
        candidates = population.empty_like(capacity=len(rows))
        candidates.extend({"x": rows})
        return candidates
```

To reuse solutions that were evaluated before, pass their objective values as `f`. For a constrained problem, pass the raw constraint values as `g` too:

```python
import numpy as np
import saealib as sl


class EvaluatedSolutions(sl.initializer.Initializer):
    """Start a run from solutions with known values."""

    def __init__(self, x: np.ndarray, f: np.ndarray) -> None:
        self.x = np.array(x, dtype=np.float64)
        self.f = np.array(f, dtype=np.float64).reshape(len(self.x), -1)

    def initial_candidates(self, population, archive, *, limit):
        columns = {"x": self.x, "f": self.f}
        if self.problem.n_constraints:
            evaluate = self.problem.evaluate_constraints
            columns["g"] = np.array([evaluate(row) for row in self.x])
        candidates = population.empty_like(capacity=len(self.x))
        candidates.extend(columns)
        return candidates
```

To mix stored and new rows, set `f` to NaN in the rows that are still to be evaluated.
The missing `g` is recognized in a `Population` made with `population.empty_like()`. In a `Population` whose own schema gives `g` another default, such as `0`, a missing value looks like a real one and is not reported.

The start and end of the initial evaluation can be observed through `CallbackManager` with `InitialEvaluationStartEvent` and `InitialEvaluationEndEvent`.
Keep the candidate ID and Genome through the initial proposal instead of converting a non-vector Genome to an `x` array.

Select the initializer with the `Optimizer` constructor:

```python
import saealib as sl

problem = sl.Problem(
    lambda x: float(sum(v * v for v in x)),
    dim=2,
    n_obj=1,
    direction=[-1.0],
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
)
optimizer = sl.Optimizer(
    problem,
    initializer=sl.initializer.LHS(8, 4),
    termination=sl.max_fe(16),
)
```

## Related components

- [OptimizationState](../observation_and_state/optimization_state.md): The state the run publishes after each step
- [Population](../observation_and_state/population.md): The `Population`/`Archive`/`ParetoArchive` {term}`collections <collection>`
- [sl.evaluator.Evaluator](evaluation.md): Evaluates the initial candidates
- [CallbackManager](../observation_and_state/callbacks.md): Observing `InitialEvaluationStartEvent`/`InitialEvaluationEndEvent`
- [sl.comparator.Comparator](../problem_and_ranking/comparators.md): Ranks the initial archive

## References

- {py:class}`sl.initializer.Initializer`
- {py:class}`saealib.initializer.Genome`
- {py:class}`saealib.initializer.LHS`
- {py:class}`saealib.initializer.Random`
- {py:class}`saealib.initializer.Sobol`
