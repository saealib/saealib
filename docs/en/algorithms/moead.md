---
primary_layer: layer2
related_layers: []
page_type: concept
---

# MOEA/D (Multi-Objective Evolutionary Algorithm Based on Decomposition)

MOEA/D decomposes a multi-objective problem into a fixed number of scalar optimization subproblems, each defined by a weight vector, and evolves one approximate solution per subproblem while sharing information with neighbouring subproblems.
This page shows how `sl.algorithm.MOEAD` assembles the framework with its weight table, decomposition, variation component, and runtime lifecycle.

## Overview

A multi-objective problem asks for a set of trade-off solutions rather than one optimum.
MOEA/D {cite}`zhang2007moead` turns that task into $N$ scalar optimization subproblems.
Each subproblem $i$ carries a non-negative weight vector $\lambda^i = (\lambda^i_1, \ldots, \lambda^i_m)$ and a scalarization function that maps an objective vector $f(x)$ to a single score.
The three built-in decompositions are the weighted sum $g^{ws}(x \mid \lambda) = \sum_j \lambda_j f_j(x)$, the Tchebycheff function $g^{te}(x \mid \lambda, z^*) = \max_j \{\lambda_j |f_j(x) - z^*_j|\}$, and the penalty-based boundary intersection (PBI) score $d_1 + \theta d_2$.

The subproblems are linked through a neighbourhood $B(i)$: the $T$ subproblems whose weight vectors are closest to $\lambda^i$ by Euclidean distance, including $i$ itself.
A subproblem generates children from parents in its neighbourhood, and an improved child can replace the incumbent solutions of nearby subproblems.
The shared reference point is the **ideal point** $z$, the best value seen so far in each objective.
MOEA/D's diversity comes from the fixed spread of weight vectors and the neighbourhood restriction rather than from dominance-rank diversity maintenance.

## Pseudocode

```{prf:algorithm} MOEA/D
:label: alg-moead

**Inputs** objective functions, weight table $\lambda^1, \ldots, \lambda^N$, neighbourhood size $T$, initial population $x^1, \ldots, x^N$
**Output** the current incumbent solution for each subproblem and the cumulative non-dominated archive

1. Build the subproblem weight table and, for each subproblem $i$, its neighbourhood $B(i)$ of the $T$ closest weight vectors; initialize the population $x^1, \ldots, x^N$ and track the ideal point $z$ from finite feasible rows
2. For each subproblem $i$, select a parent pool (its neighbourhood $B(i)$ with probability `neighbor_mating_prob`, otherwise every subproblem), draw two distinct parents from the pool, and generate one child $y$ with the configured variation component
3. Convert objectives to the minimization frame $-f \cdot \text{direction}$ and update the ideal point with finite rows; on constrained problems only feasible rows contribute and the ideal point stays unset until the first feasible row appears
4. For each child, scan its neighbourhood (or a randomized order of all subproblems when it mated globally) and replace incumbent solutions when the child is better under the feasibility-first rule, up to `max_replaced` replacements per child (unlimited when `max_replaced=None`); ties replace the incumbent
5. Update the subproblem-to-solution mapping and the runtime archives, which keep the cumulative non-dominated history
6. Stop when the termination condition is met; otherwise return to step 2
```

## Flowchart

```{mermaid}
flowchart TD
    INIT["Initializer and MOEAD construction<br/>weights, neighbourhoods B(i),<br/>initial population, ideal point tracking"] --> GEN
    subgraph GEN["One generation (Runtime.step with Direct)"]
        direction TB
        ASK["MOEAD.ask()<br/>neighbor_mating_prob selects local or global pool →<br/>Variation.make draws two distinct parents →<br/>one child per subproblem"] --> EVAL["True evaluation<br/>(or configured feedback strategy)"]
        EVAL --> TELL["MOEAD.tell()<br/>minimization frame -f * direction →<br/>update ideal from finite feasible rows →<br/>feasibility-first replacement with max_replaced cap →<br/>update subproblem-to-solution map"]
    end
    GEN --> TERM{"Termination condition<br/>reached?"}
    TERM -- "Not yet" --> GEN
    TERM -- "Reached" --> RESULT(["Unique surviving rows in result.population<br/>and cumulative result.pareto_archive"])
```

## Configuration in saealib

| Role | saealib implementation | Corresponding step |
|---|---|---|
| Weight table and neighbourhood | `weights` passed to `sl.algorithm.MOEAD`; `n_neighbors` sets $T$; squared Euclidean distances with self-priority build $B(i)$; floating-point rounding can affect exact-distance ties | Setup: weight table and neighbourhood |
| Initialization | `sl.initializer.LHS(n_init_archive=n_weights, n_init_population=n_weights)` (one initial row per weight) | Setup: initial population and ideal point |
| Search algorithm | `sl.algorithm.MOEAD` (`ask()` builds one child per selected subproblem — all subproblems when `batch_size=None`, or `batch_size` subproblems per random sweep — and `tell()` updates the ideal point, subproblem mapping, and replacements) | Ask, evaluation, and tell |
| Variation | `sl.algorithm.moead.GeneticVariation(crossover, mutation)` or `sl.algorithm.moead.DifferentialVariation(mutation=None, *, F=0.5, CR=1.0)` | Ask: child generation |
| Decomposition | `sl.decomposition.Tchebycheff()` (default), `sl.decomposition.WeightedSum()`, or `sl.decomposition.PBI(theta=5.0)` | Tell: ideal update and replacement |
| Evaluation strategy | `sl.strategy.Direct(algorithm=algorithm)`; surrogate strategies such as `sl.strategy.IndividualBased` and `sl.strategy.PreSelection` also pass partial feedback to `tell()` | Ask and evaluation |

The original MOEA/D recipe uses genetic variation with no replacement cap:

```python
import numpy as np
import saealib as sl


def build_optimizer():
    problem = sl.benchmarks.zdt1(n_var=4)
    n_weights = 12
    weights = np.column_stack(
        [np.linspace(0.0, 1.0, n_weights), np.linspace(1.0, 0.0, n_weights)]
    )
    variation = sl.algorithm.moead.GeneticVariation(
        sl.crossover.SBX(prob=0.9, eta=15.0),
        sl.mutation.Polynomial(eta=20.0, prob_var=0.3),
    )
    algorithm = sl.algorithm.MOEAD(
        weights,
        variation,
        decomposition=sl.decomposition.Tchebycheff(),
        n_neighbors=min(20, n_weights),
        neighbor_mating_prob=1.0,
        max_replaced=None,
    )
    return sl.Optimizer(
        problem,
        strategy=sl.strategy.Direct(algorithm=algorithm),
        initializer=sl.initializer.LHS(
            n_init_archive=n_weights, n_init_population=n_weights
        ),
        termination=sl.max_fe(240),
    )


if __name__ == "__main__":
    with build_optimizer().create_runtime(seed=0) as runtime:
        runtime.run()
        result = runtime.result()
    _, pareto_f = result.front()
    print(result.fe, len(pareto_f))
```

The differential recipe commonly called MOEA/D-DE uses `DifferentialVariation` with `n_neighbors=20`, `neighbor_mating_prob=0.9`, and `max_replaced=2`:

```python
import numpy as np
import saealib as sl


def build_differential_optimizer():
    problem = sl.benchmarks.zdt1(n_var=4)
    n_weights = 20
    weights = np.column_stack(
        [np.linspace(0.0, 1.0, n_weights), np.linspace(1.0, 0.0, n_weights)]
    )
    variation = sl.algorithm.moead.DifferentialVariation(
        sl.mutation.Polynomial(eta=20.0, prob_var=0.3),
        F=0.5,
        CR=1.0,
    )
    algorithm = sl.algorithm.MOEAD(
        weights,
        variation,
        decomposition=sl.decomposition.Tchebycheff(),
        n_neighbors=20,
        neighbor_mating_prob=0.9,
        max_replaced=2,
    )
    return sl.Optimizer(
        problem,
        strategy=sl.strategy.Direct(algorithm=algorithm),
        initializer=sl.initializer.LHS(
            n_init_archive=n_weights, n_init_population=n_weights
        ),
        termination=sl.max_fe(120),
    )
```

### Generating weight vectors

For two objectives, a uniform spread is a linear interpolation between the two axis directions.
For more objectives, the simplex lattice uses every vector whose entries are multiples of $1/H$ summing to 1; the paper describes such a weight table with $H$ controlling the resolution {cite}`zhang2007moead`.
Every row must be finite, non-negative, have two or more rows and columns, and have a positive norm; `MOEAD` stores the table read-only.
Initial solutions are assigned to subproblems in creation order, sorted by row ID, regardless of fitness order.

```python
import saealib as sl


weights = sl.uniform_weight_vectors(n_obj=3, n_divisions=2)
```

### Maximization and feasibility-first constraints

With a maximization problem, set `Problem(direction=...)` to `+1.0` for the maximizing objectives.
MOEA/D converts every row to the minimization frame `-f * direction`, so the ideal point is always an elementwise minimum in that frame and replacement still prefers smaller scalarized values.
Under the default `IndividualBased` and `GenerationBased` strategies, predicted values can enter the ideal point and do not revert.
On a constrained problem, only finite feasible rows (`cv <= 0`) update the ideal point; infeasible rows never change it, and the ideal point remains unset until a feasible row is seen.
Replacement is feasibility-first: a feasible child beats an infeasible incumbent, two infeasible rows are compared by smaller `cv`, and two feasible rows are compared by the scalarized score with ties replacing the incumbent.
Row comparisons do not use the `comparator` argument; `MOEAD` implements this rule directly.

### Runtime guards and lifecycle

- **Complete batches and `SteadyState` refusal**: `MOEAD` sets `_allows_concurrent_asks = False` and `_requires_complete_batch = True`. `sl.strategy.SteadyState` is refused, and a strategy with `completion="partial_allowed"` is refused at runtime creation. The algorithm accepts partial evaluated feedback from strategies such as `IndividualBased` and `PreSelection`, because children carry their `subproblem` column.
- **`on_population_change`**: when rows change from outside a step (for example island migration or population editing), `on_population_change(population, removed, added)` rebuilds the subproblem-to-solution map, keeps the ideal point, and remaps removed mapped solution IDs to added or surviving IDs. If the map was never initialized, it is created when the population row count equals the number of weights.
- **Changing the decomposition during a run**: `decomposition` is a runtime parameter updated with `SetParameter`, not `ReplaceComponent`; the change keeps the neighbourhood, ideal point, and subproblem mapping, and an invalid decomposition is refused atomically at the commit point.

```python
import saealib as sl


def switch_decomposition(runtime):
    runtime.request(
        sl.SetParameter(
            "strategy.algorithm",
            "decomposition",
            sl.decomposition.PBI(theta=4.0),
        )
    )
```

- **Saving custom decompositions in presets**: a custom `sl.decomposition.Decomposition` subclass must be registered with `@sl.register(...)` before `sl.save_preset()` can write its name and `sl.load_preset()` can reconstruct it.

```python
import numpy as np
import saealib as sl


@sl.register("decomposition.SquaredDeviation")
class SquaredDeviation(sl.decomposition.Decomposition):
    def aggregate(self, f, weights, ideal_point):
        f = np.asarray(f, dtype=float)
        w = np.asarray(weights, dtype=float)
        z = np.asarray(ideal_point, dtype=float)
        return ((f - z) ** 2) @ w


def save_custom_decomposition(path):
    problem = sl.benchmarks.zdt1(n_var=3)
    weights = np.array([[0.2, 0.8], [0.5, 0.5], [0.8, 0.2]])
    algorithm = sl.algorithm.MOEAD(
        weights,
        sl.algorithm.moead.GeneticVariation(
            sl.crossover.SBX(prob=0.9, eta=15.0),
            sl.mutation.Polynomial(eta=20.0, prob_var=0.3),
        ),
        decomposition=SquaredDeviation(),
        n_neighbors=3,
    )
    optimizer = sl.Optimizer(
        problem,
        strategy=sl.strategy.Direct(algorithm=algorithm),
        initializer=sl.initializer.LHS(3, 3),
        termination=sl.max_fe(36),
    )
    sl.save_preset(optimizer, path)
```

## Differences from the source

- **Execution structure**: saealib folds initialization and evaluation into the runtime's step model. By default (`batch_size=None`), `MOEAD.ask()` creates a full batch of children for all subproblems and `MOEAD.tell()` consumes the batch feedback after evaluation, so new solutions cannot become parents until the next generation. Setting `batch_size` to an integer in `[1, n_weights]` instead advances through a random permutation sweep of all subproblems, varying at most `batch_size` subproblems per `ask()` (with the last batch of a sweep holding any remainder) so updated incumbents can become parents in the next batch; `batch_size=1` matches the paper's one-subproblem-at-a-time update. Initial solutions are assigned to subproblems in creation order, sorted by row ID, regardless of fitness order. The algorithm keeps a subproblem-to-solution-ID map so several subproblems can share one population row while the population stores each solution once.
- **Reference point and feasibility**: the paper initializes the reference point by a problem-specific method and updates it only from the new solution in Step 2.3. saealib updates the ideal point before replacement from all finite feasible rows of the combined parent/offspring pool, keeps it monotone, and filters out infeasible rows on constrained problems. Feasibility-first replacement is an saealib extension for constraints.
- **Repair and improvement**: the paper's Step 2.2 applies a problem-specific repair/improvement heuristic. saealib leaves problem-specific repair to `Optimizer(repair=...)`, clips and rounds at the ask exit, and offers an optional mutation component on `DifferentialVariation`; `GeneticVariation` applies crossover child 0 and then mutation.
- **External population**: the paper maintains an external population `EP` in Step 2.5. `MOEAD` does not hold `EP`; the runtime archives and `result.pareto_archive` provide cumulative non-dominated history.
- **Mating and replacement controls**: `neighbor_mating_prob` and `max_replaced` generalize Step 2.1/2.4. With `neighbor_mating_prob=1.0` and `max_replaced=None`, mating stays in the neighbourhood and every improving neighbourhood incumbent can be replaced, following the original MOEA/D recipe, though batch updates differ from the paper. With `max_replaced`, neighbours are scanned nearest first rather than in random order. If shared population rows reduce `len(population) < len(weights)`, replacing the algorithm with another `MOEAD` or changing `n_neighbors` is refused at runtime. The `n_neighbors=20, neighbor_mating_prob=0.9, max_replaced=2` configuration is the documented differential recipe; no primary-source equivalence claim is made for the differential recipe here.
- **Neighbourhood edge case**: when a neighbourhood has only one distinct subproblem, `ask()` adds distinct subproblems to the parent pool until two parents can be drawn. This supports binary variation for small neighbourhood sizes.
- **Objective normalization**: the built-in decompositions expect the caller's problem direction and objective scale; adaptive normalization is not implemented by `MOEAD` itself.

## Parameters and variants

`weights` has shape `(n_weights, n_obj)` with `n_weights >= 2`, `n_obj >= 2`, finite non-negative entries and positive row norms; `weights.shape[1]` must equal the problem's objective count. `n_neighbors` is an integer in `[1, n_weights]` (default `20`), so small weight tables need an explicit smaller value. `neighbor_mating_prob` is in `(0, 1]` (default `1.0`). `max_replaced` is `None` (unlimited, default) or a positive integer; the MOEA/D-DE recipe uses `2`. `batch_size` is `None` (all subproblems per `ask()`, default) or an integer in `[1, n_weights]` that advances a random permutation sweep of subproblems and can be changed mid-run with `SetParameter`. Smaller batches let new solutions become parents sooner, but involve a trade-off: each `max_gen` generation is shorter (covering at most `batch_size` evaluations instead of all subproblems), surrogate strategies refit more often, and `batch_size` also sets the maximum number of evaluations that can run in parallel per step.

`GeneticVariation(crossover, mutation)` checks that both children carry the `crossover` and `mutation` roles and requires a binary crossover (`n_parents == 2`). For each subproblem it draws one uniform gate compared with `crossover.prob`: gated rows are crossed in one batch and keep child 0, ungated rows copy parent 0 without calling the crossover operator, then mutation applies to all children. `DifferentialVariation(mutation=None, *, F=0.5, CR=1.0)` draws two distinct parents `a`, `b` from the pool, forms `x_subproblem + F * (x_a - x_b)`, applies binomial crossover with forced coordinate `j_rand`, clips to bounds, then optionally applies `mutation`; `F` and `CR` are validated runtime parameters (`F >= 0` finite, `CR` in `[0, 1]`).

Testing with a small objective matrix exercises the decomposition and replacement rules quickly; use a larger weight table and budget for a converged Pareto front on ZDT1. The default `n_neighbors=20` exceeds the number of subproblems when fewer than 20 weights are supplied, so pass `n_neighbors=min(20, n_weights)` or a smaller value.

## Related

- [References](../references.md): Full bibliographic details for the source and related references
- [sl.decomposition.Decomposition](../concepts/problem_and_ranking/decomposition.md): Decomposition interface and built-in scalarizations
- [sl.crossover.Crossover](../concepts/search_algorithms/crossover.md): Crossover operators for `GeneticVariation`
- [sl.mutation.Mutation](../concepts/search_algorithms/mutation.md): Mutation operators for both variation components
- [sl.strategy.Direct](../concepts/execution_and_evaluation/strategies.md): Evaluation strategy and completion rules
- [sl.initializer.Initializer](../concepts/execution_and_evaluation/initialization.md): Initializers and initial population sizing

## References

- {py:class}`sl.algorithm.MOEAD`
- {py:class}`sl.algorithm.moead.Variation`
- {py:class}`sl.algorithm.moead.GeneticVariation`
- {py:class}`sl.algorithm.moead.DifferentialVariation`
- {py:class}`sl.decomposition.Decomposition`
- {py:class}`sl.decomposition.Tchebycheff`
- {py:class}`sl.decomposition.WeightedSum`
- {py:class}`sl.decomposition.PBI`
- {cite}`zhang2007moead`
