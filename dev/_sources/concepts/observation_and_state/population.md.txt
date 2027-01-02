---
primary_layer: layer2
page_type: concept
---

# Population

`Population` is a domain data structure for individuals and evaluation results.
On the legacy vector path, it is a structured array with `x`, `f`, `g`, and `cv` columns.
On the current graph-native path, `GenomeBatch` and `SearchSpace` define individual {term}`representations <representation>`, and `Population.x` is a compatibility view available only when possible.

`sl.initializer.Initializer` generates {term}`Genomes <genome>` from the Problem's SearchSpace and registers them with their candidate IDs in state and the Archive.
Therefore, not every Problem can be converted into a floating-point `x` array.

## Population's role

`Population` holds Genomes, objective values, constraint values, constraint violations, and Algorithm-specific auxiliary attributes.
A Genome can be represented by a `GenomeBatch` implementation such as `DenseVectorBatch`, `ObjectBatch`, or `PermutationBatch`.
For Genomes whose values can be safely obtained as numeric vectors, `x` exposes the numeric view values.
Pass the numeric view service to the `Population` constructor with the `dense_numeric_view` argument.
`dense_view` is a deprecated alias for `dense_numeric_view`; using it emits a `DeprecationWarning`.

`Population.genomes` is a read-only view borrowed from the live Population's genome storage, not an immutable snapshot.
Subsequent Population operations such as `update_array` may update that storage in place, so the contents observed through an existing `genomes` view can change.

Use `Population` as an instance in ordinary cases, and subclass it only when custom individual management is needed.

Define the attribute schema as a list of `PopulationAttribute(name, dtype, shape, default)` values.
On the legacy vector path, add `x`, `f`, `g`, `cv`, and the auxiliary attributes returned by `sl.algorithm.Algorithm.get_required_attrs(problem)` to this schema.
`get_required_attrs` returns `[]` by default — an algorithm declares attributes only when it stores algorithm-specific state in the population.
On the Genome-native path, the GenomeBatch and SearchSpace contracts own the representation structure; individuals are not represented by a column schema alone.

## What Population holds

| Method | Role |
|---|---|
| `get_array(key)` | Gets an attribute's raw array as a write-protected view |
| `update_array(key, value)` | Updates an attribute array in bulk |
| `get(key, default=None)` | A safe getter that returns `default` if the attribute doesn't exist |
| `append(element=None, **kwargs)` | Adds a single individual |
| `extend(other)` | Adds a batch of individuals from another `Population` or a dict |
| `extract(indices)` | Extracts a subset as a new `Population`, via an index array, boolean mask, or slice; a boolean mask must have one entry per active row |
| `truncate(new_size)` / `delete(index)` / `clear()` | Resizing and deletion |
| `reorder(order)` / `argsort(name, reverse=False)` | Reordering |
| `empty_like(capacity=None)` | Creates an empty `Population` with the same schema |
| `resolve(ids)` | Returns the retained row ID for each candidate ID, following recorded aliases |
| `set_cache(key, value)` / `get_cache(key)` | Holds a computed result as a cache valid until the Population changes |
| `add_columns(specs)` | Adds columns, filling every row with each specification's default; an existing column with an equal specification is left unchanged |
| `drop_columns(names)` | Drops columns and returns the removed names; reserved columns are rejected, and columns that a component in use requires are not checked |
| `pop[i]` / `pop[a:b]` | Returns an `Individual` for a single int, or a `Population` subset for a slice |
| `len(pop)` | The number of individuals |

`objective_source` is a `uint8` column on populations and archives. Its values say where a row's objective values came from: `0` a true evaluation, `1` a surrogate prediction, `2` an imputed value used when no usable {term}`observation <observation>` was available (also used for {term}`feedback <feedback>` sources without their own code), and `255` an unknown or unrecorded source. `Result.population` exposes the published read-only population, so `result.population.get_array("objective_source")` reads these codes for its rows.

Populations and archives also have a boolean `in_bounds` column. It marks every row against the search bounds of the receiving optimization and is recomputed when a row arrives, when a point migrates, and when the bounds change. A migrated row enters the receiver population with its source candidate ID; when the receiver already holds the same point, the receiver row is kept and the source ID is recorded as an alias. `resolve(ids)` returns the retained row ID for each candidate ID, following such aliases and the aliases recorded for repeated evaluations. Only true evaluations enter the main and Pareto archives; predicted rows stay in the population. Named archives add `main`, `pareto`, `evaluations`, and method-owned archives: `evaluations` keeps every evaluation attempt including failed rows, and method archives own copied rows that may carry any `objective_source`, including predictions. Each optimization, island, and separate copy owns its own method archives. Candidate IDs are allocated from one run-wide counter, and rows arriving from outside a run receive fresh IDs; rows owned by another run are refused by `ReplaceInPopulation`. Copies made with `extract()` or `empty_like()` and archives merged for an enclosing result keep the aliases of their source {term}`collections <collection>`; a merged answer stores one row per point and maps duplicate row IDs to the retained row. Migrated rows recompute `cv` from `g` and `x` with the receiver's constraints and violation aggregator.

The cache from `set_cache`/`get_cache` is automatically invalidated whenever an operation that changes the population — `append`/`delete`/`update_array`/`add_columns`/`drop_columns`, etc. — is called.
`drop_columns` keeps the design-variable, objective, constraint, constraint-value, candidate-identity, objective-source, and `in_bounds` columns, and an archive also keeps its `key_attr` column and the observation columns of an `append` archive; asking to drop any of them raises `ValidationError`. Dropping a column that a component in use requires makes the next `ask` or `tell` that reads it fail with `KeyError`. Like `append` and `truncate`, both operations invalidate live `Individual` views, and concurrent mutation of the same population is not supported.
When `extend()` receives a column mapping with `genome` or `genomes`, the row count comes from those genomes, and a column of another length raises `ValidationError`.

[sl.comparator.NSGA2](../problem_and_ranking/comparators.md) uses this mechanism when reusing its front-splitting and crowding-distance computation results within a generation.

```python
import saealib as sl
import numpy as np

attrs = [
    sl.PopulationAttribute("x", np.float64, (2,)),
    sl.PopulationAttribute("f", np.float64, (1,)),
    sl.PopulationAttribute("cv", np.float64, ()),
]
pop = sl.Population(attrs, init_capacity=4)
pop.append(x=np.array([0.1, 0.2]), f=np.array([1.0]), cv=0.0)
pop.append(x=np.array([0.3, 0.4]), f=np.array([2.0]), cv=0.0)

pop.x  # design-variable array with shape (2, 2)
pop[0]  # an Individual view of the first individual
pop[0:1]  # a Population containing only the first individual
```

### Individual

`Individual` is a lightweight view of a single individual, obtained via `pop[i]`.
It doesn't duplicate the actual data — it holds only a reference to the source `Population` and its own index.

You can read and write values via `get_readonly_value(key)`/`update_value(key, value)`, or equivalently via attribute access such as `ind.x`/`ind.f = ...`.
Using a stale `Individual` after the source `Population`'s structure (number of individuals or ordering) has changed raises an exception, as an invalid reference.

## Invariants

Individual-attribute arrays share the same individual count and schema, and mutating operations invalidate the cache. Updating them with mismatched row counts or schemas breaks the correspondence between individuals and evaluation results.

## Archive

`Archive` is a concrete class mixing `ArchiveMixin` into `Population`, used to accumulate evaluated solutions without duplicates.

`add(element, **kwargs)` takes almost the same arguments as `append`, but differs in that it ignores duplicate solutions. When a run adds a true evaluation of the exact same point the archive already holds and its `f` or `g` differs from the stored values, the run emits one `RuntimeWarning`; a distinct point that only matches an archived row within the archive tolerance does not warn. The archive and `result()` keep the first value.
The attribute used for duplicate detection is specified via the `key_attr` argument (default `"x"`), with `atol`/`rtol` adjusting the tolerance.
`get_knn(x, k)` provides nearest-neighbor search via a kd-tree (lazily built on first call) in the units of the problem. [sl.surrogate.manager.Local](../surrogate_modeling/surrogate_manager.md)'s default `training_set` uses it when the variables are [not transformed](../surrogate_modeling/transforms.md).

```python
import saealib as sl

arc = sl.Archive(attrs, init_capacity=4, key_attr="x")
arc.add(x=np.array([0.1, 0.2]), f=np.array([1.0]), cv=0.0)
arc.add(
    x=np.array([0.1, 0.2]), f=np.array([1.0]), cv=0.0
)  # the duplicate solution is ignored
idx, dist = arc.get_knn(np.array([0.1, 0.2]), k=1)
```

## ParetoArchive

`ParetoArchive` is a concrete class mixing `ParetoMixin` into `Population`, continuously maintaining a non-dominated solution set.

In a run, `pareto_archive` is the record of the non-dominated rows of the main archive during the run. A point appears once, and different points with equal objective values stay. Use `result.front()` for the final answer.

Every time a new solution is added, existing solutions it dominates are removed, and if the new solution is itself dominated by an existing one, the new solution is discarded.
A row with a NaN in `f` is never stored: `add` returns `-1` for it. Infinite objective values are values and are stored and ranked as such.
Dominance is judged using a feasibility-first scheme.
A feasible solution always dominates an infeasible one; [sl.comparator.dominator.Dominator](../problem_and_ranking/dominance.md)'s `dominates` is used only when both are feasible.
Feasibility comes from the problem's constraint definitions when the archive holds them in its `constraints` argument and the rows carry a `g` column: a row is feasible when every per-constraint violation is zero after its own tolerance, the same decision `Result` and the history use.
`Optimizer` creates the archive through the algorithm with the problem's constraints, and a checkpoint restore passes them again.

The `dominator` argument lets you swap out the definition of the dominance relation.
Without constraints, or without a `g` column, feasibility falls back to `cv <= eps_cv`, whose default is `0.0` and matches the constraint-based decision for an aggregation that reaches zero only for a feasible solution.
A search-time ε relaxation stays on the comparator and is not written to the archive.

## Extending Population

`ArchiveMixin`/`ParetoMixin` are designed on the assumption that they're mixed into a subclass of `Population` via multiple inheritance.
If you need custom population-management logic, you can define a new class combining these mixins (`class MyArchive(ArchiveMixin, Population): ...`).


## Related components

- [sl.initializer.Initializer](../execution_and_evaluation/initialization.md): Constructs `Population`/`Archive`/`ParetoArchive` at the start of a run
- [OptimizationState](optimization_state.md): The state object holding the constructed `Population`/`Archive`/`ParetoArchive`
- [sl.algorithm.Algorithm](../search_algorithms/algorithm.md): Consumes the working population and `FeedbackResult`
- [sl.comparator.Comparator](../problem_and_ranking/comparators.md): Reuses sort results via `set_cache`/`get_cache`
- [Dominance](../problem_and_ranking/dominance.md): The `sl.comparator.dominator.Dominator` `ParetoArchive` uses to judge non-dominated solutions
- [sl.surrogate.manager.SurrogateManager](../surrogate_modeling/surrogate_manager.md): Gathers local training data from the archive

## References

- {py:class}`saealib.Population`
- {py:class}`saealib.Individual`
- {py:class}`saealib.PopulationAttribute`
- {py:class}`saealib.Archive`
- {py:class}`saealib.core.ArchiveMixin`
- {py:class}`saealib.ParetoArchive`
- {py:class}`saealib.core.ParetoMixin`
