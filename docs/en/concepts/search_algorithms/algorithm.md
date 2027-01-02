---
primary_layer: layer3
page_type: concept
---

# Algorithm

`saealib` separates candidate generation from {term}`feedback <feedback>` consumption and places that contract in `sl.algorithm.Algorithm`.
Pass an `sl.algorithm.Algorithm` to `Optimizer(problem, algorithm=algorithm)` or replace one at runtime with `ReplaceComponent("strategy.algorithm", algorithm)`.

## Algorithm's role

`sl.algorithm.Algorithm` receives the working {term}`collections <collection>` and the comparator through two {term}`role <role>` methods:

**`ask(population, archive, *, n_offspring, comparator) -> Population`**: Generates new candidates from the working population and archive.
`n_offspring` is the count the run asks for, or `None` when the algorithm chooses its own count. The returned rows carry the schema of the parent population and no candidate IDs; the {term}`role boundary <boundary>` assigns IDs. The algorithm does not evaluate candidates or mutate the working population here.

**`tell(population, offspring, feedback, *, comparator) -> Population`**: Returns the next population using `feedback`, which carries the candidate IDs and the delivered objective, constraint, and {term}`violation values <violation values>`. It leaves the given `population`, `offspring`, and arrays unchanged and refuses returning `None`. Repeated seats belong in the method's state, not as duplicate population rows.

The decision about which candidates receive expensive true evaluations belongs outside `sl.algorithm.Algorithm`: the `sl.evaluation_planner.EvaluationPlanner` builds an `EvaluationPlan`, the evaluator evaluates it, and the feedback builder materializes `FeedbackResult` for `tell()`.
`ask()` and `tell()` receive the active comparator as a required keyword-only argument.

## Built-in Algorithms

| Class | Search method |
|---|---|
| `sl.algorithm.GA` | Genetic algorithm via crossover and mutation |
| `sl.algorithm.PSO` | Particle swarm optimization via velocity and position updates |
| `sl.algorithm.DE` | Differential evolution via donor policies, one-child crossover, replacement, and overflow survivor selection |
| `sl.algorithm.EnsembleDE` | Differential evolution mixing several `sl.algorithm.de.Variant` recipes through an allocation policy |
| `sl.algorithm.GDE3` | Multi-objective differential evolution with dominance replacement |
| `sl.algorithm.GenomeGA` | Genetic algorithm that handles the `SearchSpace` {term}`Genome <genome>` directly |
| `sl.algorithm.Pymoo` | Adapter around a pymoo algorithm |
| `saealib.algorithm.DeapGenerateUpdate` | Adapter around a DEAP generate/update strategy |

`sl.algorithm.GenomeGA` uses the `GenomeBatch` and `SearchSpace` contracts and preserves the Genome {term}`representation <representation>` instead of converting it to the dense `x` column path used by `sl.algorithm.GA`.

### GA: a container that combines operators

`sl.algorithm.GA` itself has no search logic; it is a container assembled by injecting four operators: `crossover`/`mutation`/`parent_selection`/`survivor_selection`.

```python
sl.algorithm.GA(crossover, mutation, parent_selection, survivor_selection, *,
   duplicate_elimination=None,
   variation_execution="batch",
   population_size=None,
   integer_crossover=None, integer_mutation=None,
   categorical_crossover=None, categorical_mutation=None)
```

The behavior and parameters of each operator are covered on their own dedicated pages.

- [sl.crossover.Crossover](crossover.md): Generates offspring from parent individuals
- [sl.mutation.Mutation](mutation.md): Adds perturbation to offspring
- [sl.parent_selection.ParentSelection](parent_selection.md): Chooses the parent individuals used for crossover
- [sl.survivor_selection.SurvivorSelection](survivor_selection.md): Chooses the individuals kept for the next generation

Each argument accepts only the component role of its slot; a component of another role is refused when `sl.algorithm.GA` is assembled:

| Argument | Accepted component or value |
|---|---|
| `crossover` | a `sl.crossover.Crossover` operator for continuous variables |
| `mutation` | a `sl.mutation.Mutation` operator for continuous variables |
| `parent_selection` | a `sl.parent_selection.ParentSelection` component |
| `survivor_selection` | a `sl.survivor_selection.SurvivorSelection` component |
| `integer_crossover`, `categorical_crossover` | a `sl.crossover.Crossover` operator for those variables |
| `integer_mutation`, `categorical_mutation` | a `sl.mutation.Mutation` operator for those variables |
| `duplicate_elimination` | a `sl.algorithm.DuplicateElimination` component or `None` |
| `variation_execution` | `"batch"`, `"sequential"`, or a dict for crossover and mutation |
| `population_size` | a positive integer runtime parameter or `None` (follow the current population) |

`variation_execution` selects batch or sequential execution for crossover and mutation, and a dictionary can control them independently.
Batch is the default; for the full operation/hook ordering and reproducibility semantics, see the `sl.algorithm.GA` API reference.

`sl.algorithm.GA.tell()` combines the current Population and the evaluated offspring in one pool, then selects the next Population with `survivor_selection`.
This corresponds to a $(\mu+\lambda)$-style update.
`sl.algorithm.GA` owns the pool composition: it places parent rows first and offspring rows after them, and passes `first_child` equal to the number of parent rows to `sl.survivor_selection.SurvivorSelection.select`, so a selection can tell child rows from parent rows without inferring the boundary from the pool size.
What goes into the pool (whether parents are included) and how many survive are `sl.algorithm.GA`'s own responsibility; a selection that omits the optional `first_child` parameter still receives no value for it.

### GA: handling mixed-variable problems

For problems whose design variables mix integer and categorical variables, `sl.algorithm.GA` uses type-specific operators in addition to the `crossover`/`mutation` for continuous variables.
If `integer_crossover`/`integer_mutation`/`categorical_crossover`/`categorical_mutation` are omitted, `sl.crossover.IntegerSBX`/`sl.mutation.IntegerUniform`/`sl.crossover.Categorical`/`sl.mutation.Categorical` are supplied automatically, respectively.
At construction, `sl.algorithm.GA` copies `crossover.prob` and `mutation.prob_var` into the default integer and categorical operators when the bundled operators accept those values; otherwise those defaults use `prob=1.0` and `prob_var=None` instead of failing construction. It does not copy `mutation.prob`. Later assignments and `SetParameter` calls leave the copied attributes unchanged. On a problem with integer or categorical variables, `check_problem` warns when an invalid `mutation.prob_var` could not be passed on, naming `integer_mutation` and `categorical_mutation`.

For each parent pair, `sl.algorithm.GA` uses the current `crossover.prob` to make one crossover decision for all variable types. Changing `prob` on a built-in integer or categorical crossover has no effect on that decision. Pass explicit operators to set per-type mutation rates or the integer crossover’s `prob_var`.

For each variable type present in the problem, the corresponding crossover's `n_children`/`n_parents` must match the continuous-variable `crossover`; a mismatch raises `ConfigurationError` when the problem is checked or asked.
Operators for variable types the problem does not contain are ignored, so a continuous-only problem accepts a 3-parent, 1-child crossover such as `sl.crossover.Pymoo(PCX())` without matching the unused integer and categorical defaults.
This is because `sl.algorithm.GA` splits parent individuals into columns by variable type, applies each operator only to its corresponding columns, and then reassembles the results into a single individual — an implementation under which active types must not diverge in child and parent counts.
The default batch mode calls each type-specific operator's batch method on its columns.
`variation_execution="sequential"` uses the per-pair/per-individual routing and preserves its random-number sequence.

Variable types are defined via [Problem](../problem_and_ranking/problem.md)'s `variables` argument.

### GA: auxiliary utilities

Duplicate elimination is off by default: the **`duplicate_elimination`** argument defaults to `None`.
Pass `sl.algorithm.DuplicateElimination()` to switch it on, for example `sl.algorithm.GA(..., duplicate_elimination=sl.algorithm.DuplicateElimination())`; `atol`/`rtol` set the tolerance for duplicate detection and `max_retries` the maximum regeneration attempts per offspring (defaults `atol=1e-16`, `rtol=0.0`, `max_retries=100`).
It compares repaired offspring rows against the current population inside `ask()` and replaces duplicates by regenerating them before `ask()` returns, so a subclass that post-processes `ask()` output sees the replacement rows. It repairs all offspring rows once before the comparison and repairs only regenerated rows on later attempts. The comparison runs the `Optimizer(repair=...)` parts and the final bounds clipping and rounding on a copy; the returned rows stay unrepaired and the run applies the repair parts and final projection once at the ask exit after this check. Because the comparison and exit use the same repair, a candidate that the exit repair would move onto a parent row is eliminated; a duplicate remains only when a repair part compares and repairs differently (such as random `sl.repair.BoundReinit`), when a subclass changes rows after duplicate elimination, or when `max_retries` is exhausted. Comparing repaired rows adds repair calls, including constraint evaluations for `sl.repair.Gradient`. The comparison uses the repair parts and variable types of the optimization that runs `ask()`, including in a `solve()` copy or an island.
It does not help on very small search spaces: once every candidate duplicates the population, it keeps searching for new candidates up to `max_retries` per offspring and takes longer.

`population_size` is an optional positive integer runtime parameter of `sl.algorithm.GA`. When it is set, `ask()` produces that many candidates unless the strategy requests another count, and `tell()` keeps that many survivors; when it is omitted, both follow the current population size. The initializer's `n_init_population` only sets the number of rows kept after step 0, so the initialization count and the runtime population size are configured separately. Change `population_size` with `SetParameter` or `sl.controller.ParameterSchedule`; an invalid value is refused at the {term}`commit point <commit point>` and leaves the published configuration in place. `sl.parent_selection.Tournament.tournament_size` is also a runtime parameter with positive-integer checks. With `sl.parent_selection.Tournament`, `population_size` must not go below `tournament_size`; otherwise selection raises `ValidationError` naming both counts, while `sl.parent_selection.Sequential` and `sl.parent_selection.LinearRank` work with a smaller population. Lowering `tournament_size` to at most the current population size lets a stopped run continue, whereas raising `population_size` alone does not recover a population that has already shrunk.

Repair is three-stage: the operators own local boundary handling, the run applies the `Optimizer(repair=...)` parts once to each candidate at the exit of the outermost `ask()` call, and the run then clips to the bounds and rounds integer and categorical variables. The ask-exit stage runs for every strategy, including a custom strategy that calls `algorithm.ask()` itself, so a planner and the objective only see repaired and projected candidates; rows already carrying `f` are skipped and an inner algorithm `ask()` called by another algorithm is not repaired a second time. Standalone `ask()` calls also receive the final projection. `sl.algorithm.GA` does not call the optimizer repair between crossover and mutation; `sl.algorithm.PSO`, `pymoo`, DEAP, and custom algorithms use the same ask-exit stage, and non-vector genomes refuse `repair=` at {term}`preparation <preparation>`. `saealib.repair_clipping(candidates, bounds)` remains a standalone utility that simply `np.clip`s a set of candidates into `(lb, ub)`; it is not wired into the optimizer internals. The crossover, mutation, parent selection, and survivor selection {term}`positions <position>` of `sl.algorithm.GA` reject a component of another role when `sl.algorithm.GA` is assembled.

The `x` returned by `sl.algorithm.GA.ask()` is unrepaired; the ask exit repairs it afterwards. A `sl.algorithm.GA` subclass that computes a custom column from the rows after `super().ask()` must therefore compute the column from `self.repair_candidate(x)` and leave the returned `x` unchanged, or write the column in `tell()` after the rows are repaired. Computing the column from `self.repair_candidate(x)` matches deterministic repairs, but it cannot match a random repair such as `sl.repair.BoundReinit`, which draws a different value for the exit repair.

### PSO

`sl.algorithm.PSO(w=0.7, c1=1.5, c2=1.5, v_max=None)` updates velocity using weights for the inertia term `w`, attraction to the personal best `c1`, and attraction to the swarm best `c2`, then advances position by that velocity.
Specifying `v_max` clamps each dimension's velocity magnitude to that value.

Unlike `sl.algorithm.GA`, it isn't assembled by injecting operators — `ask()`/`tell()` directly perform the velocity and position updates and track each particle's pbest (personal best).
The swarm best (leader) is chosen from all particles' pbests using the comparator passed to the role method, so any single-objective `sl.comparator.Comparator` is automatically supported.
A particle that was not evaluated, because the planner left it out or its evaluation failed, still moves. Its pbest changes only when the algorithm receives a value for it, and until then its row in the population holds NaN in `f` and `g` and an infinite `cv`, which ranks it last. The solutions of a `Result` and the archive never contain such a row; `Result.population` and the `population` {term}`history table <history table>` can. With the default `sl.feedback.TrueOnly` of most strategies only true evaluations count; pass `feedback=sl.feedback.Mixed()` to let predicted values count too. `sl.strategy.GenerationBased` with `gen_ctrl > 0` is an exception: its inner generations give predicted values to `tell()`, so a pbest can hold a prediction there whatever the feedback builder.
When another algorithm replaces `sl.algorithm.PSO`, when rows migrate between islands, or when `branch()` or `solve()` starts from the rows, a particle without a value is handed over at the position and with the value of its pbest. A swarm that continues the same particles keeps them as they are.
Multi-objective PSO (MOPSO) requires a dedicated subclass that manages a non-dominated solution set; the built-in `sl.algorithm.PSO` targets single-objective continuous problems.

### DE: differential evolution

`sl.algorithm.DE` assembles a donor policy (`base`), a one-child DE crossover, an optional `control`, a replacement policy, an optional `mutant_repair`, and a survivor selection applied only on overflow. DE has no parent selection or mutation step: `base` builds a donor from the population, ranking, and replaced archive; `crossover` combines the target and donor; `replacement` decides which rows survive before overflow trimming.

`sl.algorithm.DE` requires a crossover with `n_parents=2` and `n_children=1`, such as `sl.crossover.Binomial`, `Exponential`, or `NoCrossover`. Those crossovers keep the shared `sl.crossover.Crossover` role, so `Binomial` can also run in a one-child-per-pair `sl.algorithm.GA`; `sl.mutation`, `sl.parent_selection`, and `DuplicateElimination` are GA parts and are not accepted by DE. DE-only `Base`, `Control`, `Replacement`, `MutantRepair`, `Allocation`, and `Variant` components are refused by `GA`. `sl.survivor_selection.Truncation` works in both: GA passes a combined parent/offspring pool with `first_child=n_parents`, while DE calls it only when replacement leaves more rows than the target and passes `first_child=None`.

`sl.algorithm.EnsembleDE` takes `variants` of `sl.algorithm.de.Variant` and an `allocation` part instead of `base`, `crossover`, and `control` at the top level. `sl.algorithm.GDE3` is a thin `DE` subclass with `DominanceReplacement` and random-base binomial defaults. See [Differential Evolution](../../algorithms/differential_evolution.md) and [GDE3](../../algorithms/gde3.md) for the family recipes, exact repair order, and sizing behavior.

For DE, repair has one extra local stage before the shared ask-exit stage: an optional `mutant_repair` acts on each donor before crossover. The ask-exit `Optimizer(repair=...)` parts and final clipping/rounding still run once at the outermost `ask()` exit, as for GA and other algorithms. `population_size` is a positive-integer runtime parameter on DE, EnsembleDE, and GDE3: growth is refused at the commit point, and shrinking changes the children requested and the rows kept at `tell()`.

### External library adapters

`sl.algorithm.Pymoo(pymoo_algorithm, *, allow_partial_tell=False)` wraps an already-constructed [pymoo](https://pymoo.org/) algorithm (e.g. `NSGA2()`, `DE()`) so an existing pymoo algorithm can run saealib's ask-tell loop and surrogate-assisted strategies unchanged.

Unlike `sl.algorithm.GA`/`sl.algorithm.PSO`, which treat the working population as the source of truth, `sl.algorithm.Pymoo` runs in engine mode: the wrapped pymoo algorithm owns its own population and internal survival state, and the working population is refreshed from it at the end of every `tell()`.
The wrapped engine receives the comparator's constraint-rule comparison values as `F` (converted to pymoo's minimization sign) and, for a constrained problem, the rule's tiers as the single inequality channel `G`; `H` stays empty. Only the exact built-in `sl.comparator.constraint_rule.FeasibilityFirst` (including its `eps_cv`) and `sl.comparator.constraint_rule.Penalty` types are supported; subclasses and any other constraint rule are refused at preparation with an error naming the rule. Changing the constraint rule, its parameters, or the optimizer's violation aggregator during a run is refused at the commit point. Mirrored survivors keep the receiver's raw `f` and `g` and the runtime-derived `cv` values.
Limits worth knowing before reaching for it:

- Saving and resuming a run is not supported by the current runtime, and the adapter declares its state not checkpointable.
- `n_offspring` passed to `ask()` is ignored; the offspring count is fixed by the wrapped algorithm's own configuration (e.g. its `pop_size`).
- `sl.strategy.PreSelection`'s top-k truncation hands `tell()` only a subset of what `ask()` produced. By default this raises `ConfigurationError`, since index-coupled algorithms (e.g. differential evolution) would silently misalign parents and offspring under a partial `tell()`; pass `allow_partial_tell=True` to opt in anyway.
- `sl.strategy.IndividualBased` with a surrogate that predicts labels, ranks, or constraint values has no value for the candidates it does not evaluate. For `sl.algorithm.Pymoo` and `sl.algorithm.DeapGenerateUpdate` a plan that leaves some out is refused; [Feedback](../observation_and_state/feedback.md) describes when. Set `evaluation_ratio=1.0` without an evaluation planner of your own, pass `allow_partial_tell=True`, or use `feedback=sl.feedback.ComparatorWorstFallback()`, which reports the worst objective value of the population for those candidates.
- A `seed` configured on the wrapped engine applies only when the engine is used directly outside saealib; inside saealib the first setup of the private working copy draws one integer seed from the component's position stream, and the wrapped engine is left unchanged.

`sl.algorithm.DeapGenerateUpdate(strategy, *, allow_partial_tell=False)` wraps a DEAP generate/update strategy and requires the `deap` extra.
It seeds both Python's `random` and NumPy's legacy global RNGs from the component's stream around `generate` (including iteration) and `update`, restoring both even when the strategy raises; the patching is process-global and not safe for concurrent use.
See [Installation](../../getting_started/installation.md) for the `deap` and `pymoo` extras.

## Implementing a custom Algorithm

To implement a custom search algorithm, subclass `sl.algorithm.Algorithm` and implement `ask()` and `tell()`.
The base carries the `algorithm` role, so the Optimizer constructor and `ReplaceComponent` accept the instance; the slot checks the role and the callable method signatures rather than any algorithm-specific metadata.
A built-in algorithm that needs extra population columns overrides `get_required_attrs(problem)` and returns `PopulationAttribute` definitions; the standard `x`/`f`/`g`/`cv`/`id` schema is built by execution preparation and the initializer.

In a new implementation, `ask()` returns a `Population` of candidate rows without candidate IDs, and `tell()` returns the next `Population` without changing the given populations or arrays.
`tell()` receives only the rows that have a value. `sl.algorithm.PSO` also receives the rows without one, and a subclass of `sl.algorithm.PSO` keeps this unless it overrides `tell()`. Such a subclass gets only generations in which the feedback builder returns a row for every particle; the run drops the others and warns once. An `ask()` of your own ranks the rows with `comparator`, because `np.argmin` of `f` would return a row without a value.
Persistent auxiliary information such as PSO's pbest is handled as a `Population` attribute declared with `get_required_attrs()`; PSO also records the objective source of each pbest in `pbest_source` so an aggregator change re-derives only personal bests from true evaluations.

The following example implements a minimal algorithm that {term}`proposes <propose>` copies of the current population for re-evaluation and keeps the working population after feedback:

```python
import numpy as np
import saealib as sl


class Requeue(sl.algorithm.Algorithm):
    """Re-submit the current population rows as new candidates."""

    def ask(self, population, archive, *, n_offspring, comparator):
        count = len(population) if n_offspring is None else min(n_offspring, len(population))
        candidates = population.empty_like(capacity=count)
        if count:
            candidates.extend(
                {
                    "x": np.array(population.get_array("x")[:count], copy=True),
                    "f": np.full((count, self.problem.n_obj), np.nan),
                    "g": np.zeros((count, self.problem.n_constraints)),
                    "cv": np.zeros(count),
                }
            )
        return candidates

    def tell(self, population, offspring, feedback, *, comparator):
        del feedback
        keep = min(len(population), len(offspring))
        order = comparator.sort_population(offspring)[:keep]
        return offspring.extract(order)


problem = sl.Problem(
    lambda x: float(np.sum(np.asarray(x) ** 2)),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
)
optimizer = sl.Optimizer(
    problem,
    algorithm=Requeue(),
    initializer=sl.initializer.LHS(8, 4),
    termination=sl.max_fe(20),
)
with optimizer.create_runtime(seed=0) as runtime:
    runtime.run()
    result = runtime.result()
print(result.fe, result.x.shape)
```

`FeedbackResult` received by `tell()` preserves candidate IDs, true values, the evaluated mask, and the value source.
It also carries the `cv` that the runtime derived with the optimizer's violation aggregator; an algorithm never computes `cv` itself.
The run applies the configured repair parts and final bounds clipping and rounding once at the exit of the outermost `ask()` call. A custom algorithm does not need to repair its own output at the exit; remove any `self.repair_candidate(x)` call from `ask()`, because the exit already applies the parts and calling it inside `ask()` applies them twice.
The feedback a strategy builds is selected by its `feedback`; see [Feedback](../observation_and_state/feedback.md).

## Related components

- [sl.crossover.Crossover](crossover.md) / [sl.mutation.Mutation](mutation.md) / [sl.parent_selection.ParentSelection](parent_selection.md) / [sl.survivor_selection.SurvivorSelection](survivor_selection.md): The four operators `sl.algorithm.GA` combines
- [Differential Evolution](../../algorithms/differential_evolution.md) / [GDE3](../../algorithms/gde3.md): DE family recipes, parts, repair order, and population sizing
- [API reference: Algorithms](../../api/algorithms.md): Public DE classes and generated API entries
- [Problem](../problem_and_ranking/problem.md): Defining mixed variables via `variables`
- [Constraints and violation aggregation](../problem_and_ranking/constraints.md): `sl.repair.Repair` parts and the `violation_aggregator` that derives `cv`
- [sl.strategy.OptimizationStrategy](../execution_and_evaluation/strategies.md): Decides which candidates receive true evaluation between `ask()`/`tell()`
- [Population](../observation_and_state/population.md): Population and `GenomeBatch` data structures

## References

- {py:class}`sl.algorithm.Algorithm`
- {py:class}`sl.algorithm.GA`
- {py:class}`sl.algorithm.DE`
- {py:class}`sl.algorithm.EnsembleDE`
- {py:class}`sl.algorithm.GDE3`
- {py:class}`sl.algorithm.PSO`
- {py:class}`sl.algorithm.GenomeGA`
- {py:class}`saealib.algorithm.Pymoo`
- {py:class}`sl.algorithm.DuplicateElimination`
- {py:func}`saealib.repair_clipping`
