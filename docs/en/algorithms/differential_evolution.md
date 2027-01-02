---
primary_layer: layer2
related_layers: []
page_type: concept
---

# Differential Evolution (DE)

Differential evolution (DE) searches a vector population by building a donor vector from weighted differences between population members, recombining that donor with a target vector, and keeping a trial only through a comparison rule.
In saealib, `sl.algorithm.DE` is a container of donor, crossover, parameter-control, replacement, and survivor parts; the jDE, JADE, SHADE, L-SHADE, CoDE, and SaDE variants are assembled from those parts rather than separate algorithm classes.
The multi-objective GDE3 configuration is described on [GDE3](gde3.md).

## Overview

DE maintains a population of vectors $x_i$ and a target population size $N$. For each target vector, a base policy builds a donor vector $v_i$ from one base vector and weighted difference pairs. An optional local repair can move the donor before crossover, and crossover combines the target and donor into a trial child $u_i$. The children are evaluated together, compared with their targets, and the next population is formed from the accepted rows. The source of the core donor, crossover, and greedy replacement procedure is {cite}`storn1997de`.

Unlike `sl.algorithm.GA`, `sl.algorithm.DE` has no parent-selection or mutation step: variation comes from the donor policy and the DE crossover. `sl.algorithm.DE` produces one child per target row. `sl.algorithm.EnsembleDE` uses the same evaluation and replacement machinery but delegates child assignment to an allocation policy and a non-empty list of variant recipes, and compares several children of one target by keeping the best child for that target.

The family members share these parts as follows:

- **jDE** uses a stateless `JDEControl` that inherits each target row's `F` and `CR` and redraws them with fixed probabilities. The update follows the jDE summary in {cite}`tanabe2013shade`.
- **JADE** combines `CurrentToPBestBase` with `JADEControl` and a replaced-parent archive {cite}`zhang2009jade`.
- **SHADE** combines `CurrentToPBestBase` with `SHADEControl`, optional per-candidate random `p`, an optional midpoint donor repair, and a replaced-parent archive {cite}`tanabe2013shade`. L-SHADE uses the terminal crossover-memory option of `SHADEControl` and adds linear population-size reduction through `sl.controller.ParameterSchedule` {cite}`tanabe2014lshade`.
- **CoDE and SaDE-style ensembles** use `sl.algorithm.EnsembleDE` with `sl.algorithm.de.Variant` recipes and `CoDEAllocation` or `SaDEAllocation` {cite}`wang2011code` {cite}`qin2009sade`.

## Pseudocode

```{prf:algorithm} Differential Evolution
:label: alg-differential-evolution

**Inputs** objective and constraints, initial population $P_0$, target size $N$, base policy, crossover, scale $F$ and rate $CR$ or a parameter control
**Output** final population after the termination condition is met

1. Evaluate the initial population and rank the rows with the run comparator
2. For each generation, determine the target row count from $N$, the current row count, and any explicit `n_offspring`
3. For each target row, obtain per-child $F$ and $CR$ from fixed values or from the control
4. Build a donor vector for each target with the base policy, using the ranking and replaced-parent archive when the policy reads them
5. Apply the optional `mutant_repair` to each donor before crossover
6. Combine each target and its donor with the one-child crossover to obtain a trial child
7. Evaluate the trial children and deliver the evaluated rows to `tell()`
8. Compare children with their targets using the replacement policy (`OneToOneReplacement` or `DominanceReplacement`)
9. Record strictly improved replaced parents in the replaced-parent archive and trim the archive to its capacity
10. If replacement leaves more rows than the target size, select survivors with `survivor_selection`
11. Let each control learn from accepted children and their metadata; repeat until termination
```

## Flowchart

```{mermaid}
flowchart TD
    INIT["Initializer<br/>Generate and evaluate initial population P0<br/>(L1)"] --> GEN
    subgraph GEN["One generation (sl.strategy.Direct.step)"]
        direction TB
        ASK["DE.ask()<br/>Sample F and CR -> base donor -> optional mutant repair -> crossover<br/>(L2-L6)"] --> EVAL["True evaluation of trial children<br/>(L7)"]
        EVAL --> TELL["DE.tell()<br/>Replacement -> archive update -> overflow survivor selection -> control learn<br/>(L8-L11)"]
    end
    GEN --> TERM{"Termination condition<br/>reached?"}
    TERM -- "Not yet (L11)" --> GEN
    TERM -- "Reached" --> RESULT(["Final population and result"])
```

## Configuration in saealib

| Role | saealib implementation | Corresponding step |
|---|---|---|
| Search algorithm | `sl.algorithm.DE` (`ask()` builds children; `tell()` replaces, archives, trims, and learns) | L2-L11 |
| Base policy | `sl.algorithm.de.RandomBase()`, `BestBase()`, `CurrentToBestBase()`, `CurrentToPBestBase(p=0.1)`, `RandomToBestBase()`, or `CurrentToRandomBase()` | L4 |
| Crossover | `sl.crossover.Binomial(rate=0.9)`, `sl.crossover.Exponential(rate=0.9)`, or `sl.crossover.NoCrossover()` | L6 |
| Parameter control | `sl.algorithm.de.JDEControl()`, `JADEControl()`, `SHADEControl()`, `CoDEControl()`, `SaDEControl()`, or `None` when fixed `F` and crossover rate are used | L3, L11 |
| Replacement | `sl.algorithm.de.OneToOneReplacement()` (default) or `DominanceReplacement()` | L8 |
| Mutant repair | `sl.algorithm.de.MidpointToParentMutantRepair()` or any `sl.repair.Repair` part; `None` by default | L5 |
| Replaced-parent archive | `replaced_archive=` fraction on `sl.algorithm.DE`; isolated copy passed to the base policy | L9 |
| Survivor selection | `sl.survivor_selection.Truncation()` (default) or another `SurvivorSelection` | L10 |
| Evaluation strategy | `sl.strategy.Direct` (no surrogate involved; every generated child is evaluated) | L7 |

```python
import saealib as sl

problem = sl.benchmarks.sphere(n_var=4)
de = sl.algorithm.DE(
    sl.algorithm.de.RandomBase(),
    n_differences=1,
    crossover=sl.crossover.Binomial(rate=0.9),
    F=0.5,
)
optimizer = sl.Optimizer(
    problem,
    strategy=sl.strategy.Direct(algorithm=de),
    initializer=sl.initializer.LHS(8, 8),
    termination=sl.max_fe(48),
)
with optimizer.create_runtime(seed=0) as runtime:
    runtime.run()
    result = runtime.result()
print(result.fe, result.f[0])
```

`sl.algorithm.de.RandomBase()` supplies the standard `DE/rand/1/bin` choice together with `n_differences=1` and `sl.crossover.Binomial`. The initializer creates the initial rows; `population_size` on the algorithm controls later generations when it is set.

## Differences from the source

- **Comparator-based acceptance and constraints**: `OneToOneReplacement` accepts a child when the comparator reports it as no worse than its target, including ties. Maximization and constrained problems are decided by the run comparator and its constraint rule rather than by an objective-only comparison.
- **Multi-objective replacement**: `DE` and `EnsembleDE` refuse a multi-objective problem (`n_obj > 1`) when `replacement` is `OneToOneReplacement`. Use `DominanceReplacement()` (also available through `EnsembleDE(..., replacement=DominanceReplacement())`) or `GDE3`, which fixes `DominanceReplacement`.
- **Replaced-parent archive**: only accepted children that are strictly better than their target archive the removed parent. A tie can replace the target through greedy replacement but does not enter the archive. Capacity is `floor(replaced_archive * target_size)` rows; all strictly improving replaced parents of a generation are collected before the combined archive is uniformly trimmed to capacity once with the run stream, including when `population_size` shrinks.
- **Donor sampling**: every base policy keeps donor rows distinct from the target and from each other. `CurrentToPBestBase` samples the first difference row from the population and the second from the population and replaced-parent archive together; an empty archive uses the population-only path.
- **Crossover boundaries**: `Binomial` copies a donor coordinate when the uniform draw is less than or equal to the rate and always forces one donor coordinate. `Exponential` always copies its random start coordinate and continues its cyclic donor block while the uniform draw is strictly less than the rate. The strict boundary in `Exponential` is an explicit current choice.
- **No built-in reflection**: out-of-bounds trial coordinates are not reflected after crossover. `MidpointToParentMutantRepair` can move an out-of-bounds donor before crossover, and the optimizer's ask-exit repair and final clipping/rounding handle the remaining coordinates.
- **Adaptive variants are compositions**: jDE, JADE, SHADE, and L-SHADE are built from `sl.algorithm.DE` and the control, base, archive, repair, and controller parts. `EnsembleDE` keeps the best single child of each target under the comparator, including for multi-objective problems; it does not append incomparable children from one target as `DominanceReplacement` does.
- **Complete feedback batches**: `DE`, `EnsembleDE`, and `GDE3` require complete feedback batches for each trial generation, so a strategy with `completion="partial_allowed"` is refused during preparation. The four built-in strategies (`Direct`, `IndividualBased`, `PreSelection`, and `GenerationBased`) keep working in their default `complete_batch` mode.
- **One-child crossover and custom crossovers**: `DE` and `EnsembleDE` accept only a two-parent, one-child crossover. The two-child GA crossovers (`SBX`, `Uniform`, `OnePoint`, `TwoPoint`, `BLXAlpha`) are refused at assembly. A custom crossover used with `control` must provide a public `crossover_batch_with_rate(parents_batch, rates, bounds=None, rng=None)` method returning shape `(n_pair, 1, dim)`; the method receives one crossover rate per parent pair. A subclass of a built-in DE crossover that overrides only `crossover_batch` is refused with a `control` unless it also overrides `crossover_batch_with_rate`.
- **Integer and categorical variables**: integer variables are varied as continuous values and rounded at the ask exit; categorical problems are refused by `DE`, `EnsembleDE`, and `GDE3`.

## Parameters and variants

### Core parameters

| Parameter | Default / accepted values | Behavior |
|---|---|---|
| `base` | required in `DE` | Base donor policy carrying the `base` role |
| `n_differences` | required positive integer in `DE` | Number of difference pairs $y$ in the donor formula |
| `crossover` | required in `DE` | Must be a two-parent, one-child `sl.crossover.Crossover`; with a control it must accept per-child rates |
| `F` | `None` (resolves to `0.5` without a control) | Finite non-negative fixed scale; omit it when `control` is given |
| `control` | `None` | Supplies per-child `F` and `CR` and learns from accepted children; cannot be combined with a fixed `F` or a crossover whose `rate` is set |
| `replacement` | `OneToOneReplacement()` | Maps parents and evaluated children to the pool entering survivor selection |
| `survivor_selection` | `Truncation()` | Trims the replacement pool when it exceeds the target size |
| `mutant_repair` | `None` | `MutantRepair` or `sl.repair.Repair` applied to the donor before crossover |
| `replaced_archive` | `0` | Non-negative fraction of the target population kept as strictly replaced parents |
| `population_size` | `None` | Optional positive integer runtime parameter; `None` follows the current row count |

`F` is checked as finite and non-negative; crossover rates are in `[0, 1]`. `Binomial()` and `Exponential()` default to a rate of `0.9` when `rate` is `None`. When a control is set, `DE` refuses a constructor call that also sets `F` or sets a fixed crossover `rate`; the control must supply both values. `F` and the DE crossover `rate` are runtime parameters validated at the commit point: an invalid `SetParameter` value is refused under `on_rejection` (a warning and the published value kept by default, or `ReplacementRejectedError` with `on_rejection="stop"`).

### Base policies

Write $y$ for `n_differences`, $x_i$ for the target row, and the ranked rows as `ranking[0]` for the best row.

| Policy | Donor formula | Donor row requirement |
|---|---|---|
| `RandomBase(first_scale_random=False)` | $x_{r_0} + F \sum_{k=1}^{y}(x_{r_{2k-1}} - x_{r_{2k}})$ | $2y+1$ distinct donor rows excluding the target; needs at least $2y+2$ population rows. With `first_scale_random=True`, the first difference pair uses an independent $U[0,1]$ scale instead of $F$. |
| `BestBase()` | $x_{\text{best}} + F \sum_{k=1}^{y}(x_{r_{2k-1}} - x_{r_{2k}})$ | $2y$ distinct donor rows excluding the target; needs at least $2y+1$ rows. |
| `CurrentToBestBase()` | $x_i + F(x_{\text{best}} - x_i + \sum_{k=1}^{y}(x_{r_{2k-1}} - x_{r_{2k}}))$ | Same donor row requirement as `BestBase`. |
| `CurrentToPBestBase(p=0.1, random_p=False)` | $x_i + F(x_{\text{pbest}} - x_i + \sum_{k=1}^{y}(x_{r_{2k-1}} - x_{r_{2k}}))$ | The first difference row comes from the population; the second comes from population plus archive and is distinct from the target and the first row. Needs $N \ge y+1$ and $N + \lvert A \rvert \ge 2y+1$ rows; an empty archive uses the population-only path and needs at least $2y+1$ rows. |
| `RandomToBestBase()` | $x_{r_0} + F(x_{\text{best}} - x_{r_0} + \sum_{k=1}^{y}(x_{r_{2k-1}} - x_{r_{2k}}))$ | $2y+1$ distinct donor rows excluding the target; needs at least $2y+2$ rows. |
| `CurrentToRandomBase()` | $x_i + K(x_{r_1} - x_i) + F(x_{r_2} - x_{r_3})$ with $K \sim U[0,1]$ | Exactly one difference pair; three distinct donor rows excluding the target; needs at least four rows. Pair it with `NoCrossover()`. |

`CurrentToPBestBase` chooses `x_pbest` from the top `max(1, int(p * N))` ranked rows when `random_p=False`. With `random_p=True`, each target draws its own $p$ from `[min(2/N, 0.2), 0.2]`; at least two top-ranked rows remain eligible. The lower bound is capped at `0.2` for populations smaller than ten so the interval stays non-empty.

A custom `sl.algorithm.de.Base` subclass can override `minimum_population(self, n_differences: int) -> int` to declare the smallest population it can sample from. The base method returns `1`; the built-in policies return their tabulated row requirements. `DE` and each `EnsembleDE` variant use this declaration in construction and `check_problem`, so an impossible population size or shrink is refused before it can reach a later `ask()`.

### Crossover and replacement

`sl.crossover.Binomial`, `sl.crossover.Exponential`, and `sl.crossover.NoCrossover` all have two parents and one child. The first parent is the target and the second is the donor. `NoCrossover` returns the donor unchanged, consumes no random material, and ignores both its own default rate and any rate supplied by a control. `OneToOneReplacement` keeps parent order and accepts a child when it is no worse than its target under the comparator. `DominanceReplacement` compares feasibility tiers first and then applies strict Pareto dominance: a strictly better child replaces its target, a dominated child is discarded, and an equal or incomparable child is appended after the parent positions. An overflow pool is trimmed by `survivor_selection` with `first_child=None`.

The two-parent, one-child requirement excludes the two-child GA crossovers `SBX`, `Uniform`, `OnePoint`, `TwoPoint`, and `BLXAlpha` from `DE` and `EnsembleDE`. With a `control`, a custom crossover must implement `crossover_batch_with_rate(parents_batch, rates, bounds=None, rng=None)` publicly and return shape `(n_pair, 1, dim)`; a built-in DE crossover subclass that overrides only `crossover_batch` is refused unless it overrides this rate method too.

### Repair order

Repair happens in this order:

1. The base policy builds the donor from the population and archive.
2. If `mutant_repair` is set, it is applied to each donor **before crossover**. `MidpointToParentMutantRepair` moves each violated coordinate to the midpoint between the violated finite bound and the clipped target parent; in-bounds coordinates are unchanged. A `sl.repair.Repair` part is also accepted here and receives the optimizer problem's constraints, bounds, and candidate.
3. The crossover combines the target and donor. The built-in DE crossovers do not clip or reflect values.
4. At the exit of the outermost `ask()` call, the runtime applies the optimizer's `repair=` parts once to each returned candidate, then clips to the bounds and rounds integer variables. Rows already carrying `f` are skipped, an inner `ask()` is not repaired a second time, and standalone `ask()` calls still receive the final projection.

The ask-exit repair parts always run as configured; built-in bounds repair parts leave in-bounds values unchanged, while a custom or gradient repair can still act. `DE` itself never calls the optimizer repair between donor creation and crossover.

### Population sizing and schedules

`population_size` is a positive-integer runtime parameter on `DE`, `EnsembleDE`, and `GDE3`; it accepts `None` or a positive integer and is validated at construction and at the commit point. On `DE`, `ask()` requests `population_size` children when it is set, and `tell()` keeps `population_size` rows. On `EnsembleDE`, the allocation may produce one child per target (`SaDEAllocation`) or one child per target per variant (`CoDEAllocation`), so the child count is multiplied by the variant rules while the target row count still follows `population_size`.

`DE`, `EnsembleDE`, and `GDE3` require complete feedback batches, so `completion="partial_allowed"` is refused during preparation. A requested target size or `n_offspring` greater than the current row count is refused with a `ValidationError`. For these population-limited algorithms, `PreSelection` checks `n_candidates` against the smallest available target size: `min(current rows, algorithm.population_size)` during a run when `algorithm.population_size` is a positive integer, `algorithm.population_size` before the initial population exists when it is set, and the current rows otherwise. A live `population_size` change that would make the target smaller than `n_candidates` is refused at the commit point (warn and continue by default, or `ReplacementRejectedError` with `on_rejection="stop"`), and a configuration with `algorithm.population_size < n_candidates` is refused during preparation before the run. Growth of `population_size` during a run is refused at the commit point: the default `on_rejection="continue"` warns and keeps the published configuration, and `on_rejection="stop"` raises `ReplacementRejectedError` instead. Shrinking takes effect at the next generation: `ask()` generates children for the new target count, and `tell()` trims the replacement pool to the new size through `survivor_selection`. Survivor selection is not called when the replacement pool already has the target size or fewer rows. Raising `population_size` alone cannot restore rows that were already removed. Both the configured and proposed population sizes are checked against the minimum row count of the built-in donor policy and each ensemble variant, so an impossible shrink is refused before it can strand a later `ask()`; a partial batch smaller than the current population rotates its target rows across the population and carries the true target indices.

`max_fe` is a soft termination checked between steps, so the generation that crosses the limit finishes and can exceed it. A problem's `hard_max_fe` is checked after planning: a generation whose plan exceeds the remaining hard budget is left unevaluated and no values are returned to `tell()`.

### GA versus DE parts

The two algorithms share kind modules but accept different roles at assembly. Passing a component of the wrong role raises a `ConfigurationError`.

| Part | `sl.algorithm.GA` | `sl.algorithm.DE` / `EnsembleDE` |
|---|---|---|
| `sl.crossover.Binomial`, `Exponential`, `NoCrossover` | Accepted as ordinary one-child `Crossover` operators when the GA is configured for one child per pair | Required shape: two parents, one child |
| `sl.mutation.*` | Required through `mutation=` | Not a DE part; refused by the DE slots |
| `sl.parent_selection.*` | Required through `parent_selection=` | Not a DE part |
| `sl.algorithm.de.Base` policies | Not accepted | Required through `base=` on `DE` and on each `Variant` |
| `sl.algorithm.de.Control` policies | Not accepted | Optional through `control=` |
| `sl.algorithm.de.Replacement` | Not accepted | `replacement=` on `DE` and `EnsembleDE` |
| `sl.algorithm.de.MutantRepair` | Not accepted | Optional `mutant_repair=` before crossover |
| `sl.algorithm.de.Allocation` and `Variant` | Not accepted | Constructor inputs of `EnsembleDE` |
| `sl.algorithm.DuplicateElimination` | Optional GA part | Not accepted by DE |
| `sl.survivor_selection.Truncation` | Applied to every combined parent/offspring pool; `first_child=n_parents` | Applied only on overflow; `first_child=None` |
| `sl.repair.Repair` parts | Through `Optimizer(repair=...)` | Through `Optimizer(repair=...)` at the ask exit, and optionally as `mutant_repair` before crossover |
| `population_size` runtime parameter | Supported and schedulable | Supported on `DE`, `EnsembleDE`, and `GDE3`; schedulable through `ParameterSchedule` |

### jDE

```python
import saealib as sl

jde = sl.algorithm.DE(
    sl.algorithm.de.RandomBase(),
    1,
    sl.crossover.Binomial(),
    control=sl.algorithm.de.JDEControl(tau_f=0.1, tau_cr=0.1),
)
result = sl.minimize(
    sl.benchmarks.sphere(n_var=4),
    strategy=sl.strategy.Direct(algorithm=jde),
    max_fe=48,
    pop_size=8,
    seed=0,
)
print(result.f[0])
```

`JDEControl` is stateless. Each target reads `F` and `CR` from its row, using `0.5` and `0.9` when the row has no value. Independently per target, a uniform draw below `tau_f` redraws `F` from `U[0.1, 1.0]`, and a uniform draw below `tau_cr` redraws `CR` from `U[0, 1]`. The sampled values travel on the child rows, so an accepted child keeps its sampled values and a rejected child leaves the parent's stored values unchanged.

### JADE

```python
import saealib as sl

jade = sl.algorithm.DE(
    sl.algorithm.de.CurrentToPBestBase(p=0.1),
    1,
    sl.crossover.Binomial(),
    control=sl.algorithm.de.JADEControl(c=0.1),
    replaced_archive=1.0,
)
result = sl.minimize(
    sl.benchmarks.sphere(n_var=4),
    strategy=sl.strategy.Direct(algorithm=jade),
    max_fe=48,
    pop_size=8,
    seed=0,
)
print(result.f[0])
```

`JADEControl(c=0.1)` starts with `mu_f = mu_cr = 0.5`. It draws `CR` from `Normal(mu_cr, 0.1)` clipped to `[0, 1]` and `F` from `Cauchy(mu_f, 0.1)`, truncating values above `1` and redrawing non-positive values. Only accepted children that are strictly better than their targets under the comparator count as successes. `mu_cr` updates from the arithmetic mean of successful rates and `mu_f` from the Lehmer mean of successful scales, with learning rate `c`. Ties and rejected children do not update the means. `CurrentToPBestBase` supplies the JADE donor and uses the archive for the second difference row through `replaced_archive=1.0`.

The JADE example above is a tuned recipe rather than a literal copy of the paper's experimental settings: it uses `p=0.1` and no `mutant_repair`, while the JADE paper's experiments use `p=0.05` and midpoint repair of out-of-bounds values.

### SHADE

```python
import saealib as sl

shade = sl.algorithm.DE(
    sl.algorithm.de.CurrentToPBestBase(p=0.1, random_p=True),
    1,
    sl.crossover.Binomial(),
    control=sl.algorithm.de.SHADEControl(memory_size=6),
    mutant_repair=sl.algorithm.de.MidpointToParentMutantRepair(),
    replaced_archive=1.0,
)
result = sl.minimize(
    sl.benchmarks.sphere(n_var=4),
    strategy=sl.strategy.Direct(algorithm=shade),
    max_fe=48,
    pop_size=8,
    seed=0,
)
print(result.f[0])
```

`SHADEControl(memory_size=100, terminal_cr=False)` stores `memory_size` pairs of `F` and `CR` values initialized to `0.5`, plus a cyclic memory index. Each child chooses a memory slot uniformly, draws `CR` from `Normal(M_CR, 0.1)` clipped to `[0, 1]`, and draws `F` from `Cauchy(M_F, 0.1)` with values above `1` truncated and non-positive values redrawn from the same slot. With the default `terminal_cr=False`, a generation with strictly improved accepted children updates the next slot with the improvement-weighted arithmetic mean for `CR` and the weighted Lehmer mean for `F`; a generation without success changes neither memory nor the index. With `terminal_cr=True`, both `CR` and `F` use the weighted Lehmer mean, a slot becomes terminal (`NaN` for `CR`) when the selected slot is already terminal or when every successful rate in the generation is zero, and a child selecting a terminal slot gets `CR = 0` without a normal draw. Whenever a generation has successful children, the `F` memory cell is updated with the weighted Lehmer mean even when the `CR` update takes the terminal branch; the memory index still advances after a successful generation.

`CurrentToPBestBase(p=0.1, random_p=True)` opts into per-candidate `p` sampling; the fixed `p` is the default. `MidpointToParentMutantRepair` is an explicit recipe choice, not a default of `SHADEControl`. The default memory update is the SHADE 2013 rule; `terminal_cr=True` selects the SHADE 1.1/L-SHADE terminal rule.

### L-SHADE

```python
import saealib as sl


def lpsr_after_generation(state, *, n_init=8, n_min=4, max_fe=48):
    if state.fe <= n_init:
        return n_init
    ratio = min(1.0, max(0.0, float(state.fe) / float(max_fe)))
    return max(n_min, round(n_init + (n_min - n_init) * ratio))


lshade = sl.algorithm.DE(
    sl.algorithm.de.CurrentToPBestBase(p=0.11),
    1,
    sl.crossover.Binomial(),
    control=sl.algorithm.de.SHADEControl(memory_size=6, terminal_cr=True),
    mutant_repair=sl.algorithm.de.MidpointToParentMutantRepair(),
    replaced_archive=2.6,
    population_size=8,
)
optimizer = sl.Optimizer(
    sl.benchmarks.sphere(n_var=4),
    strategy=sl.strategy.Direct(algorithm=lshade),
    initializer=sl.initializer.LHS(8, 8),
    termination=sl.max_fe(48),
)
with optimizer.create_runtime(seed=0) as runtime:
    runtime.add_controller(
        sl.controller.ParameterSchedule(
            "strategy.algorithm",
            "population_size",
            lpsr_after_generation,
        )
    )
    runtime.run()
    result = runtime.result()
print(result.fe, result.f[0])
```

L-SHADE is not a separate class in saealib. The recipe above combines `SHADEControl(terminal_cr=True)`, `CurrentToPBestBase` with the fixed tuned `p=0.11`, midpoint donor repair, archive capacity 2.6 times the current target population, and `ParameterSchedule` writing `strategy.algorithm.population_size`. The schedule receives the observation when it is created without the `max_fe=` shorthand, holds `n_init` while `state.fe <= n_init`, and computes the linearly reduced integer size from the current evaluation count. The first generation therefore runs at the initial size.

With the current commit-point timing, the schedule writes the next size at the start of the step, `DE.ask()` generates children for a rotated `new_size` target batch of the still larger population, and `DE.tell()` trims the survivors at the end of that step. The worst rows are therefore removed after the next generation's trials are generated rather than before them. The archive capacity follows the shrinking target size. A second difference from the paper schedule is that a strictly improving child removed later by shrink-triggered survivor selection still archives its replaced parent, but `SHADEControl` does not count that filtered child as a success because learning uses the final survivor mask.

### L-SHADE with PreSelection

`PreSelection(n_candidates, n_select, algorithm=lshade)` works with an L-SHADE `DE` recipe whose `population_size` shrinks through `ParameterSchedule`. `PreSelection.check_problem` compares `n_candidates` against `min(current rows, algorithm.population_size)` during a run and against `algorithm.population_size` when current rows are not yet known, so `n_candidates` must not exceed the smallest target population in the schedule. A schedule step that would shrink `population_size` below `n_candidates` is refused at the commit point with the usual rejection policy (a warning keeping the published value by default, or `ReplacementRejectedError` with `on_rejection="stop"`), and a configuration with `population_size < n_candidates` is refused during preparation before any evaluation. Keep `n_candidates` at or below the schedule's minimum population size, or use a larger `n_min`.

### CoDE-style ensemble

```python
import saealib as sl

code = sl.algorithm.EnsembleDE(
    variants=[
        sl.algorithm.de.Variant(
            sl.algorithm.de.RandomBase(),
            1,
            sl.crossover.Binomial(),
            control=sl.algorithm.de.CoDEControl(),
        ),
        sl.algorithm.de.Variant(
            sl.algorithm.de.RandomBase(first_scale_random=True),
            2,
            sl.crossover.Binomial(),
            control=sl.algorithm.de.CoDEControl(),
        ),
        sl.algorithm.de.Variant(
            sl.algorithm.de.CurrentToRandomBase(),
            1,
            sl.crossover.NoCrossover(),
            control=sl.algorithm.de.CoDEControl(),
        ),
    ],
    allocation=sl.algorithm.de.CoDEAllocation(),
)
result = sl.minimize(
    sl.benchmarks.sphere(n_var=4),
    strategy=sl.strategy.Direct(algorithm=code),
    max_fe=48,
    pop_size=8,
    seed=0,
)
print(result.f[0])
```

`CoDEAllocation` tries every configured variant for every parent in variant-major order, so `n` parents and `k` variants produce `n * k` children. Its `learn` is a no-op. `CoDEControl` samples one of the fixed parameter pairs `(F=1.0, CR=0.1)`, `(F=1.0, CR=0.9)`, and `(F=0.8, CR=0.2)` uniformly per child; attach a separate `CoDEControl` instance to each variant to pair each strategy with its own random setting. `RandomBase(first_scale_random=True)` scales the first difference pair by an independent uniform draw, and `CurrentToRandomBase` with `NoCrossover` implements the current-to-random trial without binomial crossover.

`EnsembleDE` compares all children of one target with the comparator and forwards only the best child per target to the shared replacement. For a multi-objective target with several incomparable children, only one child is kept rather than appending all incomparable rows. CoDE uses the ask-exit clipping path rather than post-trial reflection; a configured `mutant_repair` acts on donors before crossover. Because a CoDE generation produces `n * k` children, a soft `max_fe` limit can be exceeded by that whole generation.

### SaDE-style ensemble

```python
import saealib as sl

lpa = 5
sade = sl.algorithm.EnsembleDE(
    variants=[
        sl.algorithm.de.Variant(
            sl.algorithm.de.RandomBase(),
            1,
            sl.crossover.Binomial(),
            control=sl.algorithm.de.SaDEControl(learning_period=lpa),
        ),
        sl.algorithm.de.Variant(
            sl.algorithm.de.CurrentToBestBase(),
            2,
            sl.crossover.Binomial(),
            control=sl.algorithm.de.SaDEControl(learning_period=lpa),
        ),
        sl.algorithm.de.Variant(
            sl.algorithm.de.RandomBase(),
            2,
            sl.crossover.Binomial(),
            control=sl.algorithm.de.SaDEControl(learning_period=lpa),
        ),
        sl.algorithm.de.Variant(
            sl.algorithm.de.CurrentToRandomBase(),
            1,
            sl.crossover.NoCrossover(),
            control=sl.algorithm.de.SaDEControl(learning_period=lpa),
        ),
    ],
    allocation=sl.algorithm.de.SaDEAllocation(learning_period=lpa),
)
result = sl.minimize(
    sl.benchmarks.sphere(n_var=4),
    strategy=sl.strategy.Direct(algorithm=sade),
    max_fe=48,
    pop_size=8,
    seed=0,
)
print(result.f[0])
```

`SaDEAllocation(learning_period=50)` assigns one variant to each parent. Probabilities stay uniform for the first `learning_period` generations; after a full window they follow each variant's success rate (successes and failures) over the sliding window of `learning_period` generations, with a `0.01` floor added to every rate before normalization. A child present in the returned population counts as a success. Variants are assigned with stochastic universal selection using one uniform pointer per generation.

Each variant needs its own `SaDEControl(learning_period=50)` instance. It draws `F` from `Normal(0.5, 0.3)` clipped to `[0, 1]` and `CR` from `Normal(median_cr, 0.1)` clipped to `[0, 1]`, with `median_cr` starting at `0.5`. It records the accepted children's `CR` values per active generation; `learning_period` counts active generations where the variant had trials assigned, not wall-clock generations. After a full learning-period window, `median_cr` becomes the median of the recorded successful rates from that window, while an empty successful window keeps the previous median. Failed or unaccepted children are not recorded. A variant that receives no children in a generation is not trained for that generation and does not advance its window.

The canonical four-variant recipe uses `DE/rand/1/bin`, `DE/rand-to-best/2/bin` (`CurrentToBestBase` with `n_differences=2`), `DE/rand/2/bin`, and `DE/current-to-rand/1` (`CurrentToRandomBase` with `NoCrossover`). Several paper differences and limits are explicit: Qin et al. (2009) redraw out-of-range `CR` draws (Table II) but use the normal `F` draw directly, whereas saealib `SaDEControl` clips both `F` and `CR` to `[0, 1]` rather than redrawing `CR`, and out-of-bounds trial solutions are handled by the optimizer's repair parts and ask-exit clipping rather than by random reinitialization. The current-to-random variant still samples and records `CR` although `NoCrossover` ignores it. `EnsembleDE` also forwards only the best child per target to replacement, so multi-objective targets do not expand several incomparable children. User-provided variants keep their own base, crossover, fixed parameters, or controls; only variants given a `SaDEControl` use the per-strategy median learning.

## Related

- [API reference: Algorithms](../api/algorithms.md)
- [API reference: Operators](../api/operators.md)
- [API reference: Controller](../api/controller.md)
- [GDE3](gde3.md): Multi-objective differential evolution with dominance replacement
- [sl.algorithm.Algorithm](../concepts/search_algorithms/algorithm.md): The `ask()`/`tell()` role and common repair and sizing contracts
- [sl.crossover.Crossover](../concepts/search_algorithms/crossover.md): Two-parent crossover rules and the shared one-child DE crossovers
- [sl.survivor_selection.SurvivorSelection](../concepts/search_algorithms/survivor_selection.md): Survivor selection role and GA versus DE pool handling
- [Comparators](../concepts/problem_and_ranking/comparators.md): Direction, constraint rules, and multi-objective ranking
- [Constraints and violation aggregation](../concepts/problem_and_ranking/constraints.md): Repair parts and the violation aggregator used by `cv`
- [sl.strategy.OptimizationStrategy](../concepts/execution_and_evaluation/strategies.md): Strategies that evaluate DE children, including `Direct`

## References

- {py:class}`sl.algorithm.DE`
- {py:class}`sl.algorithm.EnsembleDE`
- {py:class}`sl.algorithm.de.Base`
- {py:class}`sl.algorithm.de.RandomBase`
- {py:class}`sl.algorithm.de.BestBase`
- {py:class}`sl.algorithm.de.CurrentToBestBase`
- {py:class}`sl.algorithm.de.CurrentToPBestBase`
- {py:class}`sl.algorithm.de.RandomToBestBase`
- {py:class}`sl.algorithm.de.CurrentToRandomBase`
- {py:class}`sl.algorithm.de.Control`
- {py:class}`sl.algorithm.de.JDEControl`
- {py:class}`sl.algorithm.de.JADEControl`
- {py:class}`sl.algorithm.de.SHADEControl`
- {py:class}`sl.algorithm.de.CoDEControl`
- {py:class}`sl.algorithm.de.SaDEControl`
- {py:class}`sl.algorithm.de.Replacement`
- {py:class}`sl.algorithm.de.OneToOneReplacement`
- {py:class}`sl.algorithm.de.DominanceReplacement`
- {py:class}`sl.algorithm.de.MutantRepair`
- {py:class}`sl.algorithm.de.MidpointToParentMutantRepair`
- {py:class}`sl.algorithm.de.Allocation`
- {py:class}`sl.algorithm.de.CoDEAllocation`
- {py:class}`sl.algorithm.de.SaDEAllocation`
- {py:class}`sl.algorithm.de.Variant`
- {py:class}`sl.crossover.Binomial`
- {py:class}`sl.crossover.Exponential`
- {py:class}`sl.crossover.NoCrossover`
- [Full bibliography](../references.md)
