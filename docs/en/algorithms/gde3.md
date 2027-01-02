---
primary_layer: layer2
related_layers: []
page_type: concept
---

# GDE3 (Generalized Differential Evolution 3)

GDE3 is a multi-objective differential-evolution configuration that replaces the greedy one-to-one step with Pareto dominance replacement and keeps non-dominated extra children until survivor selection trims the population.
In saealib, `sl.algorithm.GDE3` is a thin subclass of `sl.algorithm.DE` that fixes the dominance replacement and supplies the usual DE/rand/1/bin donor and crossover defaults.

## Overview

Each generation of GDE3 generates one DE/rand/1/bin trial child per target vector. A trial child replaces its target only when it Pareto-dominates the target under the comparator's feasibility tiers; a dominated child is discarded. When the child and target are mutually non-dominated, including equal objective vectors, both rows stay in the pool and the extra child is placed after the parent positions. If the pool is larger than the target population size, survivor selection trims it. With the default multi-objective comparator (`sl.comparator.NSGA2` when `n_obj > 1`), `sl.survivor_selection.Truncation` selects by non-dominated rank and crowding distance {cite}`deb2002nsga2`.

## Pseudocode

```{prf:algorithm} GDE3
:label: alg-gde3

**Inputs** objective and constraints, initial population $P_0$, target size $N$, scale $F$, crossover rate $CR$
**Output** final population after the termination condition is met

1. Evaluate the initial population and rank the rows with the run comparator
2. For each generation, generate one DE/rand/1/bin trial child per target row
3. Evaluate every trial child
4. For each target-child pair, compare feasibility tiers and then strict Pareto dominance
5. Replace the target with the child if the child dominates, discard the child if the target dominates, and keep both rows if neither dominates
6. If the replacement pool has more rows than $N$, select $N$ survivors with `survivor_selection`
7. Repeat until the termination condition is reached
```

## Flowchart

```{mermaid}
flowchart TD
    INIT["Initializer<br/>Generate and evaluate initial population P0<br/>(L1)"] --> GEN
    subgraph GEN["One generation (sl.strategy.Direct.step)"]
        direction TB
        ASK["GDE3.ask()<br/>RandomBase -> Midpoint repair if configured -> Binomial crossover<br/>(L2)"] --> EVAL["True evaluation of trial children<br/>(L3)"]
        EVAL --> TELL["GDE3.tell()<br/>DominanceReplacement -> archive update -> overflow Truncation<br/>(L4-L6)"]
    end
    GEN --> TERM{"Termination condition<br/>reached?"}
    TERM -- "Not yet (L7)" --> GEN
    TERM -- "Reached" --> RESULT(["Final population and Pareto front"])
```

## Configuration in saealib

| Role | saealib implementation | Corresponding step |
|---|---|---|
| Search algorithm | `sl.algorithm.GDE3` (`ask()` builds DE/rand/1/bin children; `tell()` applies dominance replacement and overflow selection) | L2-L6 |
| Base policy | `sl.algorithm.de.RandomBase()` by default; another `Base` can be passed through `base=` | L2 |
| Crossover | `sl.crossover.Binomial(rate=0.9)` by default; another two-parent, one-child crossover can be passed through `crossover=` | L2 |
| Parameter control | `control=` with `JDEControl`, `JADEControl`, `SHADEControl`, `CoDEControl`, or `SaDEControl`; `None` uses fixed `F` and crossover rate | L2 |
| Replacement | `sl.algorithm.de.DominanceReplacement()` fixed by `GDE3` | L4-L5 |
| Survivor selection | `sl.survivor_selection.Truncation()` by default, applied only when the pool exceeds the target size | L6 |
| Mutant repair | Optional `mutant_repair=` before crossover | L2 |
| Evaluation strategy | `sl.strategy.Direct` (no surrogate involved) | L3 |

```python
import saealib as sl

problem = sl.benchmarks.zdt1(n_var=4)
gde3 = sl.algorithm.GDE3(
    F=0.5,
    crossover=sl.crossover.Binomial(rate=0.9),
)
result = sl.minimize(
    problem,
    strategy=sl.strategy.Direct(algorithm=gde3),
    max_fe=48,
    pop_size=8,
    seed=0,
)
_, pareto_f = result.front()
print(result.fe, len(pareto_f))
```

The default comparator for a multi-objective problem is `sl.comparator.NSGA2`, so survivor selection uses non-dominated rank and crowding distance without an extra comparator argument.

## Differences from the source

- **Strict Pareto dominance replacement**: a child replaces its target only when it strictly dominates the target within the comparator's feasibility tier. Equal objective vectors are mutually non-dominated, so both rows stay in the pool and the excess is resolved by survivor selection. A dominated child is discarded.
- **Feasibility tiers first**: infeasible, lower-tier rows do not replace a feasible target under the Pareto test. Constraints and maximization are decided by the run comparator and its constraint rule, not by raw objective values.
- **Overflow-only survivor selection**: `GDE3` keeps parent positions for targets that remain and appends non-dominated extra children after them. `survivor_selection` is called only when the resulting pool is larger than the target size, with `first_child=None` because the pool is a replacement result rather than a fixed parents-then-children layout.
- **GDE3-specific options**: `GDE3` fixes `replacement=DominanceReplacement()`. It has no `parent_selection`, `mutation`, or replacement argument; its other keyword options match `DE`.
- **Integer and categorical variables**: integer variables are varied as continuous values and rounded at the ask exit; categorical problems are refused.

## Parameters and variants

`sl.algorithm.GDE3(base=None, n_differences=1, crossover=None, *, F=None, control=None, survivor_selection=None, mutant_repair=None, replaced_archive=0, population_size=None)`.

| Parameter | Default | Behavior |
|---|---|---|
| `base` | `RandomBase()` | Donor policy; the default gives the `DE/rand/1` part |
| `n_differences` | `1` | Number of difference pairs |
| `crossover` | `Binomial()` | Two-parent, one-child crossover; the default gives the `bin` part |
| `F` | `None` (resolves to `0.5` without a control) | Fixed finite non-negative scale; omitted with `control` |
| `control` | `None` | Adaptive parameter control; cannot be combined with fixed `F` or a fixed crossover `rate` |
| `survivor_selection` | `Truncation()` | Trims the dominance-replacement pool when it exceeds the target size |
| `mutant_repair` | `None` | `MutantRepair` or `sl.repair.Repair` applied to donors before crossover |
| `replaced_archive` | `0` | Non-negative fraction kept as replaced parents; strict improvement and capacity rules match `DE` |
| `population_size` | `None` | Optional positive integer runtime population size; growth is refused at the commit point (warns by default, raises with `on_rejection="stop"`), impossible shrinking is refused, and lingering rows trim at `tell()` |

Repair follows the same order as [Differential Evolution](differential_evolution.md): base donor, optional `mutant_repair` before crossover, crossover, then optimizer `repair=` parts and final clipping/rounding once at the outermost `ask()` exit. `GDE3` fixes the replacement policy to `DominanceReplacement`; to mix dominance replacement with custom allocation or variants, configure `sl.algorithm.EnsembleDE(..., replacement=sl.algorithm.de.DominanceReplacement())`, which keeps its best single child per target rather than keeping all non-dominated children.

## Related

- [API reference: Algorithms](../api/algorithms.md)
- [Differential Evolution](differential_evolution.md): Shared DE parts, donor policies, crossover, repair order, sizing, and GA versus DE parts
- [sl.algorithm.Algorithm](../concepts/search_algorithms/algorithm.md): The `ask()`/`tell()` role and common repair and sizing contracts
- [Comparators](../concepts/problem_and_ranking/comparators.md): `sl.comparator.NSGA2`, `sl.comparator.Pareto`, and constraint rules
- [NonDominatedSorting](../concepts/problem_and_ranking/nondominated_sorting.md): Non-dominated ranking used by the default comparator
- [sl.survivor_selection.SurvivorSelection](../concepts/search_algorithms/survivor_selection.md): Overflow selection and `first_child` handling
- [sl.crossover.Crossover](../concepts/search_algorithms/crossover.md): `sl.crossover.Binomial` and other one-child crossovers

## References

- {py:class}`sl.algorithm.GDE3`
- {py:class}`sl.algorithm.de.DominanceReplacement`
- {py:class}`sl.algorithm.de.OneToOneReplacement`
- {py:class}`sl.algorithm.de.RandomBase`
- {py:class}`sl.crossover.Binomial`
- {py:class}`sl.survivor_selection.Truncation`
- [Full bibliography](../references.md)
