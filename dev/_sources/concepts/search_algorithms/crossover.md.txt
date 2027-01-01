---
primary_layer: layer3
page_type: concept
---

# Crossover

`GA` (`saealib.GA`) delegates generating offspring from selected parents to `Crossover`, a swappable operator.
To change the crossover scheme, you only need to swap out this `Crossover`, not `GA` itself.

## Crossover's role

`Crossover` requires only one method, `crossover_batch(parents_batch, bounds=None, rng=...)`, to be implemented.
It receives `n_pair` parent groups with shape `(n_pair, n_parents, dim)` and returns their children with shape `(n_pair, n_children, dim)`.
By default, each group contains `n_parents = 2` parents and produces `n_children = 2` children.
To implement a crossover scheme other than 2-parents-2-children, override the `n_parents`/`n_children` class attributes in the subclass.
`bounds` receives the design variables' lower and upper bounds as a `(lb, ub)` tuple, or `None` for unbounded.

The base class derives the convenience method `crossover(parent, bounds=None, rng=...)` from a single-pair call to `crossover_batch()`.
`GA` uses this convenience method under `variation_execution="sequential"`.
Overriding only `crossover()` has no effect in the default batch mode; see [Algorithm](algorithm.md) and the `GA` API reference for `variation_execution`.

The individual-level probability deciding whether crossover is performed at all is judged by `GA`, not inside either crossover method.
In the default batch mode, `GA.ask()` draws the gates and calls `crossover_batch()` on only the gated parent groups; in sequential mode, it calls `crossover()` for each gated group.
Groups that fail the gate simply duplicate the parents as children, so both method implementations can assume crossover is happening.

## Built-in Crossovers

| Class | Parameters | Characteristics |
|---|---|---|
| `CrossoverBLXAlpha` | `prob, alpha` | BLX-α crossover (introduced by Eshelman & Schaffer, 1993). Larger `alpha` lets children spread further outside the parents' value range |
| `CrossoverSBX` | `prob, eta, *, prob_var=0.5` | Simulated Binary Crossover {cite}`deb1995sbx`. Automatically switches to the bounded variant when `bounds` is finite. Larger `eta` brings children closer to the parents |
| `CrossoverUniform` | `prob, swap_rate=0.5` | Independently swaps each dimension between parents with probability `swap_rate` (introduced by Syswerda, 1989) |
| `CrossoverOnePoint` | `prob` | One-point crossover |
| `CrossoverTwoPoint` | `prob` | Two-point crossover |
| `CrossoverIntegerSBX` | `prob, eta, *, prob_var=0.5` | Performs the same computation as `CrossoverSBX` {cite}`deb1995sbx` and then rounds to an integer. For integer variables |
| `CrossoverCategorical` | `prob` | Copies each dimension's value directly from one parent or the other, 50/50. For categorical variables |

`prob` is a scalar probability in `[0, 1]`; any real scalar, including `Fraction`, is accepted. `prob_var` and `swap_rate` accept a scalar, a 0-d array, or a per-variable 1-D array with every element in `[0, 1]`; invalid values raise `ValidationError`. Direct subclasses of the base `Crossover` keep their own `prob` semantics; subclasses that inherit a bundled crossover keep its constructor and `SetParameter` checks.

Built-in crossovers protect themselves from out-of-bounds parent values. `CrossoverSBX` and `CrossoverIntegerSBX` clip their inputs to finite bounds, keep their children inside those bounds, and stay finite for fractional `eta`. The other built-ins copy or blend parent values without producing NaN; `CrossoverBLXAlpha` can still produce children outside the bounds, which the optimizer repair and final clipping handle at the ask exit. The pymoo and DEAP crossover adapters clip out-of-bounds parent inputs before calling the wrapped operator and return its children without clipping them, leaving children outside the bounds for the optimizer repair and final clipping at the ask exit.
For problems with only continuous variables, pick one of these and pass it to `GA(crossover=..., ...)`.
The basic decision is: `CrossoverBLXAlpha`/`CrossoverUniform` work well for unconstrained problems, and `CrossoverSBX` when you need crossover that takes advantage of the bounds.

For problems where design variables mix integer and categorical variables, `GA` uses a different `Crossover` instance per variable type.
When you omit `integer_crossover` or `categorical_crossover`, `GA` supplies `CrossoverIntegerSBX` or `CrossoverCategorical`, respectively. Each default operator copies `crossover.prob` at construction. Later assignments and `SetParameter` calls leave these copies unchanged.

For each parent pair, `GA` uses the current `crossover.prob` to make one crossover decision for all variable types. Changing `prob` on a built-in integer or categorical crossover has no effect on that decision. To control the per-variable probability for integer crossover, pass `CrossoverIntegerSBX` with an explicit `prob_var` as `integer_crossover`.

`GA.ask()` splits parent individuals into columns by variable type, applies each `Crossover` only to its corresponding columns, and then reassembles the results.
The default batch mode calls each type's `crossover_batch()` on its columns; sequential mode calls each type's `crossover()` and preserves the earlier per-pair routing and random-number sequence.
Because of this mechanism, if you pass a custom class to `integer_crossover`/`categorical_crossover`, its `n_children`/`n_parents` must match the continuous-variable `crossover` when the problem has that variable type.
A mismatch for an active variable type raises `ConfigurationError`; operators for types absent from the problem are ignored, so a continuous-only problem can use a 3-parent, 1-child crossover such as `PymooCrossover(PCX())` with the default typed operators.

The correspondence between variable types and `Crossover` is determined by [Problem](../problem_and_ranking/problem.md)'s `variables` argument.

```{note}
Only `CrossoverBLXAlpha` is currently `@register()`ed; the other 6 classes are not yet registered with the Registry.
Keep this difference in mind if you resolve classes from strings via the Registry.
```

### External library adapters

`PymooCrossover(operator, *, prob=None, n_parents=None, n_children=None)` wraps an already-constructed [pymoo](https://pymoo.org/) crossover operator (e.g. `SBX()`) so existing pymoo-based research code can be reused unchanged inside `GA`.
`prob`/`n_parents`/`n_children` default to the wrapped operator's own values.

In `GA`'s default batch mode, `PymooCrossover.crossover_batch()` calls the wrapped operator's `_do()` once for the whole gated batch, retaining pymoo's population-level vectorization.
Under `variation_execution="sequential"`, the inherited `crossover()` passes one parent group to that batch implementation, so `_do()` is called once per group, exactly as with a direct `crossover()` call.
Avoiding that per-group overhead for large populations is a primary reason to use the adapter in the default batch mode.
`rng` is forwarded to the wrapped operator via pymoo's own `random_state` parameter, so results stay reproducible under saealib's seeding.

See [Installation](../../getting_started/installation.md) for the `pymoo` extra.

## Extension hooks

If you just want to add post-processing, such as rounding values that fall outside the bounds, you can add it to an existing `Crossover` instance with `with_post(fn)` instead of creating a new subclass.
`with_post` doesn't modify the original instance — it returns a copy with `fn` added.

```python
import numpy as np
from saealib import CrossoverBLXAlpha

base = CrossoverBLXAlpha(prob=1.0, alpha=0.5)


def clip_to_bounds(offspring, parents, rng, ctx=None):
    return np.clip(offspring, -1.0, 1.0)


repaired = base.with_post(clip_to_bounds)
```

`fn`'s signature is `fn(offspring, parents, rng, ctx) -> np.ndarray`, receiving the result of the existing hook (by default an identity function that does nothing) and returning an additional transformation.
Calling `with_post` multiple times chains the hooks in the order called.

In batch mode, `GA` calls `post_crossover_batch(offspring_batch, parents_batch, rng, ctx)`.
Its default implementation calls `post_crossover()` once per parent group, so hooks installed by `with_post()` continue to work.
Override `post_crossover_batch()` when the post-processing itself should be genuinely vectorized; such an override is responsible for composing any `with_post()` hook it needs to retain.

## Implementing a custom Crossover

If you need a custom crossover scheme, subclass `Crossover` and implement `crossover_batch()`.
The following example returns the average of each parent pair as both children.

```python
import numpy as np
from saealib import Crossover


class AverageCrossover(Crossover):
    def __init__(self, prob: float = 1.0):
        super().__init__()
        self.prob = prob

    def crossover_batch(self, parents_batch, bounds=None, rng=None):
        mean = parents_batch.mean(axis=1)
        return np.repeat(mean[:, np.newaxis, :], self.n_children, axis=1)
```

If you want `n_parents`/`n_children` to be something other than 2, or want custom rounding logic that uses `bounds`, override the class attributes and use `bounds` inside `crossover_batch()`.
The inherited `crossover()` automatically handles a single parent group.
An override of `crossover()` alone is only useful when extending an already concrete crossover specifically for `variation_execution="sequential"`.

### Genome-native crossover

`GenomeGA` varies `GenomeBatch` values instead of dense arrays.
A crossover that defines `crossover_genomes(parents, *, n_pair, n_parents, rng=None)` is called instead of `apply()`: `parents` is a `GenomeBatch` with `n_pair` groups of `n_parents` consecutive rows, and the method returns a `GenomeBatch` with one row per child for each group (normally `n_pair * n_children` rows).
Without `crossover_genomes`, `GenomeGA` falls back to `apply(parents, rng=rng)`.
The example uses `PermutationBatch` rows:

```python
import numpy as np
from saealib import Crossover
from saealib.population.genome import PermutationBatch


class ReverseParentsCrossover(Crossover):
    """Swap the two parent rows of every group."""

    def crossover_batch(self, parents_batch, bounds=None, rng=None):
        return parents_batch[:, ::-1, :]

    def crossover_genomes(self, parents, *, n_pair, n_parents, rng=None):
        rows = parents.array.reshape(n_pair, n_parents, -1)[:, ::-1, :]
        return PermutationBatch(rows.reshape(-1, rows.shape[-1]), length=parents.length)


parents = PermutationBatch([[0, 1, 2], [2, 1, 0]], length=3)
children = ReverseParentsCrossover().crossover_genomes(
    parents, n_pair=1, n_parents=2, rng=None
)
print(children.array.tolist())
```

## Related components

- [Algorithm](algorithm.md): How `GA` combines `Crossover`
- [Mutation](mutation.md): The paired operator called next, after crossover
- [ParentSelection](parent_selection.md): The operator that selects the parents passed to `Crossover`
- [Problem](../problem_and_ranking/problem.md): Defining integer and categorical variables, and their correspondence with mixed-variable Crossovers
- [Extension guidelines](../extension_guidelines.md): The general design philosophy behind `with_post`-style hooks

## References

- {py:class}`saealib.Crossover`
- {py:class}`saealib.CrossoverBLXAlpha`
- {py:class}`saealib.CrossoverSBX`
- {py:class}`saealib.CrossoverUniform`
- {py:class}`saealib.CrossoverOnePoint`
- {py:class}`saealib.CrossoverTwoPoint`
- {py:class}`saealib.CrossoverIntegerSBX`
- {py:class}`saealib.CrossoverCategorical`
- {py:class}`saealib.PymooCrossover`
