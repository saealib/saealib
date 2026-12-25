---
primary_layer: layer3
page_type: concept
---

# ParentSelection

`GA` (`saealib.GA`) delegates choosing the parent individuals used for crossover from the population to `ParentSelection`, a swappable operator.
To change the selection pressure (how much better individuals are favored), you only need to swap out this `ParentSelection`, not `GA` itself.

## ParentSelection's role

`ParentSelection` requires only one method, `select(population, n_pair, n_parents, rng=None, *, comparator)`, to be implemented.
It returns the indices of `n_pair` groups of parents, each consisting of `n_parents` individuals, as an array of shape `(n_pair, n_parents)`.

## Built-in ParentSelections

| Class | Parameters | Characteristics |
|---|---|---|
| `TournamentSelection` | `tournament_size` | Randomly draws `tournament_size` individuals and picks the best, repeated `n_pair * n_parents` times {cite}`miller1995tournament` |
| `SequentialSelection` | None | Performs no comparison; simply assigns population indices in order |
| `LinearRankSelection` | None | Selection with a linear rank-based probability derived from rank |

`TournamentSelection` selects the best individual within each tournament by repeating 1-vs-1 comparisons via `comparator.compare_population` {cite}`blickle1996selection`.
`compare_population` applies the comparator's constraint rule to the population and compares rows of one tier with the comparator's `compare`, so it works with every `Comparator`, including [SPEA2Comparator](../problem_and_ranking/comparators.md) and [HypervolumeComparator](../problem_and_ranking/comparators.md).

`SequentialSelection` performs no comparison at all, making it the simplest selection scheme, with no notion of selection pressure.
It can be paired with any `Comparator`.

`LinearRankSelection` converts the rank returned by `comparator.sort_population` into probabilities, rather than using raw fitness.
This lets it compute selection probabilities without numerical issues, even for problems where objective values can be negative or vary wildly in scale.

```{note}
Only `SequentialSelection` is currently `@register()`ed; `TournamentSelection`/`LinearRankSelection` are not yet registered with the Registry.
Keep this difference in mind if you resolve classes from strings via the Registry.
```

## Implementing a custom ParentSelection

If you need a custom selection scheme, subclass `ParentSelection` and implement only `select()`.
The following example is a selection scheme that chooses parents completely at random, with no comparison.

```python
import numpy as np
from saealib import Comparator, ParentSelection


class RandomPairSelection(ParentSelection):
    """A selection scheme that chooses parent individuals completely at random."""

    def select(
        self,
        population,
        n_pair,
        n_parents,
        rng: np.random.Generator | None = None,
        *,
        comparator: Comparator,
    ):
        rng = self.rng if rng is None else rng
        n_pop = len(population)
        return rng.integers(0, n_pop, size=(n_pair, n_parents))
```

```{note}
`rng` defaults to the generator the run bound to the selection, so a standalone call passes its own generator.
`comparator` is a trailing, keyword-only, required argument the selection borrows; it never stores or copies it.
Both selections take it. The context-dependent hooks take their own named arguments: `EvaluationPlanner.plan(candidates, acquisition)`, `TrainingSet.build(archive, population, candidate_x=None, *, comparator=None, feature_encoder=None)`, and `SurrogateManager.fit`/`predict` take `population`, `comparator`, `feature_encoder`, and `progress` as documented on their role pages.
```

A custom scheme that compares candidates through `comparator` builds selection pressure, like `TournamentSelection`.

## Related components

- [Algorithm](algorithm.md): How `GA` combines `ParentSelection`
- [Crossover](crossover.md): The operator that receives the parents chosen by `ParentSelection`
- [Comparator](../problem_and_ranking/comparators.md): Used by `TournamentSelection`/`LinearRankSelection` to compare individuals

## References

- {py:class}`saealib.ParentSelection`
- {py:class}`saealib.TournamentSelection`
- {py:class}`saealib.SequentialSelection`
- {py:class}`saealib.LinearRankSelection`
