---
primary_layer: layer3
page_type: concept
---

# ParentSelection

`sl.algorithm.GA` (`sl.algorithm.GA`) delegates choosing the parent individuals used for crossover from the population to `sl.parent_selection.ParentSelection`, a swappable operator.
To change the selection pressure (how much better individuals are favored), you only need to swap out this `sl.parent_selection.ParentSelection`, not `sl.algorithm.GA` itself.

## ParentSelection's role

`sl.parent_selection.ParentSelection` requires only one method, `select(population, n_pair, n_parents, rng=None, *, comparator)`, to be implemented.
It returns the indices of `n_pair` groups of parents, each consisting of `n_parents` individuals, as an array of shape `(n_pair, n_parents)`.

## Built-in ParentSelections

| Class | Parameters | Characteristics |
|---|---|---|
| `sl.parent_selection.Tournament` | `tournament_size` | Randomly draws `tournament_size` individuals and picks the best, repeated `n_pair * n_parents` times {cite}`miller1995tournament` |
| `sl.parent_selection.Sequential` | None | Performs no comparison; simply assigns population indices in order |
| `sl.parent_selection.LinearRank` | None | Selection with a linear rank-based probability derived from rank |
| `sl.parent_selection.Roulette` | None | Single-objective fitness-proportionate selection with direction-aware shifted weights {cite}`blickle1996selection` |
| `sl.parent_selection.Random` | None | Uniform random selection with replacement |

`sl.parent_selection.Tournament` selects the best individual within each tournament by repeating 1-vs-1 comparisons via `comparator.compare_population` {cite}`blickle1996selection`.
`compare_population` applies the comparator's constraint rule to the population and compares rows of one tier with the comparator's `compare`, so it works with every `sl.comparator.Comparator`, including [sl.comparator.SPEA2](../problem_and_ranking/comparators.md) and [sl.comparator.Hypervolume](../problem_and_ranking/comparators.md).

`sl.parent_selection.Sequential` performs no comparison at all, making it the simplest selection scheme, with no notion of selection pressure.
It can be paired with any `sl.comparator.Comparator`.

`sl.parent_selection.LinearRank` converts the rank returned by `comparator.sort_population` into probabilities, rather than using raw fitness.
This lets it compute selection probabilities without numerical issues, even for problems where objective values can be negative or vary wildly in scale.

`sl.parent_selection.Roulette` supports single-objective, feasible populations only.
It multiplies the raw objective values by the comparator's direction, subtracts their minimum, and adds one so every weight is strictly positive; when all scores are equal the weights are uniform.
Multi-objective populations, empty populations, non-finite values, and rows with `cv > 0` are refused with `ValidationError`.
`sl.parent_selection.Random` selects indices uniformly at random with replacement, validates that the population is non-empty and the counts are non-negative integers, and consumes no random draws when either count is zero.

```python
import numpy as np
import saealib as sl

problem = sl.Problem(
    lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-5.0, -5.0],
    ub=[5.0, 5.0],
)

def make_optimizer(parent_selection):
    return sl.Optimizer(
        problem,
        strategy=sl.strategy.Direct(
            algorithm=sl.algorithm.GA(
                crossover=sl.crossover.SBX(prob=0.9, eta=10.0),
                mutation=sl.mutation.Polynomial(prob_var=0.5, eta=10.0),
                parent_selection=parent_selection,
                survivor_selection=sl.survivor_selection.Truncation(),
            )
        ),
        initializer=sl.initializer.LHS(6, 6),
        termination=sl.max_fe(12),
    )

roulette_optimizer = make_optimizer(sl.parent_selection.Roulette())
random_optimizer = make_optimizer(sl.parent_selection.Random())
```

```{note}
`sl.parent_selection.Sequential`, `sl.parent_selection.Roulette`, and `sl.parent_selection.Random` are `@register()`ed, under the registry names `parent_selection.Sequential`, `parent_selection.Roulette`, and `parent_selection.Random`; `sl.parent_selection.Tournament` and `sl.parent_selection.LinearRank` are not yet registered with the Registry.
Keep this difference in mind if you resolve classes from strings via the Registry.
```

## Implementing a custom ParentSelection

If you need a custom selection scheme, subclass `sl.parent_selection.ParentSelection` and implement only `select()`.
The following example is a selection scheme that chooses parents completely at random, with no comparison.

```python
import numpy as np
import saealib as sl


class RandomPairSelection(sl.parent_selection.ParentSelection):
    """A selection scheme that chooses parent individuals completely at random."""

    def select(
        self,
        population,
        n_pair,
        n_parents,
        rng: np.random.Generator | None = None,
        *,
        comparator: sl.comparator.Comparator,
    ):
        rng = self.rng if rng is None else rng
        n_pop = len(population)
        return rng.integers(0, n_pop, size=(n_pair, n_parents))
```

```{note}
`rng` defaults to the generator the run bound to the selection, so a standalone call passes its own generator.
`comparator` is a trailing, keyword-only, required argument the selection borrows; it never stores or copies it.
Both selections take it. The context-dependent hooks take their own named arguments: `sl.evaluation_planner.EvaluationPlanner.plan(candidates, acquisition)`, `sl.surrogate.training_set.TrainingSet.build(archive, population, candidate_x=None, *, comparator=None, feature_encoder=None)`, and `sl.surrogate.manager.SurrogateManager.fit`/`predict` take `population`, `comparator`, and `feature_encoder` as documented on their role pages.
```

A custom scheme that compares candidates through `comparator` builds selection pressure, like `sl.parent_selection.Tournament`.

## Related components

- [sl.algorithm.Algorithm](algorithm.md): How `sl.algorithm.GA` combines `sl.parent_selection.ParentSelection`
- [sl.crossover.Crossover](crossover.md): The operator that receives the parents chosen by `sl.parent_selection.ParentSelection`
- [sl.comparator.Comparator](../problem_and_ranking/comparators.md): Used by `sl.parent_selection.Tournament`/`sl.parent_selection.LinearRank` to compare individuals

## References

- {py:class}`sl.parent_selection.ParentSelection`
- {py:class}`saealib.parent_selection.Tournament`
- {py:class}`saealib.parent_selection.Sequential`
- {py:class}`saealib.parent_selection.LinearRank`
- {py:class}`saealib.parent_selection.Roulette`
- {py:class}`saealib.parent_selection.Random`
