---
primary_layer: layer3
related_layers: [layer2, layer4]
page_type: guide
---

# Add a custom component to an existing contract

This page assumes that you are implementing a replacement that fits an existing component role.
:::{admonition} What you'll be able to do
:class: tip

By the end of this page, you'll be able to choose an extension point, verify its minimal contract, register the component, and test it.
:::

See [Extension guidelines](../concepts/extension_guidelines.md) for the extension-point categories. If you need a new controller or replacement behavior, continue to [Framework extensions](../framework/extensions.md).

The import policy is collected in [Canonical Imports](../api/imports.md).

## Choose an extension point

If changing a built-in component's settings is enough, use [Swapping built-in components](component_swap.md) or [Hooks](interface_hooks.md).
When you need new search, prediction, evaluation, or generation logic, choose the component with the corresponding role.

| Change | Extension point | Minimal implementation boundary |
|---|---|---|
| Generate candidates and update the working population | `sl.algorithm.Algorithm` | `ask(population, archive, *, n_offspring, comparator)` and `tell(population, offspring, feedback, *, comparator)` |
| Predicted values to candidate scores | `sl.acquisition.AcquisitionFunction` | `accepts`, `quantities`, and `requires_uncertainty`, and `prepare()` and `evaluate()`, or `sl.acquisition.PointwiseAcquisition.compute_reference()` and `score()` |
| Prediction model | `sl.surrogate.Surrogate` | `fit()` and `predict()` returning `SurrogatePrediction` |
| Training data | `sl.surrogate.training_set.TrainingSet` | `target_kind`, which states what `train_y` holds, and `build()` returning `TrainingData` |
| Evaluation backend | `sl.evaluator.Evaluator` | `evaluate_batch(x, problem) -> EvaluationResult` |
| Violation aggregation into `cv` | `sl.problem.ViolationAggregator` | `aggregate(violations, x, g)` |
| Candidate repair before bounds clipping and rounding | `sl.repair.Repair` | `repair(x, *, constraints, lb, ub)` |
| Step proposal and result application | `sl.strategy.OptimizationStrategy` | `propose()` returning `Proposal`, `apply_results()` updating the working population |
| Initial candidates of step 0 | `sl.initializer.Initializer` | `initial_candidates(population, archive, *, limit) -> Population` |
| A runtime decision rule | `sl.controller.Controller` | `decide(observation)` returning `SetParameter` / `ReplaceComponent` commands |

Check the exact required methods for each role in the [Algorithm concept](../concepts/search_algorithms/algorithm.md), [Surrogate concept](../concepts/surrogate_modeling/surrogate.md), [Acquisition concept](../concepts/surrogate_modeling/acquisition_functions.md), [Strategy concept](../concepts/execution_and_evaluation/strategies.md), and [Evaluation reference](../api/evaluation.md).
Similar names do not imply identical contracts, so a method from another component cannot be reused without checking the boundary.

## Check the minimal contract

Before implementing the component, inspect the methods on the base class and the attributes read at runtime.
`sl.algorithm.Algorithm.ask()` receives the working population and archive and returns a candidate `Population`; its `tell()` updates the working population in place from `offspring` and `FeedbackResult`.
`sl.surrogate.Surrogate` receives arrays and returns a `SurrogatePrediction` built from `PredictedQuantity` values.
`sl.evaluator.Evaluator.evaluate_batch(x, problem)` returns an `EvaluationResult` in request order; the runtime assigns candidate IDs to requests, and provided result `candidate_ids` must match the request's IDs in order.

Components subclass `Component`; the run binds the reserved `rng` and `problem` attributes and uses `pending` for changes held until a commit point.
Pass through `Optimizer` constructor arguments, or replace a component at runtime with `ReplaceComponent`.
When porting a 0.1.0 component, the 0.1.0 role signatures and their 0.2.0b1 replacements are listed under {ref}`Role method arguments <role-method-arguments>`. An initializer implements `initial_candidates(...)`; an initializer that defines only the old 0.1.0 `initialize(self, provider, problem)` hook does not run and raises `NotImplementedError` naming the replacement.

For a default that means "not given", use `None` or an `enum` member, not `object()`; see "Construction time and use time" in [Component](../framework/component.md).

## Extend an Evaluator

This example replaces the evaluation step with a custom synchronous Evaluator.
The implementation boundary is `evaluate_batch(x, problem) -> EvaluationResult`.

```python
import numpy as np
import saealib as sl


class BatchSphereEvaluator(sl.evaluator.Evaluator):
    def evaluate_batch(self, x, problem):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        values = np.sum(x**2, axis=1)
        return sl.evaluator.EvaluationResult(
            f=values[:, None],
            g=np.empty((len(x), 0)),
        )
```

Pass a custom Evaluator to `Optimizer.create_runtime(evaluator=...)`.
`EvaluationResult` carries raw `f` and `g` only; it has no `cv` field, because the runtime derives `cv` with the optimizer's violation aggregator.
`EvaluationResult` validates the number of rows and the array shapes.
For non-vector Genomes, define the payload passed to the evaluation function with `EvaluationAdapter`.

## Register or compose the component

Pass a component instance directly to the `Optimizer` constructor (`algorithm=`, `surrogate=`, `acquisition=`, `initializer=`, `strategy=`, `termination=`, `comparator=`, `repair=`, `violation_aggregator=`) or to `create_runtime(evaluator=...)`.
Add `@register()` and register the class with the Registry only when a configuration file or preset constructs it by name.

```python
import saealib as sl
import numpy as np


@sl.register()
class NamedBatchSphereEvaluator(BatchSphereEvaluator):
    pass


problem = sl.Problem(
    lambda x: np.sum(x**2),
    dim=3,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-5.0] * 3,
    ub=[5.0] * 3,
)
optimizer = sl.Optimizer(problem, termination=sl.max_fe(12))
with optimizer.create_runtime(
    seed=0, evaluator=NamedBatchSphereEvaluator()
) as runtime:
    runtime.run()
    result = runtime.result()
print(result.fe)
```

The `Problem` objective is still evaluated by `Problem.evaluate_batch` unless a custom evaluator calls it or replaces the evaluation logic.
Validate a configuration with `optimizer.validate()` and inspect all findings with `optimizer.diagnose()`.

## Add a minimal test

Start with a small unit test that fixes the shapes and values returned by `evaluate_batch()`.
Then run a short optimization with `Optimizer.create_runtime(evaluator=...)` and check validation and the execution path.
Listing abstract base classes and changing the execution framework are outside this guide; see the relevant API reference or framework-extension documentation.

(port-operators-to-native-saealib-code)=
## Port external operators to native saealib components

Wrapping an external operator with a [pymoo adapter](external_libraries.md) keeps a runtime dependency on that library.
The pymoo adapters already preserve population-level vectorization in `sl.algorithm.GA`'s default batch mode, calling the wrapped operator once for the whole batch or gated subset, so porting is not normally needed to remove per-item calling overhead.
Port an operator when you want to remove the runtime dependency, or when its logic should be directly auditable and citable as native saealib code for a software paper.
The core logic usually stays the same; the main changes are adapting the array shape where necessary and using saealib's RNG.

The one detail that is easy to get wrong when porting is *where* the individual-level probability gate lives.
saealib's `sl.algorithm.GA` checks `sl.crossover.Crossover.prob` itself and passes only gated parent groups to `crossover_batch()`, but `sl.mutation.Mutation.mutate_batch()` must draw one `self.prob` gate per row and leave ungated rows unchanged.
Both pymoo's built-in mutations and DEAP's `toolbox.mutate()` (gated externally by `algorithms.varAnd`'s `mutpb`) leave this gate outside the operator, so a ported mutation usually needs a gate array that the original code did not have.

### Port from pymoo

A custom pymoo `sl.mutation.Mutation` typically vectorizes over the whole batch `X` (shape `(n_individuals, dim)`):

```python
import numpy as np
from pymoo.core.mutation import Mutation as PymooMutationBase


class MyPymooMutation(PymooMutationBase):
    def __init__(self, sigma=1.0):
        super().__init__()
        self.sigma = sigma

    def _do(self, problem, X, random_state=None, **kwargs):
        rng = random_state if random_state is not None else np.random.default_rng()
        Xp = X.copy()
        mask = rng.random(Xp.shape) < 0.5
        Xp[mask] += rng.normal(0, self.sigma, size=Xp.shape)[mask]
        return Xp
```

Ported to a native saealib `sl.mutation.Mutation`, the batch axis stays in place.
The `_do()` body maps almost directly to `mutate_batch()`; the main addition is saealib's per-row `prob` gate:

```python
import numpy as np
import saealib as sl


class MyMutation(sl.mutation.Mutation):
    def __init__(self, prob=1.0, *, sigma=1.0, prob_var=0.5):
        self.prob = prob
        self.sigma = sigma
        self.prob_var = prob_var

    def mutate_batch(self, candidates_batch, mutate_range, rng=None):
        rng = rng if rng is not None else self.rng
        candidates_batch = np.asarray(candidates_batch, dtype=float)
        n, dim = candidates_batch.shape
        gate = rng.random(n) < self.prob
        result = candidates_batch.copy()
        if not np.any(gate):
            return result

        selected = result[gate]
        mask = rng.random((len(selected), dim)) < self.prob_var
        noise = rng.normal(0, self.sigma, size=selected.shape)
        selected[mask] += noise[mask]
        result[gate] = selected
        return result
```

### Port from DEAP

DEAP operators work on one individual or parent pair at a time, so a native saealib port must add and vectorize over a leading batch axis.
A custom crossover:

```python
import random


def my_cx(ind1, ind2, swap_rate=0.5):
    for i in range(len(ind1)):
        if random.random() < swap_rate:
            ind1[i], ind2[i] = ind2[i], ind1[i]
    return ind1, ind2
```

becomes a native `sl.crossover.Crossover` by vectorizing over both the parent pairs and dimensions.
It also replaces `random.random()` with the `rng` saealib passes in, dropping DEAP's implicit global RNG state in favor of saealib's per-run `np.random.Generator` (kept reproducible via `optimizer.create_runtime(seed=...)`):

```python
import numpy as np
import saealib as sl


class MyCrossover(sl.crossover.Crossover):
    def __init__(self, prob, swap_rate=0.5):
        self.prob = prob
        self.swap_rate = swap_rate

    def crossover_batch(self, parents_batch, bounds=None, rng=None):
        rng = rng if rng is not None else self.rng
        n_pair, _, dim = parents_batch.shape
        p1, p2 = parents_batch[:, 0, :], parents_batch[:, 1, :]
        mask = rng.random((n_pair, dim)) < self.swap_rate
        c1 = np.where(mask, p2, p1)
        c2 = np.where(mask, p1, p2)
        return np.stack((c1, c2), axis=1)
```

`toolbox.mate` is gated externally by `varAnd`'s `cxpb`, matching saealib's `sl.algorithm.GA`, so — unlike mutation — no extra gate is needed here.

### Port an Algorithm and Problem

Porting a whole search algorithm (survival selection, archive management, index-coupled state such as DE) is not a mechanical rewrite in the same way: it means reimplementing `sl.algorithm.Algorithm.ask()`/`tell()` from scratch. For pymoo specifically, the engine-mode `sl.algorithm.Pymoo` adapter described in [Integrating External Libraries](external_libraries.md) covers this case without a rewrite; for other libraries, see [sl.algorithm.Algorithm](../concepts/search_algorithms/algorithm.md) for what a native `sl.algorithm.Algorithm` subclass needs to implement.

## Separate component responsibilities

When extending an existing role, define the component's responsibility and state boundary first.

| Component | Main responsibility | State boundary |
|---|---|---|
| `sl.algorithm.Algorithm` | Generate candidates and update the working population | Working `Population`/`Archive`, `FeedbackResult` |
| Operator | Crossover, mutation, parent selection, and survivor selection | Candidate arrays and RNG passed by the Algorithm |
| `sl.surrogate.Surrogate` | Fit and predict with the prediction model | Training arrays from the Archive and `SurrogatePrediction` |
| `sl.strategy.OptimizationStrategy` | Proposal, evaluation plan, and result application | `Proposal` and `ProposalResults` with working collections |
| `sl.evaluator.Evaluator` | Evaluate candidates | `EvaluationRequest` and raw `EvaluationResult` (`f`, `g`) |
| `sl.repair.Repair` | Repair one candidate before bounds clipping and rounding | One solution plus the problem's constraints and bounds |
| `sl.problem.ViolationAggregator` | Derive one `cv` per row from constraint values | `(violations, x, g)` arrays for the rows |
| `sl.initializer.Initializer` | Propose step-0 rows | Candidate `Population` rows and `Progress` |

A custom Algorithm, Evaluator, Repair, or violation aggregator never calls internal runtime helpers: the runtime calls them at the documented boundaries.
Check the role and built-in implementation on the relevant concept page before implementing each component.
`sl.algorithm.Algorithm.ask()`/`tell()`, `sl.strategy.OptimizationStrategy.propose()`/`apply_results()`, and `sl.evaluator.Evaluator.evaluate_batch()` are different boundaries.

## Implementation and validation

1. Check the data formats returned by `Problem` and `SearchSpace`.
2. Obtain dependent components from the public namespaces.
3. Implement the component's role methods without mutating published collections.
4. Assemble it with the `Optimizer` constructor or replace a child with `ReplaceComponent`.
5. Check feedback candidate IDs, evaluation provenance, and runtime validation with `optimizer.validate()` and `optimizer.diagnose()`.

For details, see [sl.algorithm.Algorithm](../concepts/search_algorithms/algorithm.md), [sl.strategy.OptimizationStrategy](../concepts/execution_and_evaluation/strategies.md), and [Runtime](../framework/runtime.md).

## Related concepts and reference

- [Evaluator concept](../concepts/execution_and_evaluation/evaluation.md)
- [Extension guidelines](../concepts/extension_guidelines.md)
- [Framework extensions](../framework/extensions.md)
- [Evaluation reference](../api/evaluation.md)
- {py:class}`sl.crossover.Crossover`
- {py:class}`sl.mutation.Mutation`
