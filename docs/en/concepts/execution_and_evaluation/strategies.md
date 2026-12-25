---
primary_layer: layer3
related_layers: [layer2]
page_type: concept
---

# OptimizationStrategy

`saealib` delegates the selection of candidates sent for expensive true evaluation to `OptimizationStrategy`.

## OptimizationStrategy's role

A strategy describes each step's proposal and how evaluation results update the working collections.
It implements two role methods:

**`propose(population, archive, *, progress, limit, comparator=None) -> Proposal`**: Builds the candidates, evaluation plan, predictions, and number of generations advanced by one step. The strategy receives the working population and archive for reading and does not modify them here.

**`apply_results(results, population, archive, *, progress, comparator=None) -> None`**: Consumes the delivered `ProposalResults`, including the candidates with true values written, the evaluated/arrived masks, and the final flag, and updates the working population in place.

`completion` declares whether the strategy wants one delivery per plan (`"complete_batch"`) or allows partial delivery of a single-request plan (`"partial_allowed"`).
`supports_async_refill` declares whether the strategy can let a plan outlive the step that proposed it; `SteadyStateStrategy` enables this for asynchronous evaluation.
`requires_surrogate` declares whether the strategy expects a surrogate manager and acquisition; `DirectStrategy` and `SteadyStateStrategy` set it to `False`, `IndividualBasedStrategy` and `PreSelectionStrategy` to `True`, and `GenerationBasedStrategy` derives it from whether `gen_ctrl > 0`.

The Optimizer constructor places `algorithm`, `surrogate`, and `acquisition` arguments into the matching position of the strategy.
A strategy that already holds one of those children refuses the same argument, and a strategy without that position refuses placement.
Check errors and warnings with `Optimizer.validate()` or `Optimizer.diagnose()`.

## Built-in shorthand and explicit policy components

The built-in constructors are shorthand for a strategy combined with default policy components:

- `IndividualBasedStrategy(evaluation_ratio)` bundles `RatioEvaluation(evaluation_ratio)` and a default feedback builder.
- `PreSelectionStrategy(n_candidates, n_select)` bundles `TopKEvaluation(min(n_select, n_candidates))` and a default feedback builder.
- `DirectStrategy`, `SteadyStateStrategy`, and `GenerationBasedStrategy` bundle `EvaluateAll()` and `TrueOnlyFeedback()` where applicable.

Explicit `algorithm`, `surrogate_manager`, `acquisition`, `evaluation_planner`, `feedback_builder`, and `feature_encoder` constructor arguments take precedence over the strategy defaults and are recorded in provenance.
The number of candidates (`n_candidates`, `n_offspring`) and inner generations (`gen_ctrl`) stay constructor arguments because they shape the proposal.

A runtime-parameter change such as `strategy.evaluation_ratio` through `pending`, `SetParameter`, or a controller takes effect at the next commit point and never affects an explicitly supplied policy component.

## Built-in Strategies

| Class | Parameters | Approach |
|---|---|---|
| `DirectStrategy` | `n_offspring: int \| None = None` | Uses no surrogate; truly evaluates every generated candidate |
| `SteadyStateStrategy` | none | Proposes one candidate per step and supports asynchronous refill |
| `IndividualBasedStrategy` | `evaluation_ratio: float = 0.1` | Scores every candidate with the surrogate, and truly evaluates top `evaluation_ratio` fraction |
| `PreSelectionStrategy` | `n_candidates: int, n_select: int` (both required) | Generates `n_candidates`, scores them, and truly evaluates top `n_select` |
| `GenerationBasedStrategy` | `gen_ctrl: int` (required) | Advances `gen_ctrl` surrogate-only generations, then truly evaluates one generation |

`IndividualBasedStrategy` selects by fraction of individuals, while `PreSelectionStrategy` selects by count.
`GenerationBasedStrategy` switches between surrogate and true evaluation by generation.
`GenerationBasedStrategy` also predicts the candidates of the last generation when its planner needs scores (`RatioEvaluation`, `TopKEvaluation`) or its feedback builder needs predictions (`PredictedFeedback`), and scores them when the planner needs it. With `gen_ctrl > 0` the surrogate must predict objective values, not labels, ranks, or constraint values (see [TrainingSet](../surrogate_modeling/training_set.md)). With `gen_ctrl=0` it fits the surrogate first. A planner that needs scores requires a surrogate manager and an acquisition function.
With `PSO`, `DirectStrategy` and `GenerationBasedStrategy` start a generation only while the remaining `Problem.hard_max_fe` budget covers every particle, also when the planner evaluates fewer. `GenerationBasedStrategy` with `TopKEvaluation` or `RatioEvaluation` can therefore leave up to one evaluation less than the number of particles unused.
For other algorithms, the bundled `RatioEvaluation`, `TopKEvaluation`, and `EvaluateAll` planners, including when passed explicitly, select only rows that fit the remaining `Problem.hard_max_fe` budget, and the run ends with `hard_max_fe` once it is spent. `EvaluateAll` keeps candidate order when every candidate fits and otherwise keeps the best rows that fit in candidate order; `RatioEvaluation` and `TopKEvaluation` order selected rows by score. A user planner, or a subclass that overrides `plan()`, is refused when its plan exceeds the budget.
`DirectStrategy` is the comparison baseline that uses no surrogate at all.
For steady-state asynchronous execution, combine `SteadyStateStrategy` with `AsyncEvaluator` and pass it to `Optimizer.create_runtime(evaluator=...)`.

## Which Strategy to choose

For problems where evaluation cost is extremely high, `IndividualBasedStrategy` or `PreSelectionStrategy`, which use the surrogate to filter out most candidates, are effective.
Early in the search, when the surrogate's reliability is still low, or when you don't want to pay the surrogate's own training cost frequently, `GenerationBasedStrategy`, which advances multiple generations at once using only the surrogate, is suited.
For problems where the surrogate's approximation error itself is unacceptable, or evaluation cost is sufficiently low, relying solely on true evaluation via `DirectStrategy` is reasonable.

## Changing components during a run

While a run is active, do not write directly to a bound strategy or its children.
Queue a change with `runtime.request(ReplaceComponent("strategy", replacement))`, `runtime.request(SetParameter("strategy", "evaluation_ratio", 0.5))`, or `component.pending.name = value`, or register a `Controller` with `runtime.add_controller()`.
The runtime applies accepted changes at the next commit point and publishes a new binding version when the structure changes.
Use `Optimizer.describe()` to inspect the component positions of a prepared configuration.

## Implementing a custom Strategy

Subclass `OptimizationStrategy` and implement `propose()` and `apply_results()`.
`Proposal`, `ProposalResults`, and `Progress` are defined in `saealib.execution.driving`; the public package exposes `OptimizationStrategy` from the root and `saealib.strategies`.

```python
import numpy as np
from saealib import (
    CrossoverBLXAlpha,
    EvaluateAll,
    EvaluationResult,
    GA,
    LHSInitializer,
    MutationUniform,
    OptimizationStrategy,
    Optimizer,
    Problem,
    SequentialSelection,
    TournamentSelection,
    TruncationSelection,
    TrueOnlyFeedback,
    max_fe,
)
from saealib.execution.driving import Progress, Proposal, ProposalResults


class MyDirectStrategy(OptimizationStrategy):
    """Generate and truly evaluate candidates through an explicit algorithm."""

    _required_children = ("algorithm", "evaluation_planner", "feedback_builder")

    def __init__(self, *, algorithm=None, evaluation_planner=None, feedback_builder=None):
        self.algorithm = algorithm or GA(
            crossover=CrossoverBLXAlpha(0.7, 0.4),
            mutation=MutationUniform(prob_var=0.3),
            parent_selection=SequentialSelection(),
            survivor_selection=TruncationSelection(),
        )
        self.evaluation_planner = evaluation_planner or EvaluateAll()
        self.feedback_builder = feedback_builder or TrueOnlyFeedback()

    def propose(self, population, archive, *, progress: Progress, limit, comparator=None):
        count = len(population) if limit is None else min(len(population), limit)
        if count == 0:
            return Proposal(candidates=population.empty_like(capacity=0), generations=0)
        candidates = self.algorithm.ask(
            population, archive, n_offspring=count, comparator=comparator
        )
        return Proposal(
            candidates=candidates,
            plan=self.evaluation_planner.plan(candidates, None),
        )

    def apply_results(self, results: ProposalResults, population, archive, *, progress: Progress, comparator=None):
        if not results.final:
            return
        candidates = results.candidates
        ids = np.asarray(candidates.get_array("id"), dtype=np.int64)
        rows = np.flatnonzero(np.asarray(results.evaluated, dtype=bool))
        evaluation = None
        if len(rows):
            evaluation = EvaluationResult(
                candidates.get_array("f")[rows],
                candidates.get_array("g")[rows],
                candidate_ids=ids[rows],
            )
        feedback = self.feedback_builder.build(
            candidates, None, evaluation, ids[rows],
            population=population, comparator=comparator,
        )
        if len(feedback.candidate_ids):
            self.algorithm.tell(
                population, candidates.extract(rows), feedback, comparator=comparator
            )


problem = Problem(
    lambda x: float(np.sum(np.asarray(x) ** 2)),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
)
optimizer = Optimizer(
    problem,
    strategy=MyDirectStrategy(),
    initializer=LHSInitializer(8, 4),
    termination=max_fe(20),
)
with optimizer.create_runtime(seed=0) as runtime:
    runtime.run()
    result = runtime.result()
print(result.fe)
```

`Proposal.candidates` must be a `Population` with an `id` column. The example returns candidates from `self.algorithm.ask()`, whose role boundary assigns a fresh candidate ID to every row, so `propose()` can name those IDs in its `EvaluationPlan`. Rows a custom `propose()` builds itself with the unassigned sentinel `-1` receive IDs only after `propose()` returns; a plan that requests evaluation must therefore name IDs the candidate rows already carry, as rows from `Algorithm.ask()` do.

## Related components

- [Algorithm](../search_algorithms/algorithm.md): Generates candidates and updates the working population
- [SurrogateManager](../surrogate_modeling/surrogate_manager.md): The prediction mechanism used by surrogate-assisted strategies
- [Extension guidelines](../extension_guidelines.md): Choosing among component, hook, controller, and callback extensions
- [Runtime](../../framework/runtime.md): The commit point and runtime commands

## References

- {py:class}`saealib.OptimizationStrategy`
- {py:class}`saealib.IndividualBasedStrategy`
- {py:class}`saealib.GenerationBasedStrategy`
- {py:class}`saealib.PreSelectionStrategy`
- {py:class}`saealib.DirectStrategy`
- {py:class}`saealib.SteadyStateStrategy`
