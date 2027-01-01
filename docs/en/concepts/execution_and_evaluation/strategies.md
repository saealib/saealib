---
primary_layer: layer3
related_layers: [layer2]
page_type: concept
---

# OptimizationStrategy

`saealib` delegates the selection of candidates sent for expensive true evaluation to `sl.strategy.OptimizationStrategy`.

## OptimizationStrategy's role

A strategy describes each step's proposal and how evaluation results update the working {term}`collections <collection>`.
It implements two {term}`role <role>` methods:

**`propose(population, archive, *, limit, comparator=None) -> Proposal`**: Builds the candidates, evaluation plan, predictions, and number of generations advanced by one step. The strategy receives the working population and archive for reading and does not modify them here.

**`apply_results(results, population, archive, *, comparator=None) -> Population`**: Consumes the delivered `ProposalResults`, including the candidates with true values written, the evaluated/arrived masks, and the final flag, and returns the next population. It leaves the given populations and arrays unchanged and refuses returning `None`; repeated seats belong in the strategy's state.

A strategy reads the counters of the step through `self.progress`.

`completion` declares whether the strategy wants one {term}`delivery <delivery>` per plan (`"complete_batch"`) or allows partial delivery of a single-request plan (`"partial_allowed"`).
`supports_async_refill` declares whether the strategy can let a plan outlive the step that proposed it; `sl.strategy.SteadyState` enables this for asynchronous evaluation.
`requires_surrogate` declares whether the strategy expects a surrogate manager and acquisition; `sl.strategy.Direct` and `sl.strategy.SteadyState` set it to `False`, `sl.strategy.IndividualBased` and `sl.strategy.PreSelection` to `True`, and `sl.strategy.GenerationBased` derives it from whether `gen_ctrl > 0`.

The Optimizer constructor places `algorithm`, `surrogate`, and `acquisition` arguments into the matching {term}`position <position>` of the strategy.
A strategy that already holds one of those children refuses the same argument, and a strategy without that position refuses placement.
Check errors and warnings with `Optimizer.validate()` or `Optimizer.diagnose()`.

## Built-in shorthand and explicit policy components

The built-in constructors are shorthand for a strategy combined with default policy components:

- `sl.strategy.IndividualBased(evaluation_ratio)` bundles `sl.evaluation_planner.Ratio(evaluation_ratio)` and a default {term}`feedback <feedback>` builder.
- `sl.strategy.PreSelection(n_candidates, n_select)` bundles `sl.evaluation_planner.TopK(min(n_select, n_candidates))` and a default feedback builder.
- `sl.strategy.Direct`, `sl.strategy.SteadyState`, and `sl.strategy.GenerationBased` bundle `sl.evaluation_planner.EvaluateAll()` and `sl.feedback.TrueOnly()` where applicable.

Explicit `algorithm`, `surrogate_manager`, `acquisition`, `evaluation_planner`, `feedback`, and `feature_encoder` constructor arguments take precedence over the strategy defaults and are recorded in {term}`provenance <provenance>`.
The number of candidates (`n_candidates`, `n_offspring`) and inner generations (`gen_ctrl`) stay constructor arguments because they shape the proposal.

A runtime-parameter change such as `strategy.evaluation_ratio` through `pending`, `SetParameter`, or a controller takes effect at the next {term}`commit point <commit point>` and never affects an explicitly supplied policy component.

## Built-in Strategies

| Class | Parameters | Approach |
|---|---|---|
| `sl.strategy.Direct` | `n_offspring: int \| None = None` | Uses no surrogate; truly evaluates every generated candidate |
| `sl.strategy.SteadyState` | none | {term}`Proposes <propose>` one candidate per step and supports asynchronous refill |
| `sl.strategy.IndividualBased` | `evaluation_ratio: float = 0.1` | Scores every candidate with the surrogate, and truly evaluates top `evaluation_ratio` fraction |
| `sl.strategy.PreSelection` | `n_candidates: int, n_select: int` (both required) | Generates `n_candidates`, scores them, and truly evaluates top `n_select` |
| `sl.strategy.GenerationBased` | `gen_ctrl: int` (required) | Advances `gen_ctrl` surrogate-only generations, then truly evaluates one generation |

`sl.strategy.IndividualBased` selects by fraction of individuals, while `sl.strategy.PreSelection` selects by count.
`sl.strategy.GenerationBased` switches between surrogate and true evaluation by generation.
`sl.strategy.GenerationBased` also predicts the candidates of the last generation when its planner needs scores (`sl.evaluation_planner.Ratio`, `sl.evaluation_planner.TopK`) or its feedback builder needs predictions (`sl.feedback.Predicted`), and scores them when the planner needs it. With `gen_ctrl > 0` the surrogate must predict objective values, not labels, ranks, or constraint values (see [sl.surrogate.training_set.TrainingSet](../surrogate_modeling/training_set.md)). With `gen_ctrl=0` it fits the surrogate first. A planner that needs scores requires a surrogate manager and an acquisition function.
`Problem.hard_max_fe` is a hard limit on submitted evaluation rows. A strategy never truncates the candidates produced by its algorithm or the plan selected by its planner to fit the remaining budget. After the plan is built, if its evaluation count (including replicates) exceeds the remaining budget, the generation is not evaluated: the step finishes with `hard_max_fe` and no values are passed to `tell`. An exactly fitting plan is evaluated and charged in full. `sl.strategy.GenerationBased` with `sl.evaluation_planner.TopK` or `sl.evaluation_planner.Ratio` can therefore leave budget unused when the selected plan does not fit.
`sl.strategy.Direct` is the comparison baseline that uses no surrogate at all.
For steady-state asynchronous execution, combine `sl.strategy.SteadyState` with `sl.evaluator.Async` and pass it to `Optimizer.create_runtime(evaluator=...)`. `sl.strategy.SteadyState` refuses an algorithm that has a single pending ask or updates every row of the working population, such as `PSO`; use `sl.strategy.Direct()` with `sl.evaluator.Async` for such an algorithm.

## Which Strategy to choose

For problems where evaluation cost is extremely high, `sl.strategy.IndividualBased` or `sl.strategy.PreSelection`, which use the surrogate to filter out most candidates, are effective.
Early in the search, when the surrogate's reliability is still low, or when you don't want to pay the surrogate's own training cost frequently, `sl.strategy.GenerationBased`, which advances multiple generations at once using only the surrogate, is suited.
For problems where the surrogate's approximation error itself is unacceptable, or evaluation cost is sufficiently low, relying solely on true evaluation via `sl.strategy.Direct` is reasonable.

## Changing components during a run

While a run is active, do not write directly to a bound strategy or its children.
Queue a change with `runtime.request(ReplaceComponent("strategy", replacement))`, `runtime.request(SetParameter("strategy", "evaluation_ratio", 0.5))`, or `component.pending.name = value`, or register a `sl.controller.Controller` with `runtime.add_controller()`.
The runtime applies accepted changes at the next commit point and publishes a new {term}`binding <binding>` version when the structure changes.
Use `Optimizer.describe()` to inspect the component positions of a prepared configuration.

## Implementing a custom Strategy

Subclass `sl.strategy.OptimizationStrategy` and implement `propose()` and `apply_results()`.
`Proposal`, `ProposalResults`, and `Progress` are exported from `saealib.strategy`; `sl.strategy.OptimizationStrategy` is the strategy base class.

```python
import numpy as np
import saealib as sl


class MyDirectStrategy(sl.strategy.OptimizationStrategy):
    """Generate and truly evaluate candidates through an explicit algorithm."""

    _required_children = ("algorithm", "evaluation_planner", "feedback")

    def __init__(self, *, algorithm=None, evaluation_planner=None, feedback=None):
        self.algorithm = algorithm or sl.algorithm.GA(
            crossover=sl.crossover.BLXAlpha(0.7, 0.4),
            mutation=sl.mutation.Uniform(prob_var=0.3),
            parent_selection=sl.parent_selection.Sequential(),
            survivor_selection=sl.survivor_selection.Truncation(),
        )
        self.evaluation_planner = evaluation_planner or sl.evaluation_planner.EvaluateAll()
        self.feedback = feedback or sl.feedback.TrueOnly()

    def propose(self, population, archive, *, limit, comparator=None):
        count = len(population) if limit is None else min(len(population), limit)
        if count == 0:
            return sl.strategy.Proposal(candidates=population.empty_like(capacity=0), generations=0)
        candidates = self.algorithm.ask(
            population, archive, n_offspring=count, comparator=comparator
        )
        return sl.strategy.Proposal(
            candidates=candidates,
            plan=self.evaluation_planner.plan(candidates, None),
        )

    def apply_results(self, results: sl.strategy.ProposalResults, population, archive, *, comparator=None):
        if not results.final:
            return population
        candidates = results.candidates
        ids = np.asarray(candidates.get_array("id"), dtype=np.int64)
        rows = np.flatnonzero(np.asarray(results.evaluated, dtype=bool))
        evaluation = None
        if len(rows):
            evaluation = sl.evaluator.EvaluationResult(
                candidates.get_array("f")[rows],
                candidates.get_array("g")[rows],
                candidate_ids=ids[rows],
            )
        feedback = self.feedback.build(
            candidates, None, evaluation, ids[rows],
            population=population, comparator=comparator,
        )
        if len(feedback.candidate_ids):
            return self.algorithm.tell(
                population, candidates.extract(rows), feedback, comparator=comparator
            )
        return population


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
    strategy=MyDirectStrategy(),
    initializer=sl.initializer.LHS(8, 4),
    termination=sl.max_fe(20),
)
with optimizer.create_runtime(seed=0) as runtime:
    runtime.run()
    result = runtime.result()
print(result.fe)
```

`Proposal.candidates` must be a `Population` with an `id` column. The example returns candidates from `self.algorithm.ask()`, whose {term}`role boundary <boundary>` assigns a fresh candidate ID to every row, so `propose()` can name those IDs in its `EvaluationPlan`. Rows a custom `propose()` builds itself with the unassigned sentinel `-1` receive IDs only after `propose()` returns; a plan that requests evaluation must therefore name IDs the candidate rows already carry, as rows from `sl.algorithm.Algorithm.ask()` do.

## Related components

- [sl.algorithm.Algorithm](../search_algorithms/algorithm.md): Generates candidates and updates the working population
- [sl.surrogate.manager.SurrogateManager](../surrogate_modeling/surrogate_manager.md): The prediction mechanism used by surrogate-assisted strategies
- [Extension guidelines](../extension_guidelines.md): Choosing among component, hook, controller, and callback extensions
- [Runtime](../../framework/runtime.md): The commit point and runtime commands

## References

- {py:class}`sl.strategy.OptimizationStrategy`
- {py:class}`saealib.strategy.IndividualBased`
- {py:class}`saealib.strategy.GenerationBased`
- {py:class}`saealib.strategy.PreSelection`
- {py:class}`saealib.strategy.Direct`
- {py:class}`saealib.strategy.SteadyState`
