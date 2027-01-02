---
primary_layer: cross
related_layers: [layer1, layer2, layer3, layer4]
page_type: guide
---

# Migration guide

This page helps users of saealib 0.1.0 upgrade to 0.2.0b1. It also retains the mapping tables for names used in earlier 0.2.0 development snapshots at the end.

In a fresh environment, pin this beta first; an exact version installs without `--pre`: `pip install "saealib==0.2.0b1"`. Upgrade an existing 0.1.0 installation with `pip install --upgrade "saealib==0.2.0b1"`. The unpinned commands `pip install --pre saealib` and `pip install --upgrade --pre saealib` follow the latest eligible pre-release, but `--pre` also allows pre-releases of dependencies: at the time of writing it selected `scipy 2.0.0rc1` instead of the stable `scipy 1.18.1`. Running an unpinned `pip install --pre saealib` over an existing 0.1.0 installation can also leave 0.1.0 in place because it already satisfies the requirement.

Python 3.10 support is dropped in 0.2.0 (Python 3.10 reached end of life in October 2026); 0.2.0 supports Python 3.11 through 3.15, and Python 3.10 users should stay on 0.1.0.

0.2.0b1 is a breaking release. It replaces the 0.1.0 pipeline and stage assembly with component roles, a constructor-based `Optimizer`, and a `Runtime` whose changes take effect at commit points. Components move from the root package to kind modules and use `import saealib as sl`; for example, `sl.algorithm.GA` replaces `sl.GA`, `sl.crossover.SBX` replaces `sl.CrossoverSBX`, and `sl.surrogate.RBF` replaces `sl.RBFSurrogate`. Entry points, events, commands, problem definitions, termination conditions, and exceptions remain at the root. Shared framework types live in `saealib.core` (for example `sl.core.OptimizationState`), evaluator interface types in `saealib.evaluator` (for example `sl.evaluator.EvaluationResult`), and transition types in `saealib.transition`. No working aliases are kept for retired Python names.

## Start from the high-level API

`minimize()` and `maximize()` keep their call shape for ordinary problems. The 0.1.0 README Quick Start runs unchanged on 0.2.0b1, but the result for the same seed differs; see [Changes that do not raise an error](#changes-without-error):

```python
import numpy as np
from saealib import minimize


def sphere(x):
    return np.sum(x**2)


result = minimize(
    sphere,
    dim=5,
    lb=[-5.0] * 5,
    ub=[5.0] * 5,
    max_fe=500,
    seed=0,
)

print(result.x, result.f)
```

Replace `history_channels=` with `record=`. `max_fe` is a soft limit checked between steps: a started step can exceed it, and all initial candidates are evaluated even when there are more than `max_fe`. Set `Problem.hard_max_fe` for a strict limit that is never exceeded. In 0.1.0, `saealib.FidelityEvaluation` and `saealib.FidelityPromotion` were exported from the root and `saealib.policies`; they are now `sl.evaluation_planner.Fidelity` and `sl.evaluation_planner.FidelityPromotion`, which remain importable, but any configuration containing them is refused before a run with `ConfigurationError` (`fidelity_planner_unavailable`). Use a custom `sl.evaluation_planner.EvaluationPlanner` until they are replaced.

## Optimizer and Runtime

`Optimizer` takes components as constructor arguments and `create_runtime()` takes the run settings; the 0.1.0 methods that configured them on the optimizer are removed. Pass `strategy`, `algorithm`, `surrogate`, `acquisition`, `initializer`, `termination`, `comparator`, `repair`, `violation_aggregator`, and `shared` to `Optimizer(...)`, create a runtime with `create_runtime(seed=..., evaluator=..., record=...)`, and read results with `runtime.result()`. Use `saealib.save_preset(optimizer, path)` instead of the old method; load presets with `sl.load_preset(preset)` and pass the returned arguments to `Optimizer(...)`, or use `Optimizer.from_problem_file(path, preset=...)` for a problem file. The table maps each removed 0.1.0 method.

| 0.1.0 method | 0.2.0b1 replacement |
|---|---|
| `set_algorithm()`, `set_surrogate_manager()`, `set_acquisition()`, `set_strategy()`, `set_initializer()`, `set_termination()` | Pass the component to `Optimizer(...)`: `strategy=`, `algorithm=`, `surrogate=`, `acquisition=`, `initializer=`, or `termination=` |
| `set_surrogate(surrogate, n_neighbors=50)` | `Optimizer(..., surrogate=sl.surrogate.manager.Local(surrogate, training_set=sl.surrogate.training_set.KNNObjective(n_neighbors=n_neighbors)), acquisition=sl.acquisition.MeanPrediction())`. In 0.1.0 this method installed both a `LocalSurrogateManager` and `MeanPrediction`. |
| `set_evaluation_planner(planner)` | Pass `evaluation_planner=planner` to the strategy constructor |
| `set_feedback_builder(builder)` | Pass `feedback=builder` to the strategy constructor |
| `set_seed(seed)` | `optimizer.create_runtime(seed=seed)` |
| `set_evaluator(evaluator)` | `optimizer.create_runtime(evaluator=evaluator)` |
| `set_history(tables)` | `optimizer.create_runtime(record=tables)` |
| `set_async_evaluation_scheduler(scheduler)` | Use a refilling strategy with `sl.evaluator.Async`, for example `Optimizer(problem, strategy=sl.strategy.SteadyState(...)).create_runtime(evaluator=sl.evaluator.Async(sl.evaluator.Serial(), max_workers=..., max_pending=...))`. A refilling `sl.strategy.SteadyState` refuses an algorithm that has a single pending ask or updates every row of the working population, such as `PSO`; the refusal points to `sl.strategy.Direct()`, which waits for its proposal and can run such an algorithm with `sl.evaluator.Async(...)` |
| `set_preset(preset)` | `sl.load_preset(preset)` returns keyword arguments for `Optimizer(...)` (or `{"optimizer": ...}` for a top-level optimizer preset); use `Optimizer.from_problem_file(path, preset=...)` for a problem file |
| `save_preset()` | `saealib.save_preset(optimizer, path)` |
| `set_instance_name(name)` | Removed; there is no replacement |
| `run()`, `iterate()` | `runtime.run()`, `runtime.iterate()`, and `runtime.step()` on the runtime from `create_runtime()` |
| `run_from()`, `iterate_from()` | Removed with checkpoint save and resume; start a fresh run with `runtime.run()` or `runtime.iterate()` |
| `resolve_defaults()` | Removed; `create_runtime()` fills defaults and prepares the configuration, and `Optimizer.validate()` and `diagnose()` report findings |

For example, `optimizer.create_runtime(seed=0, evaluator=sl.evaluator.Serial(), record=["summary", "evaluation"])` replaces `set_seed(0)`, `set_evaluator(SerialEvaluator())`, and `set_history(["summary", "evaluation"])`.

Before (0.1.0):

```python
import numpy as np
from saealib import (
    GA,
    IndividualBasedStrategy,
    MeanPrediction,
    Optimizer,
    Problem,
    Termination,
    max_fe,
)
from saealib.operators import (
    CrossoverBLXAlpha,
    MutationUniform,
    SequentialSelection,
    TruncationSelection,
)
from saealib.surrogate import GaussianKernel, LocalSurrogateManager, RBFSurrogate

problem = Problem(
    lambda x: np.sum(x**2),
    dim=3,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-5.0] * 3,
    ub=[5.0] * 3,
)
optimizer = (
    Optimizer(problem, seed=0)
    .set_algorithm(
        GA(
            crossover=CrossoverBLXAlpha(0.7, 0.4),
            mutation=MutationUniform(0.3),
            parent_selection=SequentialSelection(),
            survivor_selection=TruncationSelection(),
        )
    )
    .set_surrogate_manager(
        LocalSurrogateManager(RBFSurrogate(kernel=GaussianKernel()))
    )
    .set_acquisition(MeanPrediction())
    .set_strategy(IndividualBasedStrategy(evaluation_ratio=0.1))
    .set_termination(Termination(max_fe(500)))
)
state = optimizer.run()
```

After (0.2.0b1):

```python
import numpy as np
import saealib as sl

problem = sl.Problem(
    lambda x: np.sum(x**2),
    dim=3,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-5.0] * 3,
    ub=[5.0] * 3,
)
optimizer = sl.Optimizer(
    problem,
    algorithm=sl.algorithm.GA(
        crossover=sl.crossover.BLXAlpha(prob=0.7, alpha=0.4),
        mutation=sl.mutation.Uniform(prob=0.3),
        parent_selection=sl.parent_selection.Sequential(),
        survivor_selection=sl.survivor_selection.Truncation(),
    ),
    surrogate=sl.surrogate.manager.Local(
        sl.surrogate.RBF(kernel=sl.surrogate.rbf_kernel.Gaussian())
    ),
    acquisition=sl.acquisition.MeanPrediction(),
    strategy=sl.strategy.IndividualBased(evaluation_ratio=0.1),
    termination=sl.Termination(sl.max_fe(500)),
)
with optimizer.create_runtime(seed=0) as runtime:
    state = runtime.run()
    result = runtime.result()
print(result.fe, result.x, result.f)
```

`runtime.run()` returns the final observation, `runtime.iterate()` yields advancing observations, and `runtime.step()` advances once. Change components or parameters with `runtime.request(...)`, `runtime.optimizer.pending`, or a controller registered with `runtime.add_controller(...)`; the change applies at the next commit point.

## Module paths from 0.1.0

These 0.1.0 paths changed or were removed. Unless a row says the module remains, they are not importable in 0.2.0b1. The four 0.1.0 subtrees `saealib.operators`, `saealib.policies`, `saealib.execution.initializer`, and `saealib.execution.evaluator` are registered in the import finder, so importing any path in them, including the 61 0.1.0 class paths used by saved presets, raises `ModuleNotFoundError` naming the current public destinations. Other 0.1.0-only module paths in the table are not registered and raise a plain `ModuleNotFoundError` without a destination; use the current paths in the table. The tables later on this page also cover 0.1.0 names inside `saealib.acquisition`, `saealib.callback`, `saealib.surrogate`, `saealib.comparators`, `saealib.strategies`, and `saealib.operators`.

| 0.1.0 path | Current path |
|---|---|
| `saealib.optimizer` | `saealib.Optimizer`, `saealib.execution.optimizer` |
| `saealib.policies` | `saealib.evaluation_planner`, `saealib.feedback` |
| `saealib.policies.evaluation` | `saealib.evaluation_planner` |
| `saealib.policies.feedback` | `saealib.feedback` |
| `saealib.stages`, `saealib.pipeline` | Removed; use component roles, strategies, controllers, transitions, and `Runtime` |
| `saealib.context` | `saealib.core.OptimizationState` (also `Result.ctx`) |
| `saealib.defaults` | `saealib.load_preset`, `saealib.save_preset`; bundled presets are internal |
| `saealib.operators` | `saealib.crossover`, `saealib.mutation`, `saealib.parent_selection`, `saealib.survivor_selection`, `saealib.algorithm`, `saealib.repair` |
| `saealib.operators.crossover`, `deap_crossover`, `pymoo_crossover` | `saealib.crossover` |
| `saealib.operators.mutation`, `deap_mutation`, `pymoo_mutation`, `representation` | `saealib.mutation` |
| `saealib.operators.selection` | `saealib.parent_selection`, `saealib.survivor_selection` |
| `saealib.operators.dedup` | `saealib.algorithm` |
| `saealib.operators.repair` | `saealib.repair` |
| `saealib.islands` | `saealib.execution.Islands` (also `saealib.Islands`) |
| `saealib.profiles`, `saealib.profiles.vector` | Removed; the standard vector behavior is built in |
| `saealib.utils.indicators` | `saealib.indicators` (also root functions such as `saealib.hypervolume`) |
| `saealib.utils.weight_vectors` | `saealib.indicators`, `saealib.uniform_weight_vectors` |
| `saealib.core.contracts`, `saealib.core.compiler`, `saealib.core.state` | No longer public; use `saealib.component` roles and `saealib.core` shared types |
| `saealib.checkpoint` | Module remains, but saving and resuming are unsupported |

For example, `from saealib.operators import CrossoverSBX, MutationPolynomial, SequentialSelection, TruncationSelection` becomes `sl.crossover.SBX`, `sl.mutation.Polynomial`, `sl.parent_selection.Sequential`, and `sl.survivor_selection.Truncation`.

## Remaining 0.1.0 API changes

- `ConstraintHandler`, `StaticToleranceHandler`, `EpsilonConstraintHandler`, and `GradientRepairHandler` are removed. Passing `handler=`, `comparator=`, `eps_cv=`, or `eps_obj=` to `Problem` raises `ValidationError` naming the replacement. Assigning the same attributes on a `Problem` after construction (`problem.comparator = ...`, `problem.eps_cv = ...`, `problem.handler = ...`, `problem.eps_obj = ...`) is also refused with `ValidationError`; pass `comparator=`, `repair=`, or `violation_aggregator=` to `Optimizer(...)` or to `minimize()`/`maximize()` instead, and set `constraint_rule` and `eps_obj` on the comparator.

| 0.1.0 | 0.2.0b1 |
|---|---|
| `ConstraintHandler`, `StaticToleranceHandler` | Omit the handler; constraints define their own tolerances (`EqualityConstraint(tolerance=...)` defaults to `1e-4`, was `1e-6`) and the comparator rule's `eps_cv` defaults to `0`, was `1e-6`. Configure extras with `Optimizer(repair=..., violation_aggregator=..., comparator=...)` |
| `EpsilonConstraintHandler(schedule)` | `sl.comparator.constraint_rule.FeasibilityFirst(eps_cv=...)` on the comparator's `constraint_rule` and `sl.controller.EpsilonSchedule` registered with `runtime.add_controller()`; `linear_epsilon_schedule` and `exponential_epsilon_schedule` remain. For the old `|h|` / squared-`g` aggregation, use a `sl.problem.ViolationAggregator` reading raw `g` while keeping the equality tolerance |
| `GradientRepairHandler()` | `Optimizer(repair=sl.repair.Gradient(...))` |
| `Problem(comparator=..., eps_cv=..., eps_obj=...)` | `Optimizer(comparator=...)`, `minimize(comparator=...)`, or `maximize(comparator=...)`; set `constraint_rule` and `eps_obj` on that comparator |

- Stage, pipeline, and graph-extension APIs (`Stage`, `Pipeline`, `Branch`, `Loop`, `Repeat`, `Condition`, `stage_component`, and the stage classes) are removed. Subclass `sl.component.Component` and implement role methods: `Algorithm.ask()`/`tell()`, `OptimizationStrategy.propose()`/`apply_results()`, `Initializer.initial_candidates()`, `Surrogate.fit()`/`predict()`, `AcquisitionFunction.prepare()`/`evaluate()`, `FeedbackBuilder.build()`, `EvaluationPlanner.plan()`, and `Repair.repair()`. Use `sl.transition` types and `Runtime` requests for mid-run changes. A custom initializer that still defines the old 0.1.0 `initialize(self, provider, problem)` hook does not run; defining only that hook raises `NotImplementedError` naming `initialize()` and the replacement `initial_candidates(population, archive, *, limit) -> Population`. Implement `initial_candidates()` instead.
- `IslandModel` is renamed `sl.execution.Islands` (also `sl.Islands`). `ThreadPoolEvaluator` is removed; use `sl.evaluator.Async(sl.evaluator.Serial())` or `sl.evaluator.Joblib`. The other evaluator names move to `saealib.evaluator` as listed in the tables below.
- Evaluators return raw `f` and `g`; `EvaluationResult` no longer has `cv`, and the run derives `cv` with `violation_aggregator`. `Problem.evaluate()` returns raw objective values and `Problem.evaluate_constraints()` returns raw `g`.
- `Problem.direction` is the only direction. Comparators, acquisition functions, and `default_comparator` no longer take `direction` in their constructors. Pass `direction=` to `sort_population()`, `rank_population()`, `compare_population()`, `prepare()`, and `evaluate()` for direct calls outside a run. `weights` are importance values for objectives and remain non-negative; replace `weights=[-2.0, 1.0]` with `weights=[2.0, 1.0]` and put the direction on the `Problem`.
- For `sl.mutation.Uniform`, `sl.mutation.Gaussian`, `sl.mutation.Polynomial`, `sl.mutation.IntegerUniform`, and `sl.mutation.Categorical`, `prob` is keyword-only and `prob_var` is the chance per variable. Replace `MutationUniform(0.3)` with `sl.mutation.Uniform(prob=0.3)` or use `prob_var=` to change each variable with a chosen chance. `sl.mutation.Swap` and `sl.mutation.Sequence` still accept `prob` positionally and have no `prob_var` keyword.
- `History(channels=)`, `History.channel()`, and `channel=` on history methods are `History(tables=)`, `History.table()`, and `table=`. `history_channels=` and saved experiment keys are `record`. `Result.history_series(channel=)` and `plot_history(channel=)` take `table=`.
- Prediction `channels` are `quantities`, `PredictionChannel` is `PredictedQuantity`, and `SurrogatePrediction.select_channel()` is `select_quantity()`. The strategy argument `feedback_builder=` and position `strategy.feedback_builder` are `feedback=` and `strategy.feedback`.
- Custom training sets declare `target_kind` (`"objective"`, `"score"`, or `"constraint"`). Custom acquisition functions declare `accepts` and `requires_uncertainty`, and `quantities` names the prediction quantities read (default `("objective",)`). Custom surrogate managers that define `predict()` declare `predicts` and `provides_uncertainty`. Custom comparators opt into extra constraint value columns with `accepts_extra_values = True`.
- Surrogates, nearest-neighbor training sets, and acquisition functions read variables scaled by their bounds by default, and `sl.surrogate.SklearnGPR` and `sl.acquisition.ParEGO` read scaled objectives. `with_transform(x=None, f=None)` or `minimize(transform={"x": None, "f": None})` keeps the units of the problem.
- Random streams are derived from component positions. The default results for the same seed also differ from 0.1.0; see [Changes that do not raise an error](#changes-without-error). Custom feedback that draws random numbers can produce different values for the same seed after moving from `strategy.feedback_builder` to `strategy.feedback`. Component `seed` values, controller `self.rng`, and wrapped pymoo engine seeds each affect their own stream.
- New behavior in 0.2.0b1 includes named archives (`main`, `pareto`, evaluations, and method archives), shared values between components (`Optimizer(shared=...)`, `self.shared`), read-only component `self.progress` counters, constraint-aware acquisition references, computed constraints, `Result.feasible`, `Result.best()`/`front()`, and rollback of failed role calls and steps. See `CHANGELOG.md` for the full list.


(changes-without-error)=
## Changes that do not raise an error

The following changes take effect without an error or warning. The values are for the same code and seed.

| Change | 0.1.0 | 0.2.0b1 | Notes and reproduction |
|---|---|---|---|
| Same seed, README Quick Start | `0.0049` | `0.0029` | For the sphere with `dim=5`, `lb=[-5.0]*5`, `ub=[5.0]*5`, `max_fe=500`, `seed=0`, `result.f` is `[0.00492286]` in 0.1.0 and `[0.00288361]` in 0.2.0b1. Reproducibility is within a version; compare results with the same version. |
| `EqualityConstraint` tolerance | `1e-6` | `1e-4` | `sl.EqualityConstraint(lambda x: x[0] - 0.5).tolerance` is `0.0001`; `violation_from_value(5e-5)` changes from `4.9e-5` to `0.0`. `sl.PymooProblem(..., eq_tolerance=...)` has the same default. Pass `tolerance=1e-6` or `eq_tolerance=1e-6` to keep 0.1.0 behavior. |
| Constraint violation allowance `eps_cv` | `Problem.eps_cv = 1e-6` | `sl.comparator.constraint_rule.FeasibilityFirst(eps_cv=0.0)` | The value is now on the comparator's `constraint_rule`: `sl.comparator.constraint_rule.FeasibilityFirst().eps_cv == 0.0`. Pass `sl.comparator.constraint_rule.FeasibilityFirst(eps_cv=1e-6)` to keep 0.1.0 behavior. |
| Function input for an integer-only problem | `float64` | `int64` | Objective and constraint functions receive integer arrays when every variable is an `IntegerVariable`. `x[0] = x[0] + 0.5` now truncates; the example below returns `x=[1., 0., 1.]`, `f=[2.]`, while the same point without truncation evaluates to `f=[3.25]`. Copy `x` to float when fractional arithmetic is needed, or use continuous variables. |
| Default surrogate on a constrained problem | learns objective values only | learns objective and constraint values | The default `Optimizer`/`minimize` manager resolves `targets=['f', 'g']`. An explicit objective-only `sl.surrogate.manager.Local(...)` is honored, but preparation reports `constraints_not_learned`. Results and computation time change. |
| Replacement for `EpsilonConstraintHandler` aggregation | equality `\|h\|`, inequality `max(0, g - threshold)**2`, summed | sum of per-constraint violations (`max(0, \|h\| - tolerance)` and `max(0, g - threshold)`) | For raw values `h=0.2` and `g=0.2`, the old aggregation is `0.24` and the new default sum is `0.3999` with tolerance `1e-4`. The same schedule now changes `comparator.constraint_rule.eps_cv` and relaxes differently. Use a `sl.problem.ViolationAggregator` over raw `g` to restore the old aggregation; the [Constraints concept](concepts/problem_and_ranking/constraints.md) has the example. |
| Explicit `length_scale` units | problem variable units | variables scaled to unit range | `Gaussian(length_scale=2.0)` gives `f=[0.00051952]` in the new scaled units; in problem units (or with `transform={"x": None, "f": None}`) it gives `f=[0.01039741]`. `length_scale=0.2` in scaled units matches `2.0` on bounds of width 10. Saved 0.1.0 values are read in the new units without conversion. |
| `f_target` and `stalled` | consider all archived rows | consider feasible rows only | On a constrained problem whose low-objective region is infeasible, `f_target(0.5) \| max_fe(100)` stopped at `fe=10` in 0.1.0 on an infeasible row and runs to `fe=100` in 0.2.0b1. `stalled` returns false and records no history until a feasible row appears; combine either condition with a limit such as `max_fe(...)`. |
| Initial candidates with `RepeatedEvaluation(3)` | evaluated once | evaluated three times | With four initial candidates and `max_fe(4)`, `sl.evaluation_planner.Repeated(1)` charges `fe=4` and `Repeated(3)` charges `fe=12`; 0.1.0 charged `fe=4` for both. A hard budget smaller than the replicate count is refused. |
| `MeanPrediction().score()` outside a run | `[1., 2., 3.]` | `[-1., -2., -3.]` | A direct `score()` treats a component without a direction as minimizing every objective: `SurrogatePrediction.objective(np.array([[1.], [2.], [3.]]))` scores as `[-1., -2., -3.]`. Inside a run the problem direction applies; for a direct call use `evaluate(..., direction=...)`. |

Reproduce rows 2, 4, 7, and 10:

```python
import numpy as np
import saealib as sl

print(sl.EqualityConstraint(lambda x: x[0] - 0.5).tolerance)  # 0.0001


def g(x):
    x = x.copy()
    x[0] = x[0] + 0.5
    return float(np.sum(x**2))


problem = sl.Problem(
    g,
    dim=3,
    n_obj=1,
    direction=np.array([-1.0]),
    variables=[sl.IntegerVariable(0, 10)] * 3,
)
result = sl.minimize(problem, max_fe=40, seed=0)
print(result.x, result.f)  # [1. 0. 1.] [2.]


def run(length_scale, **options):
    problem = sl.Problem(
        lambda x: np.sum(x**2),
        dim=3,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0] * 3,
        ub=[5.0] * 3,
    )
    return sl.minimize(
        problem,
        max_fe=60,
        seed=0,
        surrogate=sl.surrogate.RBF(
            kernel=sl.surrogate.rbf_kernel.Gaussian(length_scale=length_scale)
        ),
        **options,
    ).f


print(run(2.0))  # [0.00051952]
print(run(2.0, transform={"x": None, "f": None}))  # [0.01039741]
print(run(0.2))  # [0.01039741]

prediction = sl.SurrogatePrediction.objective(np.array([[1.0], [2.0], [3.0]]))
print(sl.acquisition.MeanPrediction().score(prediction))  # [-1. -2. -3.]
```

Reproduce rows 8 and 9:

```python
import numpy as np
import saealib as sl

problem = sl.Problem(
    lambda x: float(np.sum(x**2)),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
    constraints=[sl.InequalityConstraint(lambda x: 1.0 - x[0])],
)
optimizer = sl.Optimizer(
    problem,
    initializer=sl.initializer.LHS(8, 4),
    termination=sl.f_target(0.5) | sl.max_fe(100),
)
with optimizer.create_runtime(seed=0) as runtime:
    runtime.run()
    print(runtime.result().fe)  # 100

for k in (1, 3):
    problem = sl.Problem(
        lambda x: float(np.sum(x**2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )
    optimizer = sl.Optimizer(
        problem,
        strategy=sl.strategy.Direct(
            evaluation_planner=sl.evaluation_planner.Repeated(k)
        ),
        initializer=sl.initializer.LHS(4, 2),
        termination=sl.max_fe(4),
    )
    with optimizer.create_runtime(seed=0) as runtime:
        runtime.run()
        print(k, runtime.result().fe)  # 1 4, then 3 12
```

## Changes that raise an error

- An objective or constraint function that returns `NaN` now fails the evaluation with `ValueError` and follows `on_failure` and `retry_limit` when configured. In 0.1.0 `DirectStrategy` ran to the end and could return `nan`. A `NaN` constraint value no longer counts as satisfied; infinite values remain valid.

### Refused assignments on `Optimizer` and `Comparator`

Assigning any of the removed `Optimizer` attributes `algorithm`, `evaluation_planner`, `feedback_builder`, `acquisition`, `surrogate_manager`, `evaluator`, `history_channels`, `async_evaluation_scheduler`, `cbmanager`, `instance_name`, or `surrogate` raises `ConfigurationError` (`unknown_declared_value`) naming the replacement. Assigning `eps_cv` on a `Comparator` also raises `ConfigurationError` (`unknown_declared_value`). The relocation table shows where each value belongs:

| Refused assignment | Correct placement |
|---|---|
| `optimizer.algorithm = ...` | `Optimizer(problem, algorithm=...)`, or `algorithm=` on the strategy |
| `optimizer.evaluation_planner = ...` | `Optimizer(problem, strategy=...(... evaluation_planner=...))`, or `evaluation_planner=` on the strategy constructor |
| `optimizer.feedback_builder = ...` | `Optimizer(problem, strategy=...(... feedback=...))`, or `feedback=` on the strategy constructor |
| `optimizer.acquisition = ...` | `Optimizer(problem, acquisition=...)`, or `acquisition=` on a strategy that has that child |
| `optimizer.surrogate_manager = ...` | `Optimizer(problem, surrogate=...)`, or `surrogate_manager=` on a strategy that has that child |
| `optimizer.evaluator = ...` | `optimizer.create_runtime(evaluator=...)`, or `minimize(..., evaluator=...)`/`maximize(..., evaluator=...)` |
| `optimizer.history_channels = ...` | `optimizer.create_runtime(record=...)`, or `minimize(..., record=...)`/`maximize(..., record=...)` |
| `optimizer.async_evaluation_scheduler = ...` | `optimizer.create_runtime(evaluator=sl.evaluator.Async(...))` with a refilling strategy such as `sl.strategy.SteadyState`; use `sl.strategy.Direct()` for an algorithm the refilling strategy refuses |
| `optimizer.cbmanager = ...` | `runtime.callbacks` and `runtime.callbacks.register(...)` |
| `optimizer.instance_name = ...` | removed; a run has no instance name and there is no replacement |
| `optimizer.surrogate = ...` | `Optimizer(problem, surrogate=...)` |
| `comparator.eps_cv = ...` | `Optimizer(problem, comparator=sl.comparator.SingleObjective(constraint_rule=sl.comparator.constraint_rule.FeasibilityFirst(eps_cv=...)))`, or `sl.controller.EpsilonSchedule` / `runtime.request(sl.SetParameter("comparator.constraint_rule", "eps_cv", ...))` |

`strategy`, `comparator`, `termination`, and `initializer` assignments on `Optimizer` remain allowed and take effect when a new runtime is created. During an active run, direct assignment on the optimizer or any bound component is refused by the unchanged active-run rule; use `runtime.optimizer.pending`, `runtime.request(...)`, or a controller. In particular, replace a running algorithm with `runtime.request(sl.ReplaceComponent("strategy.algorithm", ...))` and change the relaxation with `runtime.request(sl.SetParameter("comparator.constraint_rule", "eps_cv", ...))`. The `Problem` assignments refused by #491 (`problem.comparator`, `problem.eps_cv`, `problem.eps_obj`, and `problem.handler`) raise `ValidationError` as described above.

For example, place the values at construction and runtime creation:

```python
import numpy as np
import saealib as sl

problem = sl.Problem(
    lambda x: float(np.sum(x**2)),
    dim=3,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-5.0] * 3,
    ub=[5.0] * 3,
)
optimizer = sl.Optimizer(
    problem,
    strategy=sl.strategy.IndividualBased(
        evaluation_ratio=0.2,
        algorithm=sl.algorithm.PSO(),
        acquisition=sl.acquisition.MeanPrediction(),
        evaluation_planner=sl.evaluation_planner.EvaluateAll(),
        feedback=sl.feedback.TrueOnly(),
    ),
    surrogate=sl.surrogate.manager.Local(
        sl.surrogate.RBF(kernel=sl.surrogate.rbf_kernel.Gaussian())
    ),
    comparator=sl.comparator.SingleObjective(
        constraint_rule=sl.comparator.constraint_rule.FeasibilityFirst(eps_cv=1e-3)
    ),
    initializer=sl.initializer.LHS(4, 2),
    termination=sl.max_fe(8),
)
with optimizer.create_runtime(
    seed=0, evaluator=sl.evaluator.Serial(), record=["summary"]
) as runtime:
    runtime.callbacks.register(sl.callback.RunStartEvent, lambda event: None)
    runtime.run()
```

## Replaced access paths

These common 0.1.0 expressions now raise an error. Use the replacement path instead.

| 0.1.0 usage | 0.2.0b1 error | Replacement |
|---|---|---|
| `optimizer.cbmanager.register(...)` | `'Optimizer' object has no attribute 'cbmanager'` | `runtime.callbacks.register(...)` |
| `optimizer.surrogate_manager.last_accuracy` | `'Optimizer' object has no attribute 'surrogate_manager'` | `runtime.optimizer.strategy.surrogate_manager.last_accuracy` on a strategy that has that child, such as `sl.strategy.IndividualBased` |
| A custom `Mutation` or `Crossover` that calls the `rng` argument directly | `'NoneType' object has no attribute 'random'` | Inside a run the operator role method receives `rng=None`; use `self.rng`, or `rng if rng is not None else self.rng` |
| `IslandModel(...).run()` | `module 'saealib' has no attribute 'IslandModel'`; `'Islands' object has no attribute 'run'` | `islands = sl.Islands([...], problem=problem)` with a separate `problem.derive()` for each island that has its own budget; run it with `with islands.create_runtime(seed=0) as runtime: runtime.run()` |
| Reading `problem.eps_cv` | `Problem has no attribute 'eps_cv'; use comparator.constraint_rule.FeasibilityFirst(eps_cv=...) in the comparator rule of Optimizer(problem, comparator=...), or register controller.EpsilonSchedule with Runtime.add_controller()` | Report feasibility with `result.feasible` or per-constraint `violation_from_value()` as in the [constraints tutorial](tutorials/constraints.md); the search-side relaxation is `comparator.constraint_rule.eps_cv` |
| Reading `ctx.lb`, `ctx.ub`, `ctx.dim`, `ctx.rng`, or `ctx.history` in a callback or component | `'OptimizationState' object has no attribute 'lb'` (and `ub`, `dim`, `rng`, `history`) | Use `state.problem.lb`, `state.problem.ub`, and `state.problem.dim`; in a component use `self.rng`; for history use `result.history`. Callback `event.ctx` is the same `OptimizationState` observation, and role methods no longer receive a `ctx` parameter |
| `event.archive.delete(...)` in a callback | `a published collection view has no attribute 'delete'` | No replacement: observations and published collections are read-only. Change working collections through components, strategies, transitions, `runtime.request(...)`, or `pending` before publication |

Each island that carries its own `max_fe` needs a problem copy from `problem.derive()`; passing the same `problem` to every island raises `ConfigurationError`.

```python
import numpy as np
import saealib as sl

p = sl.Problem(
    lambda x: float(np.sum(x**2)),
    dim=3,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-5.0] * 3,
    ub=[5.0] * 3,
)


def island(q, i):
    return sl.Optimizer(
        q,
        strategy=sl.strategy.Direct(
            n_offspring=2, algorithm=sl.algorithm.PSO()
        ),
        initializer=sl.initializer.LHS(4, 4, i),
        termination=sl.max_fe(12),
    )


try:
    sl.Islands([island(p, i) for i in (0, 1)], problem=p).create_runtime(seed=0)
except sl.ConfigurationError:
    print("same problem refused")

with sl.Islands(
    [island(p.derive(), i) for i in (0, 1)], problem=p
).create_runtime(seed=0) as runtime:
    runtime.run()
    print(runtime.result().fe)
```

(role-method-arguments)=
## Role method arguments

Many of the mismatched signatures in the table are refused at class definition with `ConfigurationError` (`role_signature_mismatch`). Others are not refused there and fail or are ignored at run time: an initializer that defines only the old 0.1.0 `initialize(self, provider, problem)` hook raises `NotImplementedError` naming `initial_candidates(population, archive, *, limit)` when a run requests its initial candidates; a custom `OptimizationStrategy` that implements only `step(self, ctx, provider)` raises an empty `NotImplementedError`, and a subclass of a bundled strategy that overrides `build_graph(provider)` is silently ignored; a `Mutation` or `Crossover` that calls the `rng` argument directly fails with `'NoneType' object has no attribute ...` (see above); a `Surrogate.post_fit` hook that reads `ctx.fe` keeps working, while one that reads `ctx.archive` raises `'Progress' object has no attribute 'archive'`; and a `TerminationCondition.__call__(self, ctx)` that reads `ctx.fe` keeps working. `ctx` was removed from role methods; use `self.problem`, `self.rng`, `self.progress`, `self.shared`, and `self.archives` instead. The table compares the 0.1.0 base-class signatures with the 0.2.0b1 ones; optional trailing parameters may be omitted or absorbed by `**kwargs` as described in [Custom components](tutorials/custom_components.md).

| Role or method | 0.1.0 | 0.2.0b1 |
|---|---|---|
| `Algorithm.ask` | `ask(self, request, state)` | `ask(self, population, archive, *, n_offspring, comparator)` |
| `Algorithm.tell` | `tell(self, feedback, state)` | `tell(self, population, offspring, feedback, *, comparator)` |
| `Initializer` | `initialize(self, provider, problem)` | `initial_candidates(self, population, archive, *, limit)` |
| `ParentSelection.select` | `select(self, ctx, population, n_pair, n_parents, rng=np.random.default_rng())` | `select(self, population, n_pair, n_parents, rng=None, *, comparator)` |
| `SurvivorSelection.select` | `select(self, ctx, pool, n_survivors)` | `select(self, pool, n_survivors, rng=None, *, first_child=None, comparator)` |
| `TrainingSet.build` | `build(self, archive, population, ctx, candidate_x=None)` | `build(self, archive, population, candidate_x=None, *, comparator=None, feature_encoder=None)` |
| `FeedbackBuilder.build` | `build(self, candidates, prediction, evaluation, evaluated_indices, ctx)` | `build(self, candidates, prediction, evaluation, evaluated_indices, problem=None, *, population, comparator)` |
| `EvaluationPlanner.plan` | `plan(self, candidates, acquisition, ctx)` | `plan(self, candidates, acquisition)` |
| `Comparator` | `compare(self, fa, cv_a, fb, cv_b)`; `compare_population(self, population, idx_a, idx_b)`; constructor takes `weights`, `eps_cv`, `eps_obj`, and optional `direction` | `order(self, group)`; `compare(self, group, idx_a, idx_b)`; `compare_population(..., *, direction=None)`; `sort_population(..., *, direction=None)`; constructor takes `weights`, `eps_obj`, and keyword-only `constraint_rule`, with no `direction` or `eps_cv` |
| `OptimizationStrategy` | `step(self, ctx, provider)`, `build_pipeline(provider)`, `build_graph(provider)` | `propose(self, population, archive, *, limit, comparator=None)`; `apply_results(self, results, population, archive, *, comparator=None)` |
| `AcquisitionFunction` | `prepare(self, archive, ctx=None)`; `evaluate(self, candidates_x, prediction, archive, ctx=None, *, prepared=...)` | `prepare(self, archive, rng=None, *, direction=None)`; `evaluate(self, candidates_x, prediction, archive, rng=None, *, prepared=..., direction=None)`; declared attributes `accepts`, `requires_uncertainty`, and `quantities` |
| `SurrogateManager` | `fit(self, archive, ctx=None)`; `predict(self, candidates_x, archive, ctx=None, *, refit=True)` | `fit(self, archive, *, population=None, comparator=None, feature_encoder=None)`; `predict(self, candidates_x, archive, *, refit=True, population=None, comparator=None, feature_encoder=None)` |
| `Surrogate.post_fit` hook | third argument is `OptimizationState` (`ctx`) | third argument is `self.progress` (`Progress`) |
| `Repair.repair` | handler classes such as `GradientRepairHandler` | `repair(self, x, *, constraints, lb, ub)` |
| `TerminationCondition` | `__call__(self, ctx)` | `is_terminated(self, state)`; `condition(ctx)` remains an ordinary entry forwarding the state |
| `Mutation` / `Crossover` `rng` parameter | default is a fresh `np.random.default_rng()` | default is `None`, which draws from `self.rng` bound to the operator |

The following 0.1.0 public names are removed in 0.2.0b1: `AsyncEvaluationScheduler`, `AskTellAlgorithm`, `Proposer`, `ProposalRequest`, `FeedbackConsumer`, `PollResult`, `RuntimeFactory`, `RuntimeRegistry`, `EvaluationPlanState`, `StatePatch`, `dump_preset`, and `load_defaults`. Use `sl.evaluator.Async` with a refilling strategy for asynchronous evaluation (or `sl.strategy.Direct()` for an algorithm that the refilling strategy refuses, such as `PSO`), and `saealib.save_preset(optimizer, path)` to write a preset; the remaining names have no replacement, and the current role methods replace the removed base-class and protocol names.

## Saved files, lookup errors, and logging

Saved presets from 0.1.0 (`schema_version: 1`, or an omitted version) and earlier 0.2.0 development schema versions 2 and 3 are converted once at the read boundary to `schema_version: 4` before validation by `load_preset()`, `minimize()`, `maximize()`, and `Optimizer.from_problem_file(..., preset=...)`. Conversion covers the component names in the tables below and all 61 0.1.0 class paths under `saealib.operators`, `saealib.policies`, `saealib.execution.initializer`, and `saealib.execution.evaluator`, as well as the moved `feedback_builder` key on strategy constructors; ordinary strings, `$literal` keys and bare string values, user module paths, and `shared` values stay as written. Presets saved by 0.1.0 GA runs with typed integer or categorical operators therefore load in 0.2.0b1, and their argument values such as `prob` are preserved. A 0.1.0 preset that stores the removed `rng` argument on a training set, such as `PairwiseComparisonSet`, still fails validation with an error naming `rng`; remove the stored argument. Unqualified built-in names convert only for the historical short registry names listed below; registered custom components keep their own names and parameters. Saving writes `schema_version: 4`, and only names are repaired: changed arguments and behavior still raise their normal errors. Schema version 4 documents are used as written.

`ExperimentConfig.from_yaml()` and `read_hdf5_trial()` convert the earlier top-level `history_channels` key to `record` at the read boundary and refuse a document that contains both. Preset files referenced by an experiment use the same preset conversion. New experiment configuration files, trial `meta.json` files, and HDF5 metadata write `record`; the library does not read or convert existing `meta.json` files.

`saealib.core.Configuration.to_spec()` and `saealib.registry.to_spec()` produce unversioned specs using current public paths or names and do not convert earlier names. `saealib.core.build_from_spec()`, `saealib.registry.build()`, and `saealib.registry.get()` do not convert earlier names; they raise `ValidationError` naming the current destination when an earlier name is known. Retired names have no working aliases: for names from earlier 0.2.0 development snapshots listed in the generated tables below, importing a retired module path, including with `importlib.util.find_spec()`, raises `ModuleNotFoundError` naming the new location or stating that the name is no longer public, and reading a retired attribute or method raises `AttributeError`. The four 0.1.0 subtrees `saealib.operators`, `saealib.policies`, `saealib.execution.initializer`, and `saealib.execution.evaluator` are mapped by the import finder and raise `ModuleNotFoundError` naming their current destinations; the other 0.1.0 module paths in the table above are not mapped and raise plain `ModuleNotFoundError` without a destination. Assigning or declaring a retired built-in component attribute raises `ConfigurationError`, and passing a retired constructor or function keyword raises `TypeError`. Names without a public replacement, such as the former `saealib.space.representation` names, report that they are no longer public. `register()` refuses the historical short built-in names and points to their module-qualified names.

Built-in log messages use the public module loggers `saealib.surrogate` (surrogate numerical warnings and debug messages) and `saealib.callback` (generation progress and warning messages). Configure those loggers; settings on `saealib.surrogate.rbf` or `saealib.callback.handlers` have no effect.

## Limits in 0.2.0b1

- `sl.evaluation_planner.Fidelity` and `sl.evaluation_planner.FidelityPromotion` (renamed from the 0.1.0 root names `saealib.FidelityEvaluation` and `saealib.FidelityPromotion`) are exported, but any configuration containing them is refused before a run with `ConfigurationError` (`fidelity_planner_unavailable`). Use a custom `sl.evaluation_planner.EvaluationPlanner` until they are replaced.
- Saving and resuming runs is not supported. `CheckpointCallback`, `experiment.latest_checkpoint()`, `experiment.resume_trial()`, and the `checkpoint_interval` option on `ExperimentConfig` and `run_trial()` raise `ConfigurationError`. The removed `OptimizationState.save()`/`load()` and `Optimizer.save_pickle()`/`load_pickle()` methods are absent and raise `AttributeError`. Checkpoint files from 0.1.0 are not migrated. `saealib --help` lists only `run`, while the direct `saealib resume --run ...` command is still accepted and exits with a configuration error saying that saving and resuming are not supported by the runtime in this version.
- Public names and APIs may change across 0.2.0 beta releases.
- `max_fe` is a soft limit checked between steps and can be exceeded by a started step; `Problem.hard_max_fe` is a strict limit that is never exceeded.
- Runtime overhead: in an observed benchmark of a 5-variable sphere with `max_fe=100` (101 actual true evaluations in each version), the median CPU time across five runs was about 1.3–1.4 s compared with about 0.8 s in 0.1.0, about 1.7 times as long. The relative overhead is most visible with cheap objective functions; timing varies by machine and Python environment.

## Earlier 0.2.0 development mappings

The generated tables below map public modules, names, paths, registry names, signatures, members, saved keys, and removed constants from earlier 0.2.0 development snapshots to the current API. They also cover 0.1.0 names that were shortened or moved during those changes. Old examples appear only on this page.

Earlier 0.2.0 development snapshots accepted `fidelity=` on `minimize()` and `maximize()`, and exported 15 string constants from the root (the constants listed in the generated table below). Neither was part of 0.1.0: its high-level functions did not take `fidelity=`, and it did not export those constants. In 0.2.0b1, `minimize(..., fidelity=...)` and `maximize(..., fidelity=...)` raise `ValidationError` naming the removal, and those constant names are not exported; use their literal values as listed in the table.

Before:

```python
from saealib import GA, CrossoverSBX, MutationPolynomial, SequentialSelection, TruncationSelection

algorithm = GA(
    crossover=CrossoverSBX(prob=0.9, eta=15),
    mutation=MutationPolynomial(eta=20, prob_var=0.3),
    parent_selection=SequentialSelection(),
    survivor_selection=TruncationSelection(),
)
```

After:

```python
import saealib as sl

algorithm = sl.algorithm.GA(
    crossover=sl.crossover.SBX(prob=0.9, eta=15),
    mutation=sl.mutation.Polynomial(eta=20, prob_var=0.3),
    parent_selection=sl.parent_selection.Sequential(),
    survivor_selection=sl.survivor_selection.Truncation(),
)
```

See [Canonical imports](api/imports.md) for the current public layers.

<!-- BEGIN GENERATED MIGRATION TABLES -->
## Public modules

Earlier public module paths that are no longer public modules, and their current public destinations.

| Before | After |
|---|---|
| `saealib.acquisition.archive_based` | `saealib.acquisition` |
| `saealib.acquisition.batch` | `saealib.acquisition` |
| `saealib.acquisition.ehvi` | `saealib.acquisition` |
| `saealib.acquisition.ei` | `saealib.acquisition` |
| `saealib.acquisition.lcb` | `saealib.acquisition` |
| `saealib.acquisition.mean` | `saealib.acquisition` |
| `saealib.acquisition.parego` | `saealib.acquisition` |
| `saealib.acquisition.pof` | `saealib.acquisition` |
| `saealib.acquisition.smsego` | `saealib.acquisition` |
| `saealib.acquisition.uncertainty` | `saealib.acquisition` |
| `saealib.acquisition.winrate` | `saealib.acquisition` |
| `saealib.algorithms` | `saealib.algorithm` |
| `saealib.algorithms.base` | `saealib.algorithm` |
| `saealib.algorithms.deap_algorithm` | `saealib.algorithm` |
| `saealib.algorithms.ga` | `saealib.algorithm` |
| `saealib.algorithms.genome_ga` | `saealib.algorithm` |
| `saealib.algorithms.pso` | `saealib.algorithm` |
| `saealib.algorithms.pymoo_algorithm` | `saealib.algorithm` |
| `saealib.benchmarks.dtlz` | `saealib.benchmarks` |
| `saealib.benchmarks.singleobj` | `saealib.benchmarks` |
| `saealib.benchmarks.zdt` | `saealib.benchmarks` |
| `saealib.callback.events` | `saealib.callback` |
| `saealib.callback.handlers` | `saealib.callback` |
| `saealib.callback.manager` | `saealib.callback` |
| `saealib.comparators` | `saealib.comparator`<br>`saealib.comparator.constraint_rule`<br>`saealib.comparator.dominator` |
| `saealib.comparators.comparators` | `saealib.comparator` |
| `saealib.comparators.dominance` | `saealib.comparator.dominator` |
| `saealib.comparators.nds` | `saealib.comparator` |
| `saealib.comparators.rules` | `saealib.comparator.constraint_rule` |
| `saealib.controllers` | `saealib.controller` |
| `saealib.crossover.crossover` | `saealib.crossover` |
| `saealib.crossover.deap_crossover` | `saealib.crossover` |
| `saealib.crossover.order` | `saealib.crossover` |
| `saealib.crossover.pymoo_crossover` | `saealib.crossover` |
| `saealib.evaluators` | `saealib.evaluator` |
| `saealib.execution.driving` | `saealib.execution.optimizer`<br>`saealib.execution.step_status`<br>`saealib.strategy` |
| `saealib.execution.transition` | `saealib.transition` |
| `saealib.identity` | `saealib.core` |
| `saealib.indicators.weight_vectors` | `saealib.indicators` |
| `saealib.initializers` | `saealib.initializer` |
| `saealib.initializers.base` | `saealib.initializer` |
| `saealib.initializers.initializer` | `saealib.initializer` |
| `saealib.mutation.deap_mutation` | `saealib.mutation` |
| `saealib.mutation.mutation` | `saealib.mutation` |
| `saealib.mutation.pymoo_mutation` | `saealib.mutation` |
| `saealib.mutation.representation` | `saealib.mutation` |
| `saealib.planning` | `saealib.evaluation_planner` |
| `saealib.population.archive` | `saealib.population`<br>`saealib.core` |
| `saealib.population.population` | `saealib.population` |
| `saealib.problem.problem` | `saealib.problem` |
| `saealib.problem.pymoo_problem` | `saealib.problem` |
| `saealib.problem.view` | `saealib.core` |
| `saealib.repair.repair` | `saealib.repair` |
| `saealib.selection` | `saealib.parent_selection`<br>`saealib.survivor_selection`<br>`saealib.algorithm` |
| `saealib.selection.dedup` | `saealib.algorithm` |
| `saealib.selection.selection` | `saealib.parent_selection`<br>`saealib.survivor_selection` |
| `saealib.space.object_space` | `saealib.space` |
| `saealib.space.permutation` | `saealib.space` |
| `saealib.space.representation` | No longer public |
| `saealib.space.sequence` | `saealib.space` |
| `saealib.space.services` | `saealib.core`<br>`saealib.space` |
| `saealib.space.space` | `saealib.core`<br>`saealib.space` |
| `saealib.space.vector` | `saealib.space` |
| `saealib.strategies` | `saealib.strategy` |
| `saealib.strategies.base` | `saealib.strategy` |
| `saealib.strategies.direct` | `saealib.strategy` |
| `saealib.strategies.gb` | `saealib.strategy` |
| `saealib.strategies.ib` | `saealib.strategy` |
| `saealib.strategies.ps` | `saealib.strategy` |
| `saealib.surrogate.accuracy` | `saealib.surrogate.accuracy_evaluator`<br>`saealib.surrogate.metric` |
| `saealib.surrogate.learning` | `saealib.surrogate.fit_scope`<br>`saealib.surrogate.rows`<br>`saealib.surrogate.training_set` |
| `saealib.surrogate.per_objective` | `saealib.surrogate` |
| `saealib.surrogate.prediction` | `saealib.surrogate` |
| `saealib.surrogate.rbf` | `saealib.surrogate` |
| `saealib.surrogate.rbf_kernels` | `saealib.surrogate.rbf_kernel` |
| `saealib.surrogate.single` | `saealib.surrogate.manager` |
| `saealib.surrogate.sklearn_surrogate` | `saealib.surrogate` |
| `saealib.surrogate.switching` | `saealib.surrogate.switcher` |
| `saealib.surrogate.torch_surrogate` | `saealib.surrogate` |
| `saealib.transforms` | `saealib.transform` |

## Public names

Public names whose spelling or public location changed, with their current public path.

| Before | After |
|---|---|
| `AccuracyBasedSurrogateSwitcher` | `saealib.surrogate.switcher.AccuracyBasedSurrogateSwitcher` |
| `AccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.AccuracyEvaluator` |
| `AcquisitionFunction` | `saealib.acquisition.AcquisitionFunction` |
| `Algorithm` | `saealib.algorithm.Algorithm` |
| `ArchiveMixin` | `saealib.core.ArchiveMixin` |
| `ArchiveObjectiveSet` | `saealib.surrogate.training_set.ArchiveObjective` |
| `AsyncEvaluator` | `saealib.evaluator.Async` |
| `BatchExpectedImprovement` | `saealib.acquisition.BatchExpectedImprovement` |
| `BoundReflect` | `saealib.repair.BoundReflect` |
| `BoundReinit` | `saealib.repair.BoundReinit` |
| `BoundsScaling` | `saealib.transform.BoundsScaling` |
| `CORSDistance` | `saealib.acquisition.CORSDistance` |
| `Chain` | `saealib.transition.Chain` |
| `Comparator` | `saealib.comparator.Comparator` |
| `ComparatorWorstFallback` | `saealib.feedback.ComparatorWorstFallback` |
| `ComparisonSurrogate` | `saealib.surrogate.ComparisonSurrogate` |
| `CompositeAcquisition` | `saealib.acquisition.Composite` |
| `CompositeSurrogateManager` | `saealib.surrogate.manager.Composite` |
| `ConstraintObjectiveSet` | `saealib.surrogate.training_set.ConstraintObjective` |
| `ConstraintRule` | `saealib.comparator.constraint_rule.ConstraintRule` |
| `Controller` | `saealib.controller.Controller` |
| `Crossover` | `saealib.crossover.Crossover` |
| `CrossoverBLXAlpha` | `saealib.crossover.BLXAlpha` |
| `CrossoverCategorical` | `saealib.crossover.Categorical` |
| `CrossoverIntegerSBX` | `saealib.crossover.IntegerSBX` |
| `CrossoverOnePoint` | `saealib.crossover.OnePoint` |
| `CrossoverSBX` | `saealib.crossover.SBX` |
| `CrossoverTwoPoint` | `saealib.crossover.TwoPoint` |
| `CrossoverUniform` | `saealib.crossover.Uniform` |
| `CubicKernel` | `saealib.surrogate.rbf_kernel.Cubic` |
| `DeapCrossover` | `saealib.crossover.Deap` |
| `DeapGenerateUpdateAlgorithm` | `saealib.algorithm.DeapGenerateUpdate` |
| `DeapMutation` | `saealib.mutation.Deap` |
| `Decomposition` | `saealib.decomposition.Decomposition` |
| `DecompositionComparator` | `saealib.comparator.Decomposition` |
| `DirectStrategy` | `saealib.strategy.Direct` |
| `Dominator` | `saealib.comparator.dominator.Dominator` |
| `DuplicateElimination` | `saealib.algorithm.DuplicateElimination` |
| `EHVIAcquisition` | `saealib.acquisition.EHVI` |
| `EpsilonDominanceComparator` | `saealib.comparator.EpsilonDominance` |
| `EpsilonDominator` | `saealib.comparator.dominator.Epsilon` |
| `EpsilonSchedule` | `saealib.controller.EpsilonSchedule` |
| `EvaluateAll` | `saealib.evaluation_planner.EvaluateAll` |
| `EvaluateRequest` | `saealib.transition.EvaluateRows` |
| `EvaluationAdapter` | `saealib.evaluator.EvaluationAdapter` |
| `EvaluationErrorInfo` | `saealib.evaluator.EvaluationErrorInfo` |
| `EvaluationHandle` | `saealib.evaluator.EvaluationHandle` |
| `EvaluationLimits` | `saealib.evaluator.EvaluationLimits` |
| `EvaluationOutcome` | `saealib.transition.EvaluatedRows` |
| `EvaluationPlan` | `saealib.evaluation_planner.EvaluationPlan` |
| `EvaluationPlanner` | `saealib.evaluation_planner.EvaluationPlanner` |
| `EvaluationQuery` | `saealib.evaluator.EvaluationQuery` |
| `EvaluationRequest` | `saealib.evaluator.EvaluationRequest` |
| `EvaluationResult` | `saealib.evaluator.EvaluationResult` |
| `EvaluationStatus` | `saealib.evaluator.EvaluationStatus` |
| `EvaluationUpdate` | `saealib.evaluator.EvaluationUpdate` |
| `Evaluator` | `saealib.evaluator.Evaluator` |
| `ExpectedImprovement` | `saealib.acquisition.ExpectedImprovement` |
| `FeasibilityClassificationSet` | `saealib.surrogate.training_set.FeasibilityClassification` |
| `FeasibilityFirst` | `saealib.comparator.constraint_rule.FeasibilityFirst` |
| `FeedbackBuilder` | `saealib.feedback.FeedbackBuilder` |
| `FidelityEvaluation` | `saealib.evaluation_planner.Fidelity` |
| `FidelityPromotion` | `saealib.evaluation_planner.FidelityPromotion` |
| `FixedSchedule` | `saealib.controller.FixedSchedule` |
| `GA` | `saealib.algorithm.GA` |
| `GaussianKernel` | `saealib.surrogate.rbf_kernel.Gaussian` |
| `GenCtrlSwitcher` | `saealib.surrogate.switcher.GenCtrl` |
| `GenerationBasedStrategy` | `saealib.strategy.GenerationBased` |
| `GenomeGA` | `saealib.algorithm.GenomeGA` |
| `GenomeInitializer` | `saealib.initializer.Genome` |
| `GlobalSurrogateManager` | `saealib.surrogate.manager.Global` |
| `GradientRepair` | `saealib.repair.Gradient` |
| `HeldOutAccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.HeldOut` |
| `HypervolumeComparator` | `saealib.comparator.Hypervolume` |
| `IndividualBasedStrategy` | `saealib.strategy.IndividualBased` |
| `Initializer` | `saealib.initializer.Initializer` |
| `InverseDensityAcquisition` | `saealib.acquisition.InverseDensity` |
| `JoblibEvaluator` | `saealib.evaluator.Joblib` |
| `KFoldAccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.KFold` |
| `KNNConstraintObjectiveSet` | `saealib.surrogate.training_set.KNNConstraintObjective` |
| `KNNObjectiveSet` | `saealib.surrogate.training_set.KNNObjective` |
| `LHSInitializer` | `saealib.initializer.LHS` |
| `LOOAccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.LOO` |
| `LevelBasedSet` | `saealib.surrogate.training_set.LevelBased` |
| `LinearKernel` | `saealib.surrogate.rbf_kernel.Linear` |
| `LinearRankSelection` | `saealib.parent_selection.LinearRank` |
| `LocalSurrogateManager` | `saealib.surrogate.manager.Local` |
| `LogTransform` | `saealib.transform.Log` |
| `LowerConfidenceBound` | `saealib.acquisition.LowerConfidenceBound` |
| `ManagerSwitcher` | `saealib.surrogate.switcher.Manager` |
| `MaternKernel` | `saealib.surrogate.rbf_kernel.Matern` |
| `MaxUncertainty` | `saealib.acquisition.MaxUncertainty` |
| `MaximinDistanceAcquisition` | `saealib.acquisition.MaximinDistance` |
| `MeanPrediction` | `saealib.acquisition.MeanPrediction` |
| `MixedFeedback` | `saealib.feedback.Mixed` |
| `MultiquadricKernel` | `saealib.surrogate.rbf_kernel.Multiquadric` |
| `Mutation` | `saealib.mutation.Mutation` |
| `MutationCategorical` | `saealib.mutation.Categorical` |
| `MutationGaussian` | `saealib.mutation.Gaussian` |
| `MutationIntegerUniform` | `saealib.mutation.IntegerUniform` |
| `MutationPolynomial` | `saealib.mutation.Polynomial` |
| `MutationUniform` | `saealib.mutation.Uniform` |
| `NSGA2Comparator` | `saealib.comparator.NSGA2` |
| `NSGA3Comparator` | `saealib.comparator.NSGA3` |
| `NearestRows` | `saealib.surrogate.rows.Nearest` |
| `NoFeedback` | `saealib.feedback.NoFeedback` |
| `NoveltyAcquisition` | `saealib.acquisition.Novelty` |
| `OptimizationState` | `saealib.core.OptimizationState` |
| `OptimizationStrategy` | `saealib.strategy.OptimizationStrategy` |
| `OrderCrossover` | `saealib.crossover.Order` |
| `PBIDecomposition` | `saealib.decomposition.PBI` |
| `PSO` | `saealib.algorithm.PSO` |
| `PairwiseComparisonSet` | `saealib.surrogate.training_set.PairwiseComparison` |
| `PairwiseSurrogateManager` | `saealib.surrogate.manager.Pairwise` |
| `ParEGOAcquisition` | `saealib.acquisition.ParEGO` |
| `ParameterSchedule` | `saealib.controller.ParameterSchedule` |
| `ParentSelection` | `saealib.parent_selection.ParentSelection` |
| `ParetoComparator` | `saealib.comparator.Pareto` |
| `ParetoDominator` | `saealib.comparator.dominator.Pareto` |
| `ParetoMixin` | `saealib.core.ParetoMixin` |
| `Penalty` | `saealib.comparator.constraint_rule.Penalty` |
| `PendingEvaluation` | `saealib.evaluator.PendingEvaluation` |
| `PerCandidate` | `saealib.surrogate.fit_scope.PerCandidate` |
| `PerObjectiveSurrogate` | `saealib.surrogate.PerObjective` |
| `PointwiseAcquisition` | `saealib.acquisition.PointwiseAcquisition` |
| `PostCrossover` | `saealib.crossover.Post` |
| `PostFitComparisonSurrogate` | `saealib.surrogate.PostFitComparison` |
| `PostFitSurrogate` | `saealib.surrogate.PostFitSurrogate` |
| `PostMutation` | `saealib.mutation.Post` |
| `PreSelectionStrategy` | `saealib.strategy.PreSelection` |
| `PredictedFeedback` | `saealib.feedback.Predicted` |
| `PredictionChannel` | `saealib.PredictedQuantity` |
| `ProbabilityOfFeasibility` | `saealib.acquisition.ProbabilityOfFeasibility` |
| `ProblemView` | `saealib.core.ProblemView` |
| `ProductOfFeasibility` | `saealib.acquisition.ProductOfFeasibility` |
| `PymooAlgorithm` | `saealib.algorithm.Pymoo` |
| `PymooCrossover` | `saealib.crossover.Pymoo` |
| `PymooMutation` | `saealib.mutation.Pymoo` |
| `R2Score` | `saealib.surrogate.metric.R2Score` |
| `RBFKernel` | `saealib.surrogate.rbf_kernel.RBFKernel` |
| `RBFSurrogate` | `saealib.surrogate.RBF` |
| `RMSE` | `saealib.surrogate.metric.RMSE` |
| `RNSGA2Comparator` | `saealib.comparator.RNSGA2` |
| `RandomInitializer` | `saealib.initializer.Random` |
| `RangeScaling` | `saealib.transform.RangeScaling` |
| `RatioEvaluation` | `saealib.evaluation_planner.Ratio` |
| `ReferencePointComparisonSet` | `saealib.surrogate.training_set.ReferencePointComparison` |
| `RegressionSurrogate` | `saealib.surrogate.RegressionSurrogate` |
| `Repair` | `saealib.repair.Repair` |
| `RepeatedEvaluation` | `saealib.evaluation_planner.Repeated` |
| `ReplicateSummary` | `saealib.evaluation_planner.ReplicateSummary` |
| `RoleCallEvent` | `saealib.core.RoleCallEvent` |
| `SMSEGOAcquisition` | `saealib.acquisition.SMSEGO` |
| `SPEA2Comparator` | `saealib.comparator.SPEA2` |
| `SequenceMutation` | `saealib.mutation.Sequence` |
| `SequentialSelection` | `saealib.parent_selection.Sequential` |
| `SerialEvaluator` | `saealib.evaluator.Serial` |
| `SingleObjectiveComparator` | `saealib.comparator.SingleObjective` |
| `SingleSurrogateManager` | `saealib.surrogate.manager.Single` |
| `SklearnClassificationSurrogate` | `saealib.surrogate.SklearnClassificationSurrogate` |
| `SklearnGPRSurrogate` | `saealib.surrogate.SklearnGPR` |
| `SklearnLGBMSurrogate` | `saealib.surrogate.SklearnLGBM` |
| `SklearnNNSurrogate` | `saealib.surrogate.SklearnNN` |
| `SklearnRFCClassificationSurrogate` | `saealib.surrogate.SklearnRFCClassification` |
| `SklearnRFRSurrogate` | `saealib.surrogate.SklearnRFR` |
| `SklearnSVCClassificationSurrogate` | `saealib.surrogate.SklearnSVCClassification` |
| `SklearnSVMSurrogate` | `saealib.surrogate.SklearnSVM` |
| `SklearnSurrogate` | `saealib.surrogate.SklearnSurrogate` |
| `SklearnXGBSurrogate` | `saealib.surrogate.SklearnXGB` |
| `SmoothedController` | `saealib.controller.Smoothed` |
| `SobolInitializer` | `saealib.initializer.Sobol` |
| `SpearmanCorrelation` | `saealib.surrogate.metric.SpearmanCorrelation` |
| `StagedColumns` | `saealib.transition.StagedColumns` |
| `StagnationController` | `saealib.controller.Stagnation` |
| `StandardScaling` | `saealib.transform.StandardScaling` |
| `SteadyStateStrategy` | `saealib.strategy.SteadyState` |
| `StochasticRanking` | `saealib.comparator.constraint_rule.StochasticRanking` |
| `StrategySwitcher` | `saealib.surrogate.switcher.Strategy` |
| `Surrogate` | `saealib.surrogate.Surrogate` |
| `SurrogateAccuracyMetric` | `saealib.surrogate.metric.SurrogateAccuracyMetric` |
| `SurrogateManager` | `saealib.surrogate.manager.SurrogateManager` |
| `SurvivorSelection` | `saealib.survivor_selection.SurvivorSelection` |
| `SwapMutation` | `saealib.mutation.Swap` |
| `TchebycheffDecomposition` | `saealib.decomposition.Tchebycheff` |
| `ThinPlateSplineKernel` | `saealib.surrogate.rbf_kernel.ThinPlateSpline` |
| `ThresholdController` | `saealib.controller.Threshold` |
| `TopKBipartitionSet` | `saealib.surrogate.training_set.TopKBipartition` |
| `TopKEvaluation` | `saealib.evaluation_planner.TopK` |
| `TorchSurrogate` | `saealib.surrogate.Torch` |
| `TournamentSelection` | `saealib.parent_selection.Tournament` |
| `TrainingSet` | `saealib.surrogate.training_set.TrainingSet` |
| `Transition` | `saealib.transition.Transition` |
| `TransitionContext` | `saealib.transition.TransitionContext` |
| `TrueOnlyFeedback` | `saealib.feedback.TrueOnly` |
| `TruncationSelection` | `saealib.survivor_selection.Truncation` |
| `ViolationAggregator` | `saealib.problem.ViolationAggregator` |
| `WeightedSumComparator` | `saealib.comparator.WeightedSum` |
| `WeightedSumDecomposition` | `saealib.decomposition.WeightedSum` |
| `WinRateAcquisition` | `saealib.acquisition.WinRate` |
| `aggregate_replicates` | `saealib.evaluation_planner.aggregate_replicates` |
| `chain` | `saealib.transition.chain` |

## Public paths

Earlier paths at the root and public modules, with their current public path.

| Before | After |
|---|---|
| `saealib.AccuracyBasedSurrogateSwitcher` | `saealib.surrogate.switcher.AccuracyBasedSurrogateSwitcher` |
| `saealib.AccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.AccuracyEvaluator` |
| `saealib.AcquisitionFunction` | `saealib.acquisition.AcquisitionFunction` |
| `saealib.Algorithm` | `saealib.algorithm.Algorithm` |
| `saealib.ArchiveMixin` | `saealib.core.ArchiveMixin` |
| `saealib.ArchiveObjectiveSet` | `saealib.surrogate.training_set.ArchiveObjective` |
| `saealib.AsyncEvaluator` | `saealib.evaluator.Async` |
| `saealib.BatchExpectedImprovement` | `saealib.acquisition.BatchExpectedImprovement` |
| `saealib.BoundReflect` | `saealib.repair.BoundReflect` |
| `saealib.BoundReinit` | `saealib.repair.BoundReinit` |
| `saealib.BoundsScaling` | `saealib.transform.BoundsScaling` |
| `saealib.CORSDistance` | `saealib.acquisition.CORSDistance` |
| `saealib.Chain` | `saealib.transition.Chain` |
| `saealib.Comparator` | `saealib.comparator.Comparator` |
| `saealib.ComparatorWorstFallback` | `saealib.feedback.ComparatorWorstFallback` |
| `saealib.ComparisonSurrogate` | `saealib.surrogate.ComparisonSurrogate` |
| `saealib.CompositeAcquisition` | `saealib.acquisition.Composite` |
| `saealib.CompositeSurrogateManager` | `saealib.surrogate.manager.Composite` |
| `saealib.ConstraintObjectiveSet` | `saealib.surrogate.training_set.ConstraintObjective` |
| `saealib.ConstraintRule` | `saealib.comparator.constraint_rule.ConstraintRule` |
| `saealib.Controller` | `saealib.controller.Controller` |
| `saealib.Crossover` | `saealib.crossover.Crossover` |
| `saealib.CrossoverBLXAlpha` | `saealib.crossover.BLXAlpha` |
| `saealib.CrossoverCategorical` | `saealib.crossover.Categorical` |
| `saealib.CrossoverIntegerSBX` | `saealib.crossover.IntegerSBX` |
| `saealib.CrossoverOnePoint` | `saealib.crossover.OnePoint` |
| `saealib.CrossoverSBX` | `saealib.crossover.SBX` |
| `saealib.CrossoverTwoPoint` | `saealib.crossover.TwoPoint` |
| `saealib.CrossoverUniform` | `saealib.crossover.Uniform` |
| `saealib.CubicKernel` | `saealib.surrogate.rbf_kernel.Cubic` |
| `saealib.Decomposition` | `saealib.decomposition.Decomposition` |
| `saealib.DecompositionComparator` | `saealib.comparator.Decomposition` |
| `saealib.DirectStrategy` | `saealib.strategy.Direct` |
| `saealib.Dominator` | `saealib.comparator.dominator.Dominator` |
| `saealib.DuplicateElimination` | `saealib.algorithm.DuplicateElimination` |
| `saealib.EHVIAcquisition` | `saealib.acquisition.EHVI` |
| `saealib.EpsilonDominanceComparator` | `saealib.comparator.EpsilonDominance` |
| `saealib.EpsilonDominator` | `saealib.comparator.dominator.Epsilon` |
| `saealib.EpsilonSchedule` | `saealib.controller.EpsilonSchedule` |
| `saealib.EvaluateAll` | `saealib.evaluation_planner.EvaluateAll` |
| `saealib.EvaluateRequest` | `saealib.transition.EvaluateRows` |
| `saealib.EvaluationAdapter` | `saealib.evaluator.EvaluationAdapter` |
| `saealib.EvaluationErrorInfo` | `saealib.evaluator.EvaluationErrorInfo` |
| `saealib.EvaluationHandle` | `saealib.evaluator.EvaluationHandle` |
| `saealib.EvaluationLimits` | `saealib.evaluator.EvaluationLimits` |
| `saealib.EvaluationOutcome` | `saealib.transition.EvaluatedRows` |
| `saealib.EvaluationPlan` | `saealib.evaluation_planner.EvaluationPlan` |
| `saealib.EvaluationPlanner` | `saealib.evaluation_planner.EvaluationPlanner` |
| `saealib.EvaluationQuery` | `saealib.evaluator.EvaluationQuery` |
| `saealib.EvaluationRequest` | `saealib.evaluator.EvaluationRequest` |
| `saealib.EvaluationResult` | `saealib.evaluator.EvaluationResult` |
| `saealib.EvaluationStatus` | `saealib.evaluator.EvaluationStatus` |
| `saealib.EvaluationUpdate` | `saealib.evaluator.EvaluationUpdate` |
| `saealib.Evaluator` | `saealib.evaluator.Evaluator` |
| `saealib.ExpectedImprovement` | `saealib.acquisition.ExpectedImprovement` |
| `saealib.FeasibilityClassificationSet` | `saealib.surrogate.training_set.FeasibilityClassification` |
| `saealib.FeasibilityFirst` | `saealib.comparator.constraint_rule.FeasibilityFirst` |
| `saealib.FeedbackBuilder` | `saealib.feedback.FeedbackBuilder` |
| `saealib.FidelityEvaluation` | `saealib.evaluation_planner.Fidelity` |
| `saealib.FidelityPromotion` | `saealib.evaluation_planner.FidelityPromotion` |
| `saealib.FixedSchedule` | `saealib.controller.FixedSchedule` |
| `saealib.GA` | `saealib.algorithm.GA` |
| `saealib.GaussianKernel` | `saealib.surrogate.rbf_kernel.Gaussian` |
| `saealib.GenCtrlSwitcher` | `saealib.surrogate.switcher.GenCtrl` |
| `saealib.GenerationBasedStrategy` | `saealib.strategy.GenerationBased` |
| `saealib.GenomeGA` | `saealib.algorithm.GenomeGA` |
| `saealib.GenomeInitializer` | `saealib.initializer.Genome` |
| `saealib.GlobalSurrogateManager` | `saealib.surrogate.manager.Global` |
| `saealib.GradientRepair` | `saealib.repair.Gradient` |
| `saealib.HeldOutAccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.HeldOut` |
| `saealib.HypervolumeComparator` | `saealib.comparator.Hypervolume` |
| `saealib.IndividualBasedStrategy` | `saealib.strategy.IndividualBased` |
| `saealib.Initializer` | `saealib.initializer.Initializer` |
| `saealib.InverseDensityAcquisition` | `saealib.acquisition.InverseDensity` |
| `saealib.JoblibEvaluator` | `saealib.evaluator.Joblib` |
| `saealib.KFoldAccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.KFold` |
| `saealib.KNNConstraintObjectiveSet` | `saealib.surrogate.training_set.KNNConstraintObjective` |
| `saealib.KNNObjectiveSet` | `saealib.surrogate.training_set.KNNObjective` |
| `saealib.LHSInitializer` | `saealib.initializer.LHS` |
| `saealib.LOOAccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.LOO` |
| `saealib.LevelBasedSet` | `saealib.surrogate.training_set.LevelBased` |
| `saealib.LinearKernel` | `saealib.surrogate.rbf_kernel.Linear` |
| `saealib.LinearRankSelection` | `saealib.parent_selection.LinearRank` |
| `saealib.LocalSurrogateManager` | `saealib.surrogate.manager.Local` |
| `saealib.LogTransform` | `saealib.transform.Log` |
| `saealib.LowerConfidenceBound` | `saealib.acquisition.LowerConfidenceBound` |
| `saealib.ManagerSwitcher` | `saealib.surrogate.switcher.Manager` |
| `saealib.MaternKernel` | `saealib.surrogate.rbf_kernel.Matern` |
| `saealib.MaxUncertainty` | `saealib.acquisition.MaxUncertainty` |
| `saealib.MaximinDistanceAcquisition` | `saealib.acquisition.MaximinDistance` |
| `saealib.MeanPrediction` | `saealib.acquisition.MeanPrediction` |
| `saealib.MixedFeedback` | `saealib.feedback.Mixed` |
| `saealib.MultiquadricKernel` | `saealib.surrogate.rbf_kernel.Multiquadric` |
| `saealib.Mutation` | `saealib.mutation.Mutation` |
| `saealib.MutationCategorical` | `saealib.mutation.Categorical` |
| `saealib.MutationGaussian` | `saealib.mutation.Gaussian` |
| `saealib.MutationIntegerUniform` | `saealib.mutation.IntegerUniform` |
| `saealib.MutationPolynomial` | `saealib.mutation.Polynomial` |
| `saealib.MutationUniform` | `saealib.mutation.Uniform` |
| `saealib.NSGA2Comparator` | `saealib.comparator.NSGA2` |
| `saealib.NSGA3Comparator` | `saealib.comparator.NSGA3` |
| `saealib.NearestRows` | `saealib.surrogate.rows.Nearest` |
| `saealib.NoFeedback` | `saealib.feedback.NoFeedback` |
| `saealib.NoveltyAcquisition` | `saealib.acquisition.Novelty` |
| `saealib.OptimizationState` | `saealib.core.OptimizationState` |
| `saealib.OptimizationStrategy` | `saealib.strategy.OptimizationStrategy` |
| `saealib.OrderCrossover` | `saealib.crossover.Order` |
| `saealib.PBIDecomposition` | `saealib.decomposition.PBI` |
| `saealib.PSO` | `saealib.algorithm.PSO` |
| `saealib.PairwiseComparisonSet` | `saealib.surrogate.training_set.PairwiseComparison` |
| `saealib.PairwiseSurrogateManager` | `saealib.surrogate.manager.Pairwise` |
| `saealib.ParEGOAcquisition` | `saealib.acquisition.ParEGO` |
| `saealib.ParameterSchedule` | `saealib.controller.ParameterSchedule` |
| `saealib.ParentSelection` | `saealib.parent_selection.ParentSelection` |
| `saealib.ParetoComparator` | `saealib.comparator.Pareto` |
| `saealib.ParetoDominator` | `saealib.comparator.dominator.Pareto` |
| `saealib.ParetoMixin` | `saealib.core.ParetoMixin` |
| `saealib.Penalty` | `saealib.comparator.constraint_rule.Penalty` |
| `saealib.PendingEvaluation` | `saealib.evaluator.PendingEvaluation` |
| `saealib.PerCandidate` | `saealib.surrogate.fit_scope.PerCandidate` |
| `saealib.PerObjectiveSurrogate` | `saealib.surrogate.PerObjective` |
| `saealib.PointwiseAcquisition` | `saealib.acquisition.PointwiseAcquisition` |
| `saealib.PostCrossover` | `saealib.crossover.Post` |
| `saealib.PostFitComparisonSurrogate` | `saealib.surrogate.PostFitComparison` |
| `saealib.PostFitSurrogate` | `saealib.surrogate.PostFitSurrogate` |
| `saealib.PostMutation` | `saealib.mutation.Post` |
| `saealib.PreSelectionStrategy` | `saealib.strategy.PreSelection` |
| `saealib.PredictedFeedback` | `saealib.feedback.Predicted` |
| `saealib.PredictionChannel` | `saealib.PredictedQuantity` |
| `saealib.ProbabilityOfFeasibility` | `saealib.acquisition.ProbabilityOfFeasibility` |
| `saealib.ProblemView` | `saealib.core.ProblemView` |
| `saealib.ProductOfFeasibility` | `saealib.acquisition.ProductOfFeasibility` |
| `saealib.PymooAlgorithm` | `saealib.algorithm.Pymoo` |
| `saealib.PymooCrossover` | `saealib.crossover.Pymoo` |
| `saealib.PymooMutation` | `saealib.mutation.Pymoo` |
| `saealib.R2Score` | `saealib.surrogate.metric.R2Score` |
| `saealib.RBFKernel` | `saealib.surrogate.rbf_kernel.RBFKernel` |
| `saealib.RBFSurrogate` | `saealib.surrogate.RBF` |
| `saealib.RMSE` | `saealib.surrogate.metric.RMSE` |
| `saealib.RNSGA2Comparator` | `saealib.comparator.RNSGA2` |
| `saealib.RandomInitializer` | `saealib.initializer.Random` |
| `saealib.RangeScaling` | `saealib.transform.RangeScaling` |
| `saealib.RatioEvaluation` | `saealib.evaluation_planner.Ratio` |
| `saealib.ReferencePointComparisonSet` | `saealib.surrogate.training_set.ReferencePointComparison` |
| `saealib.RegressionSurrogate` | `saealib.surrogate.RegressionSurrogate` |
| `saealib.Repair` | `saealib.repair.Repair` |
| `saealib.RepeatedEvaluation` | `saealib.evaluation_planner.Repeated` |
| `saealib.ReplicateSummary` | `saealib.evaluation_planner.ReplicateSummary` |
| `saealib.RoleCallEvent` | `saealib.core.RoleCallEvent` |
| `saealib.SMSEGOAcquisition` | `saealib.acquisition.SMSEGO` |
| `saealib.SPEA2Comparator` | `saealib.comparator.SPEA2` |
| `saealib.SequenceMutation` | `saealib.mutation.Sequence` |
| `saealib.SequentialSelection` | `saealib.parent_selection.Sequential` |
| `saealib.SerialEvaluator` | `saealib.evaluator.Serial` |
| `saealib.SingleObjectiveComparator` | `saealib.comparator.SingleObjective` |
| `saealib.SklearnClassificationSurrogate` | `saealib.surrogate.SklearnClassificationSurrogate` |
| `saealib.SklearnGPRSurrogate` | `saealib.surrogate.SklearnGPR` |
| `saealib.SklearnLGBMSurrogate` | `saealib.surrogate.SklearnLGBM` |
| `saealib.SklearnNNSurrogate` | `saealib.surrogate.SklearnNN` |
| `saealib.SklearnRFCClassificationSurrogate` | `saealib.surrogate.SklearnRFCClassification` |
| `saealib.SklearnRFRSurrogate` | `saealib.surrogate.SklearnRFR` |
| `saealib.SklearnSVCClassificationSurrogate` | `saealib.surrogate.SklearnSVCClassification` |
| `saealib.SklearnSVMSurrogate` | `saealib.surrogate.SklearnSVM` |
| `saealib.SklearnSurrogate` | `saealib.surrogate.SklearnSurrogate` |
| `saealib.SklearnXGBSurrogate` | `saealib.surrogate.SklearnXGB` |
| `saealib.SmoothedController` | `saealib.controller.Smoothed` |
| `saealib.SobolInitializer` | `saealib.initializer.Sobol` |
| `saealib.SpearmanCorrelation` | `saealib.surrogate.metric.SpearmanCorrelation` |
| `saealib.StagedColumns` | `saealib.transition.StagedColumns` |
| `saealib.StagnationController` | `saealib.controller.Stagnation` |
| `saealib.StandardScaling` | `saealib.transform.StandardScaling` |
| `saealib.SteadyStateStrategy` | `saealib.strategy.SteadyState` |
| `saealib.StochasticRanking` | `saealib.comparator.constraint_rule.StochasticRanking` |
| `saealib.StrategySwitcher` | `saealib.surrogate.switcher.Strategy` |
| `saealib.Surrogate` | `saealib.surrogate.Surrogate` |
| `saealib.SurrogateAccuracyMetric` | `saealib.surrogate.metric.SurrogateAccuracyMetric` |
| `saealib.SurrogateManager` | `saealib.surrogate.manager.SurrogateManager` |
| `saealib.SurvivorSelection` | `saealib.survivor_selection.SurvivorSelection` |
| `saealib.SwapMutation` | `saealib.mutation.Swap` |
| `saealib.TchebycheffDecomposition` | `saealib.decomposition.Tchebycheff` |
| `saealib.ThinPlateSplineKernel` | `saealib.surrogate.rbf_kernel.ThinPlateSpline` |
| `saealib.ThresholdController` | `saealib.controller.Threshold` |
| `saealib.TopKBipartitionSet` | `saealib.surrogate.training_set.TopKBipartition` |
| `saealib.TopKEvaluation` | `saealib.evaluation_planner.TopK` |
| `saealib.TorchSurrogate` | `saealib.surrogate.Torch` |
| `saealib.TournamentSelection` | `saealib.parent_selection.Tournament` |
| `saealib.TrainingSet` | `saealib.surrogate.training_set.TrainingSet` |
| `saealib.Transition` | `saealib.transition.Transition` |
| `saealib.TransitionContext` | `saealib.transition.TransitionContext` |
| `saealib.TrueOnlyFeedback` | `saealib.feedback.TrueOnly` |
| `saealib.TruncationSelection` | `saealib.survivor_selection.Truncation` |
| `saealib.ViolationAggregator` | `saealib.problem.ViolationAggregator` |
| `saealib.WeightedSumComparator` | `saealib.comparator.WeightedSum` |
| `saealib.WeightedSumDecomposition` | `saealib.decomposition.WeightedSum` |
| `saealib.WinRateAcquisition` | `saealib.acquisition.WinRate` |
| `saealib.acquisition.CompositeAcquisition` | `saealib.acquisition.Composite` |
| `saealib.acquisition.EHVIAcquisition` | `saealib.acquisition.EHVI` |
| `saealib.acquisition.InverseDensityAcquisition` | `saealib.acquisition.InverseDensity` |
| `saealib.acquisition.MaximinDistanceAcquisition` | `saealib.acquisition.MaximinDistance` |
| `saealib.acquisition.NoveltyAcquisition` | `saealib.acquisition.Novelty` |
| `saealib.acquisition.ParEGOAcquisition` | `saealib.acquisition.ParEGO` |
| `saealib.acquisition.SMSEGOAcquisition` | `saealib.acquisition.SMSEGO` |
| `saealib.acquisition.WinRateAcquisition` | `saealib.acquisition.WinRate` |
| `saealib.acquisition.archive_based.InverseDensityAcquisition` | `saealib.acquisition.InverseDensity` |
| `saealib.acquisition.archive_based.MaximinDistanceAcquisition` | `saealib.acquisition.MaximinDistance` |
| `saealib.acquisition.archive_based.NoveltyAcquisition` | `saealib.acquisition.Novelty` |
| `saealib.acquisition.base.CompositeAcquisition` | `saealib.acquisition.Composite` |
| `saealib.acquisition.batch.BatchExpectedImprovement` | `saealib.acquisition.BatchExpectedImprovement` |
| `saealib.acquisition.ehvi.EHVIAcquisition` | `saealib.acquisition.EHVI` |
| `saealib.acquisition.ei.ExpectedImprovement` | `saealib.acquisition.ExpectedImprovement` |
| `saealib.acquisition.lcb.LowerConfidenceBound` | `saealib.acquisition.LowerConfidenceBound` |
| `saealib.acquisition.lcb.gp_ucb_beta_schedule` | `saealib.gp_ucb_beta_schedule` |
| `saealib.acquisition.mean.CORSDistance` | `saealib.acquisition.CORSDistance` |
| `saealib.acquisition.mean.CORSReference` | `saealib.acquisition.CORSReference` |
| `saealib.acquisition.mean.MeanPrediction` | `saealib.acquisition.MeanPrediction` |
| `saealib.acquisition.parego.ParEGOAcquisition` | `saealib.acquisition.ParEGO` |
| `saealib.acquisition.pof.ProbabilityOfFeasibility` | `saealib.acquisition.ProbabilityOfFeasibility` |
| `saealib.acquisition.pof.ProductOfFeasibility` | `saealib.acquisition.ProductOfFeasibility` |
| `saealib.acquisition.smsego.SMSEGOAcquisition` | `saealib.acquisition.SMSEGO` |
| `saealib.acquisition.uncertainty.MaxUncertainty` | `saealib.acquisition.MaxUncertainty` |
| `saealib.acquisition.winrate.WinRateAcquisition` | `saealib.acquisition.WinRate` |
| `saealib.aggregate_replicates` | `saealib.evaluation_planner.aggregate_replicates` |
| `saealib.algorithms.Algorithm` | `saealib.algorithm.Algorithm` |
| `saealib.algorithms.DeapGenerateUpdateAlgorithm` | `saealib.algorithm.DeapGenerateUpdate` |
| `saealib.algorithms.GA` | `saealib.algorithm.GA` |
| `saealib.algorithms.GenomeGA` | `saealib.algorithm.GenomeGA` |
| `saealib.algorithms.PSO` | `saealib.algorithm.PSO` |
| `saealib.algorithms.PymooAlgorithm` | `saealib.algorithm.Pymoo` |
| `saealib.algorithms.base.Algorithm` | `saealib.algorithm.Algorithm` |
| `saealib.algorithms.deap_algorithm.DeapGenerateUpdateAlgorithm` | `saealib.algorithm.DeapGenerateUpdate` |
| `saealib.algorithms.ga.GA` | `saealib.algorithm.GA` |
| `saealib.algorithms.genome_ga.GenomeGA` | `saealib.algorithm.GenomeGA` |
| `saealib.algorithms.pso.PSO` | `saealib.algorithm.PSO` |
| `saealib.algorithms.pymoo_algorithm.PymooAlgorithm` | `saealib.algorithm.Pymoo` |
| `saealib.benchmarks.dtlz.dtlz1` | `saealib.benchmarks.dtlz1` |
| `saealib.benchmarks.dtlz.dtlz2` | `saealib.benchmarks.dtlz2` |
| `saealib.benchmarks.dtlz.dtlz3` | `saealib.benchmarks.dtlz3` |
| `saealib.benchmarks.dtlz.dtlz4` | `saealib.benchmarks.dtlz4` |
| `saealib.benchmarks.dtlz.dtlz5` | `saealib.benchmarks.dtlz5` |
| `saealib.benchmarks.dtlz.dtlz6` | `saealib.benchmarks.dtlz6` |
| `saealib.benchmarks.dtlz.dtlz7` | `saealib.benchmarks.dtlz7` |
| `saealib.benchmarks.singleobj.ackley` | `saealib.benchmarks.ackley` |
| `saealib.benchmarks.singleobj.rastrigin` | `saealib.benchmarks.rastrigin` |
| `saealib.benchmarks.singleobj.rosenbrock` | `saealib.benchmarks.rosenbrock` |
| `saealib.benchmarks.singleobj.sphere` | `saealib.benchmarks.sphere` |
| `saealib.benchmarks.zdt.zdt1` | `saealib.benchmarks.zdt1` |
| `saealib.benchmarks.zdt.zdt2` | `saealib.benchmarks.zdt2` |
| `saealib.benchmarks.zdt.zdt3` | `saealib.benchmarks.zdt3` |
| `saealib.benchmarks.zdt.zdt4` | `saealib.benchmarks.zdt4` |
| `saealib.benchmarks.zdt.zdt5` | `saealib.benchmarks.zdt5` |
| `saealib.benchmarks.zdt.zdt6` | `saealib.benchmarks.zdt6` |
| `saealib.callback.events.AcquisitionEndEvent` | `saealib.AcquisitionEndEvent` |
| `saealib.callback.events.AcquisitionStartEvent` | `saealib.AcquisitionStartEvent` |
| `saealib.callback.events.ConfigurationChange` | `saealib.ConfigurationChange` |
| `saealib.callback.events.ConfigurationCommittedEvent` | `saealib.ConfigurationCommittedEvent` |
| `saealib.callback.events.Event` | `saealib.Event` |
| `saealib.callback.events.GenerationEndEvent` | `saealib.GenerationEndEvent` |
| `saealib.callback.events.GenerationStartEvent` | `saealib.GenerationStartEvent` |
| `saealib.callback.events.InitialEvaluationEndEvent` | `saealib.InitialEvaluationEndEvent` |
| `saealib.callback.events.InitialEvaluationStartEvent` | `saealib.InitialEvaluationStartEvent` |
| `saealib.callback.events.PostAskEvent` | `saealib.PostAskEvent` |
| `saealib.callback.events.PostCrossoverEvent` | `saealib.PostCrossoverEvent` |
| `saealib.callback.events.PostEvaluationEvent` | `saealib.PostEvaluationEvent` |
| `saealib.callback.events.PostEvaluationRequestEvent` | `saealib.PostEvaluationRequestEvent` |
| `saealib.callback.events.PostMutationEvent` | `saealib.PostMutationEvent` |
| `saealib.callback.events.PostSurrogateFitEvent` | `saealib.PostSurrogateFitEvent` |
| `saealib.callback.events.RunEndEvent` | `saealib.RunEndEvent` |
| `saealib.callback.events.RunStartEvent` | `saealib.RunStartEvent` |
| `saealib.callback.events.SurrogateEndEvent` | `saealib.SurrogateEndEvent` |
| `saealib.callback.events.SurrogateStartEvent` | `saealib.SurrogateStartEvent` |
| `saealib.callback.handlers.logging_generation` | `saealib.logging_generation` |
| `saealib.callback.handlers.logging_generation_hv` | `saealib.logging_generation_hv` |
| `saealib.callback.manager.CallbackManager` | `saealib.CallbackManager` |
| `saealib.chain` | `saealib.transition.chain` |
| `saealib.comparators.Comparator` | `saealib.comparator.Comparator` |
| `saealib.comparators.ConstraintRule` | `saealib.comparator.constraint_rule.ConstraintRule` |
| `saealib.comparators.Dominator` | `saealib.comparator.dominator.Dominator` |
| `saealib.comparators.EpsilonDominanceComparator` | `saealib.comparator.EpsilonDominance` |
| `saealib.comparators.EpsilonDominator` | `saealib.comparator.dominator.Epsilon` |
| `saealib.comparators.FeasibilityFirst` | `saealib.comparator.constraint_rule.FeasibilityFirst` |
| `saealib.comparators.HypervolumeComparator` | `saealib.comparator.Hypervolume` |
| `saealib.comparators.NSGA2Comparator` | `saealib.comparator.NSGA2` |
| `saealib.comparators.NSGA3Comparator` | `saealib.comparator.NSGA3` |
| `saealib.comparators.NonDominatedSorter` | `saealib.NonDominatedSorter` |
| `saealib.comparators.ParetoComparator` | `saealib.comparator.Pareto` |
| `saealib.comparators.ParetoDominator` | `saealib.comparator.dominator.Pareto` |
| `saealib.comparators.Penalty` | `saealib.comparator.constraint_rule.Penalty` |
| `saealib.comparators.RNSGA2Comparator` | `saealib.comparator.RNSGA2` |
| `saealib.comparators.SPEA2Comparator` | `saealib.comparator.SPEA2` |
| `saealib.comparators.SingleObjectiveComparator` | `saealib.comparator.SingleObjective` |
| `saealib.comparators.StochasticRanking` | `saealib.comparator.constraint_rule.StochasticRanking` |
| `saealib.comparators.WeightedSumComparator` | `saealib.comparator.WeightedSum` |
| `saealib.comparators.comparators.Comparator` | `saealib.comparator.Comparator` |
| `saealib.comparators.comparators.EpsilonDominanceComparator` | `saealib.comparator.EpsilonDominance` |
| `saealib.comparators.comparators.HypervolumeComparator` | `saealib.comparator.Hypervolume` |
| `saealib.comparators.comparators.NSGA2Comparator` | `saealib.comparator.NSGA2` |
| `saealib.comparators.comparators.NSGA3Comparator` | `saealib.comparator.NSGA3` |
| `saealib.comparators.comparators.ParetoComparator` | `saealib.comparator.Pareto` |
| `saealib.comparators.comparators.RNSGA2Comparator` | `saealib.comparator.RNSGA2` |
| `saealib.comparators.comparators.SPEA2Comparator` | `saealib.comparator.SPEA2` |
| `saealib.comparators.comparators.SingleObjectiveComparator` | `saealib.comparator.SingleObjective` |
| `saealib.comparators.comparators.WeightedSumComparator` | `saealib.comparator.WeightedSum` |
| `saealib.comparators.comparators.default_comparator` | `saealib.comparator.default_comparator` |
| `saealib.comparators.crowding_distance` | `saealib.crowding_distance` |
| `saealib.comparators.crowding_distance_all_fronts` | `saealib.crowding_distance_all_fronts` |
| `saealib.comparators.dda_non_dominated_sort` | `saealib.dda_non_dominated_sort` |
| `saealib.comparators.default_comparator` | `saealib.comparator.default_comparator` |
| `saealib.comparators.dominance.Dominator` | `saealib.comparator.dominator.Dominator` |
| `saealib.comparators.dominance.EpsilonDominator` | `saealib.comparator.dominator.Epsilon` |
| `saealib.comparators.dominance.ParetoDominator` | `saealib.comparator.dominator.Pareto` |
| `saealib.comparators.nds.NonDominatedSorter` | `saealib.NonDominatedSorter` |
| `saealib.comparators.nds.crowding_distance` | `saealib.crowding_distance` |
| `saealib.comparators.nds.crowding_distance_all_fronts` | `saealib.crowding_distance_all_fronts` |
| `saealib.comparators.nds.dda_non_dominated_sort` | `saealib.dda_non_dominated_sort` |
| `saealib.comparators.nds.non_dominated_sort` | `saealib.non_dominated_sort` |
| `saealib.comparators.nds.spea2_fitness` | `saealib.spea2_fitness` |
| `saealib.comparators.non_dominated_sort` | `saealib.non_dominated_sort` |
| `saealib.comparators.rules.ConstraintRule` | `saealib.comparator.constraint_rule.ConstraintRule` |
| `saealib.comparators.rules.FeasibilityFirst` | `saealib.comparator.constraint_rule.FeasibilityFirst` |
| `saealib.comparators.rules.Penalty` | `saealib.comparator.constraint_rule.Penalty` |
| `saealib.comparators.rules.StochasticRanking` | `saealib.comparator.constraint_rule.StochasticRanking` |
| `saealib.comparators.spea2_fitness` | `saealib.spea2_fitness` |
| `saealib.component.Attribute` | `saealib.core.Attribute` |
| `saealib.component.ComponentReference` | `saealib.core.ComponentReference` |
| `saealib.component.ComponentTree` | `saealib.core.ComponentTree` |
| `saealib.component.Configuration` | `saealib.core.Configuration` |
| `saealib.component.ConfigurationEntry` | `saealib.core.ConfigurationEntry` |
| `saealib.component.Index` | `saealib.core.Index` |
| `saealib.component.Key` | `saealib.core.Key` |
| `saealib.component.Position` | `saealib.core.Position` |
| `saealib.component.PositionSegment` | `saealib.core.PositionSegment` |
| `saealib.component.UnrecordedValue` | `saealib.core.UnrecordedValue` |
| `saealib.component.UnverifiedValue` | `saealib.core.UnverifiedValue` |
| `saealib.component.build_from_spec` | `saealib.core.build_from_spec` |
| `saealib.component.build_tree` | `saealib.core.build_tree` |
| `saealib.component.capture_configuration` | `saealib.core.capture_configuration` |
| `saealib.component.diagnostic_for` | `saealib.core.diagnostic_for` |
| `saealib.component.settable_parameters` | `saealib.core.settable_parameters` |
| `saealib.controllers.Controller` | `saealib.controller.Controller` |
| `saealib.controllers.EpsilonSchedule` | `saealib.controller.EpsilonSchedule` |
| `saealib.controllers.FixedSchedule` | `saealib.controller.FixedSchedule` |
| `saealib.controllers.ParameterSchedule` | `saealib.controller.ParameterSchedule` |
| `saealib.controllers.SmoothedController` | `saealib.controller.Smoothed` |
| `saealib.controllers.StagnationController` | `saealib.controller.Stagnation` |
| `saealib.controllers.ThresholdController` | `saealib.controller.Threshold` |
| `saealib.crossover.CrossoverBLXAlpha` | `saealib.crossover.BLXAlpha` |
| `saealib.crossover.CrossoverCategorical` | `saealib.crossover.Categorical` |
| `saealib.crossover.CrossoverIntegerSBX` | `saealib.crossover.IntegerSBX` |
| `saealib.crossover.CrossoverOnePoint` | `saealib.crossover.OnePoint` |
| `saealib.crossover.CrossoverSBX` | `saealib.crossover.SBX` |
| `saealib.crossover.CrossoverTwoPoint` | `saealib.crossover.TwoPoint` |
| `saealib.crossover.CrossoverUniform` | `saealib.crossover.Uniform` |
| `saealib.crossover.DeapCrossover` | `saealib.crossover.Deap` |
| `saealib.crossover.OrderCrossover` | `saealib.crossover.Order` |
| `saealib.crossover.PostCrossover` | `saealib.crossover.Post` |
| `saealib.crossover.PymooCrossover` | `saealib.crossover.Pymoo` |
| `saealib.crossover.crossover.Crossover` | `saealib.crossover.Crossover` |
| `saealib.crossover.crossover.CrossoverBLXAlpha` | `saealib.crossover.BLXAlpha` |
| `saealib.crossover.crossover.CrossoverCategorical` | `saealib.crossover.Categorical` |
| `saealib.crossover.crossover.CrossoverIntegerSBX` | `saealib.crossover.IntegerSBX` |
| `saealib.crossover.crossover.CrossoverOnePoint` | `saealib.crossover.OnePoint` |
| `saealib.crossover.crossover.CrossoverSBX` | `saealib.crossover.SBX` |
| `saealib.crossover.crossover.CrossoverTwoPoint` | `saealib.crossover.TwoPoint` |
| `saealib.crossover.crossover.CrossoverUniform` | `saealib.crossover.Uniform` |
| `saealib.crossover.crossover.PostCrossover` | `saealib.crossover.Post` |
| `saealib.crossover.deap_crossover.DeapCrossover` | `saealib.crossover.Deap` |
| `saealib.crossover.order.OrderCrossover` | `saealib.crossover.Order` |
| `saealib.crossover.pymoo_crossover.PymooCrossover` | `saealib.crossover.Pymoo` |
| `saealib.decomposition.DecompositionComparator` | `saealib.comparator.Decomposition` |
| `saealib.decomposition.PBIDecomposition` | `saealib.decomposition.PBI` |
| `saealib.decomposition.TchebycheffDecomposition` | `saealib.decomposition.Tchebycheff` |
| `saealib.decomposition.WeightedSumDecomposition` | `saealib.decomposition.WeightedSum` |
| `saealib.evaluators.AsyncEvaluator` | `saealib.evaluator.Async` |
| `saealib.evaluators.EvaluationAdapter` | `saealib.evaluator.EvaluationAdapter` |
| `saealib.evaluators.EvaluationErrorInfo` | `saealib.evaluator.EvaluationErrorInfo` |
| `saealib.evaluators.EvaluationHandle` | `saealib.evaluator.EvaluationHandle` |
| `saealib.evaluators.EvaluationLimits` | `saealib.evaluator.EvaluationLimits` |
| `saealib.evaluators.EvaluationQuery` | `saealib.evaluator.EvaluationQuery` |
| `saealib.evaluators.EvaluationRequest` | `saealib.evaluator.EvaluationRequest` |
| `saealib.evaluators.EvaluationResult` | `saealib.evaluator.EvaluationResult` |
| `saealib.evaluators.EvaluationStatus` | `saealib.evaluator.EvaluationStatus` |
| `saealib.evaluators.EvaluationUpdate` | `saealib.evaluator.EvaluationUpdate` |
| `saealib.evaluators.Evaluator` | `saealib.evaluator.Evaluator` |
| `saealib.evaluators.JoblibEvaluator` | `saealib.evaluator.Joblib` |
| `saealib.evaluators.PendingEvaluation` | `saealib.evaluator.PendingEvaluation` |
| `saealib.evaluators.SerialEvaluator` | `saealib.evaluator.Serial` |
| `saealib.execution.driving.Optimizer` | `saealib.execution.optimizer.Optimizer` |
| `saealib.execution.driving.Progress` | `saealib.strategy.Progress` |
| `saealib.execution.driving.Proposal` | `saealib.strategy.Proposal` |
| `saealib.execution.driving.ProposalResults` | `saealib.strategy.ProposalResults` |
| `saealib.execution.driving.StepStatus` | `saealib.execution.step_status.StepStatus` |
| `saealib.execution.position_problems` | `saealib.core.position_problems` |
| `saealib.execution.refuses_injected_rows` | `saealib.core.refuses_injected_rows` |
| `saealib.execution.same_evaluated_problem` | `saealib.core.same_evaluated_problem` |
| `saealib.execution.transition.Chain` | `saealib.transition.Chain` |
| `saealib.execution.transition.EvaluateRequest` | `saealib.transition.EvaluateRows` |
| `saealib.execution.transition.EvaluationOutcome` | `saealib.transition.EvaluatedRows` |
| `saealib.execution.transition.StagedColumns` | `saealib.transition.StagedColumns` |
| `saealib.execution.transition.Transition` | `saealib.transition.Transition` |
| `saealib.execution.transition.TransitionContext` | `saealib.transition.TransitionContext` |
| `saealib.execution.transition.chain` | `saealib.transition.chain` |
| `saealib.feedback.MixedFeedback` | `saealib.feedback.Mixed` |
| `saealib.feedback.PredictedFeedback` | `saealib.feedback.Predicted` |
| `saealib.feedback.TrueOnlyFeedback` | `saealib.feedback.TrueOnly` |
| `saealib.identity.CandidateIds` | `saealib.core.CandidateIds` |
| `saealib.identity.IDAllocator` | `saealib.core.IDAllocator` |
| `saealib.indicators.weight_vectors.uniform_weight_vectors` | `saealib.uniform_weight_vectors` |
| `saealib.initializers.GenomeInitializer` | `saealib.initializer.Genome` |
| `saealib.initializers.Initializer` | `saealib.initializer.Initializer` |
| `saealib.initializers.LHSInitializer` | `saealib.initializer.LHS` |
| `saealib.initializers.RandomInitializer` | `saealib.initializer.Random` |
| `saealib.initializers.SobolInitializer` | `saealib.initializer.Sobol` |
| `saealib.initializers.base.Initializer` | `saealib.initializer.Initializer` |
| `saealib.initializers.initializer.GenomeInitializer` | `saealib.initializer.Genome` |
| `saealib.initializers.initializer.LHSInitializer` | `saealib.initializer.LHS` |
| `saealib.initializers.initializer.RandomInitializer` | `saealib.initializer.Random` |
| `saealib.initializers.initializer.SobolInitializer` | `saealib.initializer.Sobol` |
| `saealib.mutation.DeapMutation` | `saealib.mutation.Deap` |
| `saealib.mutation.MutationCategorical` | `saealib.mutation.Categorical` |
| `saealib.mutation.MutationGaussian` | `saealib.mutation.Gaussian` |
| `saealib.mutation.MutationIntegerUniform` | `saealib.mutation.IntegerUniform` |
| `saealib.mutation.MutationPolynomial` | `saealib.mutation.Polynomial` |
| `saealib.mutation.MutationUniform` | `saealib.mutation.Uniform` |
| `saealib.mutation.PostMutation` | `saealib.mutation.Post` |
| `saealib.mutation.PymooMutation` | `saealib.mutation.Pymoo` |
| `saealib.mutation.SequenceMutation` | `saealib.mutation.Sequence` |
| `saealib.mutation.SwapMutation` | `saealib.mutation.Swap` |
| `saealib.mutation.deap_mutation.DeapMutation` | `saealib.mutation.Deap` |
| `saealib.mutation.mutation.Mutation` | `saealib.mutation.Mutation` |
| `saealib.mutation.mutation.MutationCategorical` | `saealib.mutation.Categorical` |
| `saealib.mutation.mutation.MutationGaussian` | `saealib.mutation.Gaussian` |
| `saealib.mutation.mutation.MutationIntegerUniform` | `saealib.mutation.IntegerUniform` |
| `saealib.mutation.mutation.MutationPolynomial` | `saealib.mutation.Polynomial` |
| `saealib.mutation.mutation.MutationUniform` | `saealib.mutation.Uniform` |
| `saealib.mutation.mutation.PostMutation` | `saealib.mutation.Post` |
| `saealib.mutation.pymoo_mutation.PymooMutation` | `saealib.mutation.Pymoo` |
| `saealib.mutation.representation.SequenceMutation` | `saealib.mutation.Sequence` |
| `saealib.mutation.representation.SwapMutation` | `saealib.mutation.Swap` |
| `saealib.planning.EvaluateAll` | `saealib.evaluation_planner.EvaluateAll` |
| `saealib.planning.EvaluationPlan` | `saealib.evaluation_planner.EvaluationPlan` |
| `saealib.planning.EvaluationPlanner` | `saealib.evaluation_planner.EvaluationPlanner` |
| `saealib.planning.FidelityEvaluation` | `saealib.evaluation_planner.Fidelity` |
| `saealib.planning.FidelityPromotion` | `saealib.evaluation_planner.FidelityPromotion` |
| `saealib.planning.RatioEvaluation` | `saealib.evaluation_planner.Ratio` |
| `saealib.planning.RepeatedEvaluation` | `saealib.evaluation_planner.Repeated` |
| `saealib.planning.ReplicateSummary` | `saealib.evaluation_planner.ReplicateSummary` |
| `saealib.planning.TopKEvaluation` | `saealib.evaluation_planner.TopK` |
| `saealib.planning.aggregate_replicates` | `saealib.evaluation_planner.aggregate_replicates` |
| `saealib.planning.select_ratio` | `saealib.evaluation_planner.select_ratio` |
| `saealib.planning.select_top_k` | `saealib.evaluation_planner.select_top_k` |
| `saealib.population.ArchiveMixin` | `saealib.core.ArchiveMixin` |
| `saealib.population.ParetoMixin` | `saealib.core.ParetoMixin` |
| `saealib.population.archive.Archive` | `saealib.Archive` |
| `saealib.population.archive.ArchiveMixin` | `saealib.core.ArchiveMixin` |
| `saealib.population.archive.ParetoArchive` | `saealib.ParetoArchive` |
| `saealib.population.archive.ParetoMixin` | `saealib.core.ParetoMixin` |
| `saealib.population.population.Individual` | `saealib.Individual` |
| `saealib.population.population.Population` | `saealib.Population` |
| `saealib.population.population.PopulationAttribute` | `saealib.PopulationAttribute` |
| `saealib.problem.ProblemView` | `saealib.core.ProblemView` |
| `saealib.problem.problem.Problem` | `saealib.Problem` |
| `saealib.problem.pymoo_problem.PymooProblem` | `saealib.PymooProblem` |
| `saealib.problem.view.ProblemView` | `saealib.core.ProblemView` |
| `saealib.repair.GradientRepair` | `saealib.repair.Gradient` |
| `saealib.repair.repair.BoundReflect` | `saealib.repair.BoundReflect` |
| `saealib.repair.repair.BoundReinit` | `saealib.repair.BoundReinit` |
| `saealib.repair.repair.GradientRepair` | `saealib.repair.Gradient` |
| `saealib.repair.repair.Repair` | `saealib.repair.Repair` |
| `saealib.repair.repair.repair_clipping` | `saealib.repair_clipping` |
| `saealib.selection.DuplicateElimination` | `saealib.algorithm.DuplicateElimination` |
| `saealib.selection.LinearRankSelection` | `saealib.parent_selection.LinearRank` |
| `saealib.selection.ParentSelection` | `saealib.parent_selection.ParentSelection` |
| `saealib.selection.SequentialSelection` | `saealib.parent_selection.Sequential` |
| `saealib.selection.SurvivorSelection` | `saealib.survivor_selection.SurvivorSelection` |
| `saealib.selection.TournamentSelection` | `saealib.parent_selection.Tournament` |
| `saealib.selection.TruncationSelection` | `saealib.survivor_selection.Truncation` |
| `saealib.selection.dedup.DuplicateElimination` | `saealib.algorithm.DuplicateElimination` |
| `saealib.selection.selection.LinearRankSelection` | `saealib.parent_selection.LinearRank` |
| `saealib.selection.selection.ParentSelection` | `saealib.parent_selection.ParentSelection` |
| `saealib.selection.selection.SequentialSelection` | `saealib.parent_selection.Sequential` |
| `saealib.selection.selection.SurvivorSelection` | `saealib.survivor_selection.SurvivorSelection` |
| `saealib.selection.selection.TournamentSelection` | `saealib.parent_selection.Tournament` |
| `saealib.selection.selection.TruncationSelection` | `saealib.survivor_selection.Truncation` |
| `saealib.space.BoundsService` | `saealib.core.BoundsService` |
| `saealib.space.CloneService` | `saealib.core.CloneService` |
| `saealib.space.ComparisonService` | `saealib.core.ComparisonService` |
| `saealib.space.DenseNumericView` | `saealib.core.DenseNumericView` |
| `saealib.space.DerivedSamplingService` | `saealib.core.DerivedSamplingService` |
| `saealib.space.DerivedValidationService` | `saealib.core.DerivedValidationService` |
| `saealib.space.DistanceService` | `saealib.core.DistanceService` |
| `saealib.space.EquivalenceService` | `saealib.core.EquivalenceService` |
| `saealib.space.FingerprintService` | `saealib.core.FingerprintService` |
| `saealib.space.GenomeCodec` | `saealib.core.GenomeCodec` |
| `saealib.space.SamplingService` | `saealib.core.SamplingService` |
| `saealib.space.ServiceRegistry` | `saealib.core.ServiceRegistry` |
| `saealib.space.ValidationResult` | `saealib.core.ValidationResult` |
| `saealib.space.ValidationService` | `saealib.core.ValidationService` |
| `saealib.space.object_space.ObjectSpace` | `saealib.space.ObjectSpace` |
| `saealib.space.permutation.PermutationSpace` | `saealib.space.PermutationSpace` |
| `saealib.space.sequence.SequenceSpace` | `saealib.space.SequenceSpace` |
| `saealib.space.services.BoundsService` | `saealib.core.BoundsService` |
| `saealib.space.services.CloneService` | `saealib.core.CloneService` |
| `saealib.space.services.ComparisonService` | `saealib.core.ComparisonService` |
| `saealib.space.services.DenseNumericView` | `saealib.core.DenseNumericView` |
| `saealib.space.services.DistanceService` | `saealib.core.DistanceService` |
| `saealib.space.services.EquivalenceService` | `saealib.core.EquivalenceService` |
| `saealib.space.services.FeatureEncoder` | `saealib.space.FeatureEncoder` |
| `saealib.space.services.FingerprintService` | `saealib.core.FingerprintService` |
| `saealib.space.services.GenomeCodec` | `saealib.core.GenomeCodec` |
| `saealib.space.services.SamplingService` | `saealib.core.SamplingService` |
| `saealib.space.services.ValidationService` | `saealib.core.ValidationService` |
| `saealib.space.space.SearchSpace` | `saealib.space.SearchSpace` |
| `saealib.space.space.ServiceRegistry` | `saealib.core.ServiceRegistry` |
| `saealib.space.space.ValidationResult` | `saealib.core.ValidationResult` |
| `saealib.space.vector.VectorSpace` | `saealib.space.VectorSpace` |
| `saealib.strategies.DirectStrategy` | `saealib.strategy.Direct` |
| `saealib.strategies.GenerationBasedStrategy` | `saealib.strategy.GenerationBased` |
| `saealib.strategies.IndividualBasedStrategy` | `saealib.strategy.IndividualBased` |
| `saealib.strategies.OptimizationStrategy` | `saealib.strategy.OptimizationStrategy` |
| `saealib.strategies.PreSelectionStrategy` | `saealib.strategy.PreSelection` |
| `saealib.strategies.SteadyStateStrategy` | `saealib.strategy.SteadyState` |
| `saealib.strategies.base.OptimizationStrategy` | `saealib.strategy.OptimizationStrategy` |
| `saealib.strategies.direct.DirectStrategy` | `saealib.strategy.Direct` |
| `saealib.strategies.direct.SteadyStateStrategy` | `saealib.strategy.SteadyState` |
| `saealib.strategies.gb.GenerationBasedStrategy` | `saealib.strategy.GenerationBased` |
| `saealib.strategies.ib.IndividualBasedStrategy` | `saealib.strategy.IndividualBased` |
| `saealib.strategies.ps.PreSelectionStrategy` | `saealib.strategy.PreSelection` |
| `saealib.surrogate.AccuracyBasedSurrogateSwitcher` | `saealib.surrogate.switcher.AccuracyBasedSurrogateSwitcher` |
| `saealib.surrogate.AccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.AccuracyEvaluator` |
| `saealib.surrogate.AllRows` | `saealib.surrogate.rows.AllRows` |
| `saealib.surrogate.ArchiveObjectiveSet` | `saealib.surrogate.training_set.ArchiveObjective` |
| `saealib.surrogate.CompositeSurrogateManager` | `saealib.surrogate.manager.Composite` |
| `saealib.surrogate.ConstraintObjectiveSet` | `saealib.surrogate.training_set.ConstraintObjective` |
| `saealib.surrogate.CubicKernel` | `saealib.surrogate.rbf_kernel.Cubic` |
| `saealib.surrogate.Data` | `saealib.surrogate.training_set.Data` |
| `saealib.surrogate.FeasibilityClassificationSet` | `saealib.surrogate.training_set.FeasibilityClassification` |
| `saealib.surrogate.FitScope` | `saealib.surrogate.fit_scope.FitScope` |
| `saealib.surrogate.GaussianKernel` | `saealib.surrogate.rbf_kernel.Gaussian` |
| `saealib.surrogate.GenCtrlSwitcher` | `saealib.surrogate.switcher.GenCtrl` |
| `saealib.surrogate.GlobalSurrogateManager` | `saealib.surrogate.manager.Global` |
| `saealib.surrogate.HeldOutAccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.HeldOut` |
| `saealib.surrogate.KFoldAccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.KFold` |
| `saealib.surrogate.KNNConstraintObjectiveSet` | `saealib.surrogate.training_set.KNNConstraintObjective` |
| `saealib.surrogate.KNNObjectiveSet` | `saealib.surrogate.training_set.KNNObjective` |
| `saealib.surrogate.LOOAccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.LOO` |
| `saealib.surrogate.LevelBasedSet` | `saealib.surrogate.training_set.LevelBased` |
| `saealib.surrogate.LinearKernel` | `saealib.surrogate.rbf_kernel.Linear` |
| `saealib.surrogate.LocalSurrogateManager` | `saealib.surrogate.manager.Local` |
| `saealib.surrogate.ManagerSwitcher` | `saealib.surrogate.switcher.Manager` |
| `saealib.surrogate.MaternKernel` | `saealib.surrogate.rbf_kernel.Matern` |
| `saealib.surrogate.MultiquadricKernel` | `saealib.surrogate.rbf_kernel.Multiquadric` |
| `saealib.surrogate.NearestRows` | `saealib.surrogate.rows.Nearest` |
| `saealib.surrogate.PairwiseComparisonSet` | `saealib.surrogate.training_set.PairwiseComparison` |
| `saealib.surrogate.PairwiseSurrogateManager` | `saealib.surrogate.manager.Pairwise` |
| `saealib.surrogate.PerCandidate` | `saealib.surrogate.fit_scope.PerCandidate` |
| `saealib.surrogate.PerObjectiveSurrogate` | `saealib.surrogate.PerObjective` |
| `saealib.surrogate.PopulationRows` | `saealib.surrogate.rows.PopulationRows` |
| `saealib.surrogate.PostFitComparisonSurrogate` | `saealib.surrogate.PostFitComparison` |
| `saealib.surrogate.PredictionChannel` | `saealib.PredictedQuantity` |
| `saealib.surrogate.PredictionTarget` | `saealib.surrogate.training_set.PredictionTarget` |
| `saealib.surrogate.R2Score` | `saealib.surrogate.metric.R2Score` |
| `saealib.surrogate.RBFKernel` | `saealib.surrogate.rbf_kernel.RBFKernel` |
| `saealib.surrogate.RBFSurrogate` | `saealib.surrogate.RBF` |
| `saealib.surrogate.RMSE` | `saealib.surrogate.metric.RMSE` |
| `saealib.surrogate.ReferencePointComparisonSet` | `saealib.surrogate.training_set.ReferencePointComparison` |
| `saealib.surrogate.RowSelector` | `saealib.surrogate.rows.RowSelector` |
| `saealib.surrogate.Shared` | `saealib.surrogate.fit_scope.Shared` |
| `saealib.surrogate.SingleSurrogateManager` | `saealib.surrogate.manager.Single` |
| `saealib.surrogate.SklearnGPRSurrogate` | `saealib.surrogate.SklearnGPR` |
| `saealib.surrogate.SklearnLGBMSurrogate` | `saealib.surrogate.SklearnLGBM` |
| `saealib.surrogate.SklearnNNSurrogate` | `saealib.surrogate.SklearnNN` |
| `saealib.surrogate.SklearnRFCClassificationSurrogate` | `saealib.surrogate.SklearnRFCClassification` |
| `saealib.surrogate.SklearnRFRSurrogate` | `saealib.surrogate.SklearnRFR` |
| `saealib.surrogate.SklearnSVCClassificationSurrogate` | `saealib.surrogate.SklearnSVCClassification` |
| `saealib.surrogate.SklearnSVMSurrogate` | `saealib.surrogate.SklearnSVM` |
| `saealib.surrogate.SklearnXGBSurrogate` | `saealib.surrogate.SklearnXGB` |
| `saealib.surrogate.SpearmanCorrelation` | `saealib.surrogate.metric.SpearmanCorrelation` |
| `saealib.surrogate.StrategySwitcher` | `saealib.surrogate.switcher.Strategy` |
| `saealib.surrogate.SurrogateAccuracy` | `saealib.SurrogateAccuracy` |
| `saealib.surrogate.SurrogateAccuracyMetric` | `saealib.surrogate.metric.SurrogateAccuracyMetric` |
| `saealib.surrogate.SurrogateManager` | `saealib.surrogate.manager.SurrogateManager` |
| `saealib.surrogate.ThinPlateSplineKernel` | `saealib.surrogate.rbf_kernel.ThinPlateSpline` |
| `saealib.surrogate.TopKBipartitionSet` | `saealib.surrogate.training_set.TopKBipartition` |
| `saealib.surrogate.TorchSurrogate` | `saealib.surrogate.Torch` |
| `saealib.surrogate.TrainingData` | `saealib.TrainingData` |
| `saealib.surrogate.TrainingSet` | `saealib.surrogate.training_set.TrainingSet` |
| `saealib.surrogate.accuracy.AccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.AccuracyEvaluator` |
| `saealib.surrogate.accuracy.HeldOutAccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.HeldOut` |
| `saealib.surrogate.accuracy.KFoldAccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.KFold` |
| `saealib.surrogate.accuracy.LOOAccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.LOO` |
| `saealib.surrogate.accuracy.R2Score` | `saealib.surrogate.metric.R2Score` |
| `saealib.surrogate.accuracy.RMSE` | `saealib.surrogate.metric.RMSE` |
| `saealib.surrogate.accuracy.SpearmanCorrelation` | `saealib.surrogate.metric.SpearmanCorrelation` |
| `saealib.surrogate.accuracy.SurrogateAccuracy` | `saealib.SurrogateAccuracy` |
| `saealib.surrogate.accuracy.SurrogateAccuracyMetric` | `saealib.surrogate.metric.SurrogateAccuracyMetric` |
| `saealib.surrogate.base.PostFitComparisonSurrogate` | `saealib.surrogate.PostFitComparison` |
| `saealib.surrogate.learning.AllRows` | `saealib.surrogate.rows.AllRows` |
| `saealib.surrogate.learning.Data` | `saealib.surrogate.training_set.Data` |
| `saealib.surrogate.learning.F` | `saealib.surrogate.training_set.F` |
| `saealib.surrogate.learning.FitScope` | `saealib.surrogate.fit_scope.FitScope` |
| `saealib.surrogate.learning.G` | `saealib.surrogate.training_set.G` |
| `saealib.surrogate.learning.NearestRows` | `saealib.surrogate.rows.Nearest` |
| `saealib.surrogate.learning.PerCandidate` | `saealib.surrogate.fit_scope.PerCandidate` |
| `saealib.surrogate.learning.PopulationRows` | `saealib.surrogate.rows.PopulationRows` |
| `saealib.surrogate.learning.PredictionTarget` | `saealib.surrogate.training_set.PredictionTarget` |
| `saealib.surrogate.learning.RowSelector` | `saealib.surrogate.rows.RowSelector` |
| `saealib.surrogate.learning.Shared` | `saealib.surrogate.fit_scope.Shared` |
| `saealib.surrogate.manager.CompositeSurrogateManager` | `saealib.surrogate.manager.Composite` |
| `saealib.surrogate.manager.GlobalSurrogateManager` | `saealib.surrogate.manager.Global` |
| `saealib.surrogate.manager.LocalSurrogateManager` | `saealib.surrogate.manager.Local` |
| `saealib.surrogate.manager.PairwiseSurrogateManager` | `saealib.surrogate.manager.Pairwise` |
| `saealib.surrogate.per_objective.PerObjectiveSurrogate` | `saealib.surrogate.PerObjective` |
| `saealib.surrogate.prediction.PredictionChannel` | `saealib.surrogate.PredictedQuantity` |
| `saealib.surrogate.prediction.SurrogatePrediction` | `saealib.surrogate.SurrogatePrediction` |
| `saealib.surrogate.product_combine` | `saealib.product_combine` |
| `saealib.surrogate.rank_weighted_combine` | `saealib.rank_weighted_combine` |
| `saealib.surrogate.rbf.RBFSurrogate` | `saealib.surrogate.RBF` |
| `saealib.surrogate.rbf_kernels.CubicKernel` | `saealib.surrogate.rbf_kernel.Cubic` |
| `saealib.surrogate.rbf_kernels.GaussianKernel` | `saealib.surrogate.rbf_kernel.Gaussian` |
| `saealib.surrogate.rbf_kernels.LinearKernel` | `saealib.surrogate.rbf_kernel.Linear` |
| `saealib.surrogate.rbf_kernels.MaternKernel` | `saealib.surrogate.rbf_kernel.Matern` |
| `saealib.surrogate.rbf_kernels.MultiquadricKernel` | `saealib.surrogate.rbf_kernel.Multiquadric` |
| `saealib.surrogate.rbf_kernels.RBFKernel` | `saealib.surrogate.rbf_kernel.RBFKernel` |
| `saealib.surrogate.rbf_kernels.ThinPlateSplineKernel` | `saealib.surrogate.rbf_kernel.ThinPlateSpline` |
| `saealib.surrogate.single.SingleSurrogateManager` | `saealib.surrogate.manager.Single` |
| `saealib.surrogate.sklearn_surrogate.SklearnClassificationSurrogate` | `saealib.surrogate.SklearnClassificationSurrogate` |
| `saealib.surrogate.sklearn_surrogate.SklearnGPRSurrogate` | `saealib.surrogate.SklearnGPR` |
| `saealib.surrogate.sklearn_surrogate.SklearnLGBMSurrogate` | `saealib.surrogate.SklearnLGBM` |
| `saealib.surrogate.sklearn_surrogate.SklearnNNSurrogate` | `saealib.surrogate.SklearnNN` |
| `saealib.surrogate.sklearn_surrogate.SklearnRFCClassificationSurrogate` | `saealib.surrogate.SklearnRFCClassification` |
| `saealib.surrogate.sklearn_surrogate.SklearnRFRSurrogate` | `saealib.surrogate.SklearnRFR` |
| `saealib.surrogate.sklearn_surrogate.SklearnSVCClassificationSurrogate` | `saealib.surrogate.SklearnSVCClassification` |
| `saealib.surrogate.sklearn_surrogate.SklearnSVMSurrogate` | `saealib.surrogate.SklearnSVM` |
| `saealib.surrogate.sklearn_surrogate.SklearnSurrogate` | `saealib.surrogate.SklearnSurrogate` |
| `saealib.surrogate.sklearn_surrogate.SklearnXGBSurrogate` | `saealib.surrogate.SklearnXGB` |
| `saealib.surrogate.switching.AccuracyBasedSurrogateSwitcher` | `saealib.surrogate.switcher.AccuracyBasedSurrogateSwitcher` |
| `saealib.surrogate.switching.GenCtrlSwitcher` | `saealib.surrogate.switcher.GenCtrl` |
| `saealib.surrogate.switching.ManagerSwitcher` | `saealib.surrogate.switcher.Manager` |
| `saealib.surrogate.switching.StrategySwitcher` | `saealib.surrogate.switcher.Strategy` |
| `saealib.surrogate.torch_surrogate.TorchSurrogate` | `saealib.surrogate.Torch` |
| `saealib.surrogate.training_set.ArchiveObjectiveSet` | `saealib.surrogate.training_set.ArchiveObjective` |
| `saealib.surrogate.training_set.ConstraintObjectiveSet` | `saealib.surrogate.training_set.ConstraintObjective` |
| `saealib.surrogate.training_set.FeasibilityClassificationSet` | `saealib.surrogate.training_set.FeasibilityClassification` |
| `saealib.surrogate.training_set.KNNConstraintObjectiveSet` | `saealib.surrogate.training_set.KNNConstraintObjective` |
| `saealib.surrogate.training_set.KNNObjectiveSet` | `saealib.surrogate.training_set.KNNObjective` |
| `saealib.surrogate.training_set.LevelBasedSet` | `saealib.surrogate.training_set.LevelBased` |
| `saealib.surrogate.training_set.PairwiseComparisonSet` | `saealib.surrogate.training_set.PairwiseComparison` |
| `saealib.surrogate.training_set.ReferencePointComparisonSet` | `saealib.surrogate.training_set.ReferencePointComparison` |
| `saealib.surrogate.training_set.TopKBipartitionSet` | `saealib.surrogate.training_set.TopKBipartition` |
| `saealib.transforms.BoundsScaling` | `saealib.transform.BoundsScaling` |
| `saealib.transforms.LogTransform` | `saealib.transform.Log` |
| `saealib.transforms.RangeScaling` | `saealib.transform.RangeScaling` |
| `saealib.transforms.Scaling` | `saealib.transform.Scaling` |
| `saealib.transforms.StandardScaling` | `saealib.transform.StandardScaling` |
| `saealib.transforms.Transform` | `saealib.transform.Transform` |

## Registry names

Earlier built-in registry names and their current module-qualified names.

| Before | After |
|---|---|
| `AllRows` | `surrogate.rows.AllRows` |
| `BatchExpectedImprovement` | `acquisition.BatchExpectedImprovement` |
| `BoundReflect` | `repair.BoundReflect` |
| `BoundReinit` | `repair.BoundReinit` |
| `BoundsScaling` | `transform.BoundsScaling` |
| `CORSDistance` | `acquisition.CORSDistance` |
| `ComparatorWorstFallback` | `feedback.ComparatorWorstFallback` |
| `CrossoverBLXAlpha` | `crossover.BLXAlpha` |
| `CubicKernel` | `surrogate.rbf_kernel.Cubic` |
| `DirectStrategy` | `strategy.Direct` |
| `EvaluateAll` | `evaluation_planner.EvaluateAll` |
| `F` | `surrogate.training_set.F` |
| `FidelityEvaluation` | `evaluation_planner.Fidelity` |
| `FidelityPromotion` | `evaluation_planner.FidelityPromotion` |
| `G` | `surrogate.training_set.G` |
| `GA` | `algorithm.GA` |
| `GaussianKernel` | `surrogate.rbf_kernel.Gaussian` |
| `GenerationBasedStrategy` | `strategy.GenerationBased` |
| `GradientRepair` | `repair.Gradient` |
| `IndividualBasedStrategy` | `strategy.IndividualBased` |
| `Islands` | `execution.Islands` |
| `KNNObjectiveSet` | `surrogate.training_set.KNNObjective` |
| `LinearKernel` | `surrogate.rbf_kernel.Linear` |
| `LocalSurrogateManager` | `surrogate.manager.Local` |
| `LogTransform` | `transform.Log` |
| `MaternKernel` | `surrogate.rbf_kernel.Matern` |
| `MeanPrediction` | `acquisition.MeanPrediction` |
| `MixedFeedback` | `feedback.Mixed` |
| `MultiquadricKernel` | `surrogate.rbf_kernel.Multiquadric` |
| `MutationUniform` | `mutation.Uniform` |
| `NearestRows` | `surrogate.rows.Nearest` |
| `NoFeedback` | `feedback.NoFeedback` |
| `Optimizer` | `execution.optimizer.Optimizer` |
| `OrderCrossover` | `crossover.Order` |
| `PSO` | `algorithm.PSO` |
| `PerCandidate` | `surrogate.fit_scope.PerCandidate` |
| `PopulationRows` | `surrogate.rows.PopulationRows` |
| `PreSelectionStrategy` | `strategy.PreSelection` |
| `PredictedFeedback` | `feedback.Predicted` |
| `RBFSurrogate` | `surrogate.RBF` |
| `RangeScaling` | `transform.RangeScaling` |
| `RatioEvaluation` | `evaluation_planner.Ratio` |
| `RepeatedEvaluation` | `evaluation_planner.Repeated` |
| `SequenceMutation` | `mutation.Sequence` |
| `SequentialSelection` | `parent_selection.Sequential` |
| `Shared` | `surrogate.fit_scope.Shared` |
| `SingleSurrogateManager` | `surrogate.manager.Single` |
| `StandardScaling` | `transform.StandardScaling` |
| `SteadyStateStrategy` | `strategy.SteadyState` |
| `SwapMutation` | `mutation.Swap` |
| `Termination` | `termination.Termination` |
| `ThinPlateSplineKernel` | `surrogate.rbf_kernel.ThinPlateSpline` |
| `TopKEvaluation` | `evaluation_planner.TopK` |
| `TrueOnlyFeedback` | `feedback.TrueOnly` |
| `TruncationSelection` | `survivor_selection.Truncation` |
| `ViolationAggregator` | `problem.ViolationAggregator` |
| `WinRateAcquisition` | `acquisition.WinRate` |
| `f_target` | `termination.f_target` |
| `max_fe` | `termination.max_fe` |
| `max_gen` | `termination.max_gen` |
| `max_steps` | `termination.max_steps` |
| `stalled` | `termination.stalled` |

## Signatures and keyword arguments

Public callables and methods whose parameter names or keyword positions changed.

| Before | After | Parameter change |
|---|---|---|
| `saealib.DirectStrategy` | `saealib.strategy.Direct` | `feedback_builder` → `feedback` |
| `saealib.GenerationBasedStrategy` | `saealib.strategy.GenerationBased` | `feedback_builder` → `feedback` |
| `saealib.IndividualBasedStrategy` | `saealib.strategy.IndividualBased` | `feedback_builder` → `feedback` |
| `saealib.PreSelectionStrategy` | `saealib.strategy.PreSelection` | `feedback_builder` → `feedback` |
| `saealib.SteadyStateStrategy` | `saealib.strategy.SteadyState` | `feedback_builder` → `feedback` |
| `saealib.minimize` | `saealib.minimize` | `history_channels` → `record` |
| `saealib.maximize` | `saealib.maximize` | `history_channels` → `record` |
| `saealib.Optimizer.create_runtime` | `saealib.Optimizer.create_runtime` | `history_channels` → `record` |
| `saealib.Islands.create_runtime` | `saealib.Islands.create_runtime` | `history_channels` → `record` |
| `saealib.experiment.run_trial` | `saealib.experiment.run_trial` | `history_channels` → `record` |
| `saealib.experiment.ExperimentConfig` | `saealib.experiment.ExperimentConfig` | `history_channels` → `record` |
| `saealib.execution.History` | `saealib.execution.History` | `channels` → `tables` |
| `saealib.SurrogatePrediction` | `saealib.SurrogatePrediction` | `channels` → `quantities` |
| `saealib.Result.history_series` | `saealib.Result.history_series` | `channel` → `table` |
| `saealib.viz.plot_history` | `saealib.viz.plot_history` | `channel` → `table` |

## Members, attributes, and diagnostics

Renamed methods, attributes, parameters, and diagnostic codes.

| Kind | Before | After | Change |
|---|---|---|---|
| renamed-method | `saealib.execution.History.channel` | `saealib.execution.History.table` | — |
| renamed-method | `saealib.SurrogatePrediction.select_channel` | `saealib.SurrogatePrediction.select_quantity` | — |
| parameter | `saealib.execution.History.records` | `saealib.execution.History.records` | `channel` → `table` |
| parameter | `saealib.execution.History.append` | `saealib.execution.History.append` | `channel` → `table` |
| parameter | `saealib.execution.History.append_block` | `saealib.execution.History.append_block` | `channel` → `table` |
| parameter | `saealib.execution.History.blocks` | `saealib.execution.History.blocks` | `channel` → `table` |
| parameter | `saealib.execution.History.get` | `saealib.execution.History.get` | `channel` → `table` |
| attribute | `saealib.acquisition.AcquisitionFunction.channels` | `saealib.acquisition.AcquisitionFunction.quantities` | — |
| attribute | `saealib.acquisition.CompositeAcquisition.channels` | `saealib.acquisition.Composite.quantities` | — |
| attribute | `saealib.SurrogatePrediction.channels` | `saealib.SurrogatePrediction.quantities` | — |
| diagnostic | `missing_acquisition_channel` | `missing_acquisition_quantity` | — |
| diagnostic | `cannot_verify_acquisition_channel` | `cannot_verify_acquisition_quantity` | — |

## Settings and saved files

Key and setting changes used by presets, the registry, experiment configuration, history, and saved files.

| Kind | Before | After | Description |
|---|---|---|---|
| preset | `schema_version: 1, 2, or 3 (or omitted)` | `schema_version: 4` | Saved presets from schema versions 1-3 are converted once after reading and before validation; saving always writes version 4. |
| preset | `feedback_builder key in a saved preset` | `feedback key in a saved preset` | The same read boundary converts component names, the feedback_builder key, and older schema versions. Only names are repaired; changed arguments still raise their normal error. Random streams are derived from positions in the component tree, so custom feedback that draws random numbers can produce different values for the same seed because its position changed from strategy.feedback_builder to strategy.feedback. |
| registry | `unqualified built-in registry name` | `module-qualified built-in registry name` | Built-in names resolve lazily to their public module on first lookup. Custom registrations keep their class name or explicit register(name=...) name. |
| experiment | `history_channels key in experiment YAML, trial meta.json, and HDF5 attributes` | `record key` | `ExperimentConfig.from_yaml()` and `read_hdf5_trial()` convert the earlier top-level `history_channels` key to `record` at the read boundary and refuse a document that contains both. New experiment YAML, trial `meta.json`, and HDF5 metadata write `record`; existing `meta.json` files are not read or converted. ExperimentConfig exposes the record attribute. |
| call | `strategy keyword feedback_builder=... and position strategy.feedback_builder` | `feedback=... and position strategy.feedback` | Strategy constructors, presets, diagnostics, and positions use feedback. |
| method | `History(channels=...), History.channel(), and channel= on History records methods` | `History(tables=...), History.table(), and table= on History records methods` | The value argument of records, append, append_block, blocks, and get is the table name. |
| method | `SurrogatePrediction(channels=...), SurrogatePrediction.channels, and select_channel()` | `SurrogatePrediction(quantities=...), SurrogatePrediction.quantities, and select_quantity()` | PredictionChannel is renamed PredictedQuantity; acquisition declarations use quantities for the prediction quantity names. |
| method | `Result.history_series(channel=...) and plot_history(channel=...)` | `Result.history_series(table=...) and plot_history(table=...)` | The x argument and positional value argument are unchanged. |

## Constants replaced by string literals

String constants formerly exported from the root and the string literal to use instead.

| Before | After |
|---|---|
| `saealib.BEHAVIOR` | `'behavior'` |
| `saealib.CANCELLED` | `'cancelled'` |
| `saealib.CONSTRAINT` | `'constraint'` |
| `saealib.COST` | `'cost'` |
| `saealib.CV` | `'cv'` |
| `saealib.FAILED` | `'failed'` |
| `saealib.FEATURE` | `'feature'` |
| `saealib.HUMAN` | `'human'` |
| `saealib.IMPUTED` | `'imputed'` |
| `saealib.OBJECTIVE` | `'objective'` |
| `saealib.OK` | `'ok'` |
| `saealib.SIMULATOR` | `'simulator'` |
| `saealib.SURROGATE` | `'surrogate'` |
| `saealib.TIMEOUT` | `'timeout'` |
| `saealib.TRUE` | `'true'` |
<!-- END GENERATED MIGRATION TABLES -->
