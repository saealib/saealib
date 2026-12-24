---
primary_layer: layer3
page_type: concept
---

# AccuracyBasedSurrogateSwitcher

Dynamic switching of a `SurrogateManager`, an `OptimizationStrategy`, or a strategy parameter based on surrogate accuracy combines three independent concerns.

- **Accuracy metric** (`SurrogateAccuracyMetric`): Computes a scalar value from a single fit/predict pair
- **Accuracy evaluation method** (`AccuracyEvaluator`): Decides how to measure the surrogate's generalization performance using the accuracy metric (cross-validation, held-out, etc.)
- **Switching decision**: A `Controller` such as `ThresholdController` or `SmoothedController`, or a custom `Controller` that reads the reported accuracy

The accuracy evaluation method is injected as the `accuracy_evaluator` argument on a manager such as `GlobalSurrogateManager`. Its result is available in the observation's `surrogate_accuracy` mapping and on the manager's `last_accuracy`.
A run publishes `surrogate_accuracy` at generation end when controllers are registered, so a controller can read the latest fit before its decision.

## Accuracy metric: SurrogateAccuracyMetric

`SurrogateAccuracyMetric` requires two things to be implemented: `name` (a property) and `compute(y_true, y_pred) -> float`.

| Class | Range | Meaning |
|---|---|---|
| `SpearmanCorrelation` | `[-1, 1]`, higher is better | The average per-objective Spearman rank correlation. Based on the view that rank preservation matters for EA {cite}`yu2019spearman` |
| `RMSE` | `[0, ∞)`, lower is better | Root mean squared error |
| `R2Score` | `(-∞, 1]`, higher is better | Coefficient of determination |

If `metrics` is omitted from `AccuracyEvaluator`'s constructor, all three metrics are used by default.

## Accuracy evaluation method: AccuracyEvaluator

`AccuracyEvaluator` requires only one method, `evaluate(surrogate, train_x, train_y) -> SurrogateAccuracy`, to be implemented.

| Class | Parameters | Evaluation method |
|---|---|---|
| `KFoldAccuracyEvaluator` | `metrics=None, n_splits=5` | k-fold cross-validation, retraining a copy of the surrogate per fold |
| `LOOAccuracyEvaluator` | `metrics=None` | Equivalent to `KFoldAccuracyEvaluator` with `n_splits=n_samples` (leave-one-out cross-validation) |
| `HeldOutAccuracyEvaluator` | `held_x, held_y, metrics=None` | Evaluates an already-fitted surrogate on the given held-out data, without retraining |

`HeldOutAccuracyEvaluator` is used for comparison against recent true evaluation points {cite}`hanawa2025switching`.

`SurrogateAccuracy` (`metrics: dict[str, float]`, `n_samples: int`) is a simple container holding the evaluation result, with `get(name, default=nan)` to retrieve a value by metric name.

## Switching with controllers

`ThresholdController(position, levels, metric="spearman", source="strategy.surrogate_manager")` replaces the component at `position` when the metric crosses ascending `(lower_bound, component)` levels. The highest bound that does not exceed the metric wins; a missing or non-finite metric selects the first level as the fallback.
`SmoothedController` smooths the metric and writes an integer parameter such as `gen_ctrl`.
With `gen_ctrl=0` the strategy keeps fitting the surrogate while the manager has an `accuracy_evaluator`, so the controller can raise the value again. A metric name that the report does not contain raises `ValidationError` with the available names.
Register a controller with `runtime.add_controller(controller)`; it decides once per committed step and returns `ReplaceComponent` or `SetParameter` commands.

The following example replaces a surrogate manager with `ThresholdController`:

```python
import numpy as np
from saealib import Optimizer, Problem, ThresholdController, max_fe
from saealib.surrogate import (
    ArchiveObjectiveSet,
    GlobalSurrogateManager,
    KFoldAccuracyEvaluator,
    SklearnGPRSurrogate,
)

problem = Problem(
    lambda x: np.sum(x**2),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-5.0, -5.0],
    ub=[5.0, 5.0],
)
evaluator = KFoldAccuracyEvaluator(n_splits=3)
primary = GlobalSurrogateManager(
    SklearnGPRSurrogate(), ArchiveObjectiveSet(), accuracy_evaluator=evaluator
)
fallback = GlobalSurrogateManager(SklearnGPRSurrogate(), ArchiveObjectiveSet())
optimizer = Optimizer(problem, surrogate=primary, termination=max_fe(30))
with optimizer.create_runtime(seed=0) as runtime:
    runtime.add_controller(
        ThresholdController(
            position="strategy.surrogate_manager",
            levels=[(0.0, fallback), (0.5, primary)],
        )
    )
    runtime.run()
    result = runtime.result()
print(result.fe)
```

| Controller | Parameters | What it switches |
|---|---|---|
| `ThresholdController` | `position, levels, metric="spearman", source="strategy.surrogate_manager"` | The component at `position` when the metric crosses a level |
| `SmoothedController` | `position="strategy", name="gen_ctrl", gm_max=5, gm_min=0, update_rate=0.5, metric="spearman", initial_error=0.5, source="strategy.surrogate_manager"` | An integer parameter smoothed from the metric |
| `StagnationController` | `patience, commands, measure` | Arbitrary commands after steps without improvement |
| `FixedSchedule` | `schedule, key="step"` | Fixed commands at chosen steps or generations |

`ThresholdController` with two levels gives a binary switch; three or more levels give a multi-way split. For a strategy switch, pass `position="strategy"` and the fallback and primary strategy instances as levels. `SmoothedController` continuously adjusts `gen_ctrl` via exponential smoothing {cite}`repicky2017genctrl`; it keeps its smoothed error on the controller instance, so use one instance per run.

The switcher classes `ManagerSwitcher`, `StrategySwitcher`, and `GenCtrlSwitcher` remain exported for compatibility but emit a `DeprecationWarning`; use the corresponding controllers for new runs.

## Implementing a custom Controller

For custom switching logic, subclass `Controller` and implement `decide(observation)`, returning `SetParameter` or `ReplaceComponent` commands:

```python
from saealib import Controller, ReplaceComponent


class SpearmanIntController(Controller):
    """Replace a component when Spearman correlation crosses a threshold."""

    def __init__(self, position, fallback, primary, threshold=0.7):
        self.position = position
        self.fallback = fallback
        self.primary = primary
        self.threshold = threshold

    def decide(self, observation):
        accuracy = observation.surrogate_accuracy.get("strategy.surrogate_manager")
        value = float(accuracy.get("spearman", float("nan"))) if accuracy else float("nan")
        chosen = self.primary if value >= self.threshold else self.fallback
        return (ReplaceComponent(self.position, chosen),)
```

`AccuracyBasedSurrogateSwitcher` remains available as a base for a reusable `switch(accuracy)` policy; the controller is the boundary that applies the result at a commit point.

## Related components

- [SurrogateManager](surrogate_manager.md): The `accuracy_evaluator` argument and `last_accuracy`
- [Runtime](../../framework/runtime.md): Controller registration and commit points
- [strategies](../execution_and_evaluation/strategies.md): Strategy parameters such as `gen_ctrl`

## References

- {py:class}`saealib.ThresholdController`
- {py:class}`saealib.SmoothedController`
- {py:class}`saealib.Controller`
- {py:class}`saealib.AccuracyBasedSurrogateSwitcher`
- {py:class}`saealib.SurrogateAccuracyMetric`
- {py:class}`saealib.SpearmanCorrelation`
- {py:class}`saealib.RMSE`
- {py:class}`saealib.R2Score`
- {py:class}`saealib.AccuracyEvaluator`
- {py:class}`saealib.KFoldAccuracyEvaluator`
- {py:class}`saealib.LOOAccuracyEvaluator`
- {py:class}`saealib.HeldOutAccuracyEvaluator`
- {py:class}`saealib.SurrogateAccuracy`
