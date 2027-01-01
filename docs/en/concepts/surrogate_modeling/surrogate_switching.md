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
| `SpearmanCorrelation` | `[-1, 1]`, higher is better | The average per-objective Spearman rank correlation. An objective whose true or predicted values are all equal is left out. Based on the view that rank preservation matters for EA {cite}`yu2019spearman` |
| `RMSE` | `[0, ∞)`, lower is better | Root mean squared error |
| `R2Score` | `(-∞, 1]`, higher is better | Coefficient of determination. `nan` when the true values are all equal |

If `metrics` is omitted from `AccuracyEvaluator`'s constructor, all three metrics are used by default.

## Accuracy evaluation method: AccuracyEvaluator

`AccuracyEvaluator` requires only one method, `evaluate(surrogate, train_x, train_y) -> SurrogateAccuracy`, to be implemented.

| Class | Parameters | Evaluation method |
|---|---|---|
| `KFoldAccuracyEvaluator` | `metrics=None, n_splits=5` | k-fold cross-validation on shuffled rows, in folds whose sizes differ by at most one, retraining a copy of the surrogate per fold. Each metric is computed per fold and averaged |
| `LOOAccuracyEvaluator` | `metrics=None` | Leave-one-out cross-validation. One row has no rank, so each metric is computed once over the held-out predictions of all rows |
| `HeldOutAccuracyEvaluator` | `held_x, held_y, metrics=None` | Evaluates an already-fitted surrogate on the given held-out data, without retraining |

`KFoldAccuracyEvaluator` shuffles with the surrogate's random stream without advancing it, so adding an evaluator does not change the other draws of a run.
Each copy made for a fold or a held-out row binds `self.rng`, `self.problem`, `self.progress`, and `self.shared` as in the original; its shared values start from the current values, and a shared write stays in that copy.
An exception while fitting or predicting a held-out row propagates.

:::{warning}
Leave-one-out gives too low a rank correlation for a model whose predictions stay close to the mean of its training data: leaving out a high value lowers that mean, so the ranks look inverted.
A model that always predicts the mean gets `-1`.
On the 5-dimensional sphere function with 30 training rows, `SklearnGPRSurrogate(normalize_y=True)` had a rank correlation of about 0.5 on new points; `LOOAccuracyEvaluator` reported about -0.9 and `KFoldAccuracyEvaluator` with 5 folds about 0.4.
`RBFSurrogate` with a Gaussian kernel showed no such difference on the sphere and Rastrigin functions in 2 to 10 dimensions.
Use `KFoldAccuracyEvaluator` with `GlobalSurrogateManager` when a threshold decides a switch.
`LocalSurrogateManager` always holds out one row at a time and reads only the metrics of its evaluator.
:::

`HeldOutAccuracyEvaluator` is used for comparison against recent true evaluation points {cite}`hanawa2025switching`. `KFoldAccuracyEvaluator` requires an integer `n_splits` of at least 2.

`SurrogateAccuracy` (`metrics: dict[str, float]`, `n_samples: int`) is a simple container holding the evaluation result, with `get(name, default=nan)` to retrieve a value by metric name.
A metric that cannot be computed is `nan`. K-fold averages over the folds where the metric is defined: a fold with one row, or with equal true or predicted values, has no rank correlation. With two rows in a fold the rank correlation is only `1` or `-1`, so choose `n_splits` to leave several rows in each.
`n_samples` then counts only the rows of folds where every metric is defined, so a number below the training rows shows that some fold was left out.
With fewer than two training rows, `metrics` is empty. Every fold also needs two rows to train on, so with two rows in total all metrics are `nan` and `n_samples` is `0`.

## Switching with controllers

`ThresholdController(position, levels, metric="spearman", source="strategy.surrogate_manager")` replaces the component at `position` when the metric crosses ascending `(lower_bound, component)` levels. The highest bound that does not exceed the metric wins; a missing or non-finite metric selects the first level as the fallback.
`SmoothedController` smooths the metric and writes an integer parameter such as `gen_ctrl`; while the metric is missing or `nan` it keeps the smoothed value. Its `gm_max`/`gm_min` are non-negative integers with `gm_min <= gm_max`, `update_rate` is finite in `(0, 1]`, and `initial_error` is finite in `[0, 1]`; invalid values, including NaN, raise `ValidationError`.
With `gen_ctrl=0` the strategy keeps fitting the surrogate while the manager has an `accuracy_evaluator`, so the controller can raise the value again. A metric name that the report does not contain raises `ValidationError` with the available names.
Register a controller with `runtime.add_controller(controller)`; it decides once per committed step and returns `ReplaceComponent` or `SetParameter` commands.

The following example replaces a surrogate manager with `ThresholdController`:

```python
import numpy as np
from saealib import Optimizer, Problem, ThresholdController, max_fe
from saealib.surrogate.training_set import ArchiveObjectiveSet
from saealib.surrogate.manager import GlobalSurrogateManager
from saealib.surrogate.accuracy_evaluator import KFoldAccuracyEvaluator
from saealib.surrogate import SklearnGPRSurrogate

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
| `ParameterSchedule` | `position, name, schedule, max_fe=None` | Writes `schedule(ratio)` with `max_fe` or `schedule(state)` without it to one runtime parameter |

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
