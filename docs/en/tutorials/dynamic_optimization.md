---
primary_layer: layer2
page_type: guide
---

# Dynamic Switching Based on Surrogate Accuracy

The prediction accuracy of a surrogate model changes as generations progress.

Early on, when training data is scarce, accuracy is low; as the archive fills in, accuracy rises; and once the search converges and the gap between objective values narrows, accuracy can drop again.

This page covers how to switch the evaluation strategy or the `sl.surrogate.manager.SurrogateManager` at runtime in response to these changes.

:::{admonition} What you'll be able to do
:class: tip

By the end of this page, you'll be able to track surrogate accuracy and switch `sl.strategy.OptimizationStrategy` or `sl.surrogate.manager.SurrogateManager` during a run with a controller.
:::

For a fixed evaluation strategy, use the [low-level API](lowlevel_api.md); for the accuracy metric and evaluator reference, see [sl.surrogate.switcher.AccuracyBasedSurrogateSwitcher](../concepts/surrogate_modeling/surrogate_switching.md).
This page shows how to register a controller while reading surrogate accuracy.

## Set up the problem

The example uses the simple Sphere function.

```python
import numpy as np


def expensive_func(x):
    return np.sum(x**2)


DIM = 10
SEED = 0
```

## Track surrogate accuracy

Passing an `accuracy_evaluator` to `sl.surrogate.manager.SurrogateManager` computes accuracy on every fit and records it in `surrogate_manager.last_accuracy`.
When a controller is registered, the run also publishes `state.surrogate_accuracy` at generation end.

`sl.surrogate.accuracy_evaluator.LOO` computes accuracy via leave-one-out cross-validation on the current training data, without preparing any additional held-out data.
Its rank correlation can be far too low for a model that predicts close to the mean of its training data; see the warning in [sl.surrogate.switcher.AccuracyBasedSurrogateSwitcher](../concepts/surrogate_modeling/surrogate_switching.md).

```python
import saealib as sl
from saealib import (
    Optimizer,
    Problem,
    max_fe,
)

problem = Problem(
    func=expensive_func,
    dim=DIM,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-5.0] * DIM,
    ub=[5.0] * DIM,
)


def make_algorithm():
    return sl.algorithm.GA(
        crossover=sl.crossover.BLXAlpha(0.7, 0.4),
        mutation=sl.mutation.Uniform(prob_var=0.3),
        parent_selection=sl.parent_selection.Sequential(),
        survivor_selection=sl.survivor_selection.Truncation(),
    )


def make_manager():
    return sl.surrogate.manager.Local(
        sl.surrogate.RBF(kernel=sl.surrogate.rbf_kernel.Gaussian()),
        accuracy_evaluator=sl.surrogate.accuracy_evaluator.LOO(),
    )


ib_strategy = sl.strategy.IndividualBased(
    evaluation_ratio=0.1,
    algorithm=make_algorithm(),
    surrogate_manager=make_manager(),
    acquisition=sl.acquisition.MeanPrediction(),
)
ps_strategy = sl.strategy.PreSelection(
    n_candidates=40,
    n_select=4,
    algorithm=make_algorithm(),
    surrogate_manager=make_manager(),
    acquisition=sl.acquisition.MeanPrediction(),
)
```

`last_accuracy` is a `SurrogateAccuracy` instance; retrieve a value by metric name with `.get("spearman")`.
On the first generation the reported accuracy can be missing until a fit has happened.

## Switch the evaluation strategy with sl.controller.Threshold

`sl.controller.Threshold(position, levels, metric="spearman", source="strategy.surrogate_manager")` replaces the component at `position` when the accuracy metric crosses ascending `(lower_bound, component)` levels.
The first level is the fallback when accuracy is unavailable; each higher bound selects its component when the metric is at or above it.

The following example switches between `sl.strategy.IndividualBased` and `sl.strategy.PreSelection` at each committed step.
Register the controller before the run advances:

```python
import saealib as sl
optimizer = Optimizer(
    problem,
    strategy=ib_strategy,
    initializer=sl.initializer.LHS(
        n_init_archive=5 * DIM,
        n_init_population=4 * DIM,
        seed=SEED,
    ),
    termination=max_fe(120),
)
with optimizer.create_runtime(seed=SEED) as runtime:
    runtime.add_controller(
        sl.controller.Threshold(
            position="strategy",
            levels=[(0.0, ib_strategy), (0.56, ps_strategy)],
        )
    )
    runtime.run()
    result = runtime.result()

print(result.fe)
```

Running this, the search stays on `sl.strategy.IndividualBased` while accuracy is unavailable or below the threshold, and switches to `sl.strategy.PreSelection` once accuracy is at or above the threshold.
The controller applies the replacement at the next commit point; a component replacement is validated there and can be rejected if the new configuration is incompatible.

## Switch the surrogate manager or a parameter

Use the same controller with a different position for a surrogate manager or a runtime parameter:

| Controller | What it changes |
|---|---|
| `sl.controller.Threshold(position="strategy.surrogate_manager", levels=[(0.0, fallback), (0.56, primary)])` | Replaces the manager when accuracy crosses the threshold |
| `sl.controller.Threshold(position="strategy", levels=[(0.0, ib_strategy), (0.56, ps_strategy)])` | Replaces the strategy when accuracy crosses the threshold |
| `sl.controller.Smoothed(position="strategy", name="gen_ctrl", gm_max=5, gm_min=0)` | Smooths the accuracy into an integer parameter such as `sl.strategy.GenerationBased.gen_ctrl` |
| `sl.controller.Stagnation(patience, commands, measure)` | Fires a command sequence after steps without improvement |
| `sl.controller.ParameterSchedule(position, name, schedule, max_fe=None)` | Writes a scheduled value such as a shrinking `population_size` at every commit point |

For `sl.controller.Smoothed`, the target strategy must declare `gen_ctrl` as a runtime parameter, as `sl.strategy.GenerationBased` does.
`sl.controller.Smoothed` keeps its smoothed error on the controller instance, so use one instance per run.

The `sl.surrogate.switcher.Manager`, `sl.surrogate.switcher.Strategy`, and `sl.surrogate.switcher.GenCtrl` classes remain available but emit a `DeprecationWarning`; use the controllers in new configurations.

## Related concepts and reference

- {py:class}`saealib.controller.Threshold` / {py:class}`saealib.controller.Smoothed` / {py:class}`saealib.controller.Stagnation`
- [sl.surrogate.switcher.AccuracyBasedSurrogateSwitcher](../concepts/surrogate_modeling/surrogate_switching.md)
- {py:class}`saealib.surrogate.accuracy_evaluator.LOO` / {py:class}`saealib.surrogate.accuracy_evaluator.HeldOut` / {py:class}`saealib.surrogate.accuracy_evaluator.KFold`
- {py:class}`saealib.SurrogateAccuracy`
- {py:class}`saealib.Optimizer`
