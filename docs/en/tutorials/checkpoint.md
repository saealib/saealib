---
primary_layer: layer2
page_type: guide
---

# Reproducibility and Checkpointing

Makes long-running optimizations reproducible and explains the current checkpoint support.

:::{admonition} What you'll be able to do
:class: tip

By the end of this page, you'll be able to reproduce a run with a random seed and understand the current checkpointing boundary.
:::

For a single run with the high-level API, use the [high-level API](highlevel_api.md); for finer control of run state, see the [low-level API](lowlevel_api.md).
This page covers reproducibility with `Optimizer.create_runtime` and the current status of saving and resuming a run.

## Reproduce runs with a random seed

Create an `Optimizer` with the components you want, then pass the same seed to `create_runtime(seed=...)`.
The seed belongs to the run. With serial evaluation, a deterministic objective, and a termination condition that does not depend on time, two runtimes created from the same optimizer configuration with the same seed produce identical results in the same environment. [Runtime](../framework/runtime.md) gives the full conditions, including those for asynchronous runs.

```python
import numpy as np
import saealib as sl


def expensive_func(x):
    return np.sum(x**2)


DIM = 10
SEED = 0

problem = sl.Problem(
    func=expensive_func,
    dim=DIM,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-5.0] * DIM,
    ub=[5.0] * DIM,
)


def build_optimizer(max_fe_value):
    algorithm = sl.algorithm.GA(
        crossover=sl.crossover.BLXAlpha(0.7, 0.4),
        mutation=sl.mutation.Uniform(prob_var=0.3),
        parent_selection=sl.parent_selection.Sequential(),
        survivor_selection=sl.survivor_selection.Truncation(),
    )
    manager = sl.surrogate.manager.Local(sl.surrogate.RBF(kernel=sl.surrogate.rbf_kernel.Gaussian()))
    strategy = sl.strategy.IndividualBased(
        evaluation_ratio=0.1,
        algorithm=algorithm,
        surrogate_manager=manager,
        acquisition=sl.acquisition.MeanPrediction(),
    )
    return sl.Optimizer(
        problem,
        strategy=strategy,
        initializer=sl.initializer.LHS(
            n_init_archive=5 * DIM, n_init_population=4 * DIM, seed=SEED
        ),
        termination=sl.max_fe(max_fe_value),
    )


def run_once(max_fe_value):
    with build_optimizer(max_fe_value).create_runtime(seed=SEED) as runtime:
        runtime.run()
        return runtime.result()


result1 = run_once(100)
result2 = run_once(100)
print(np.allclose(result1.x, result2.x), result1.fe, result2.fe)
```

To preserve reproducibility, recreate the `sl.surrogate.manager.SurrogateManager` and `sl.acquisition.AcquisitionFunction` with the same configuration for each run, and pass the same seed to `create_runtime`. A `seed` configured on a wrapped pymoo engine has no effect inside a run. The constructor `rng` of `sl.acquisition.ParEGO`/`sl.acquisition.EHVI` is used only by direct calls described in [sl.acquisition.AcquisitionFunction](../concepts/surrogate_modeling/acquisition_functions.md).
`sl.surrogate.manager.Local` does not take an acquisition function; pass it separately as the `acquisition` argument of `Optimizer` or the strategy.

## Checkpoint support in this version

The current runtime does not support saving or resuming a run.
`CheckpointCallback` is exported for compatibility but constructing it raises `ConfigurationError`, and `OptimizationState` has no `save` or `load` method.
`Optimizer` also has no `run_from` or `checkpoint_path` arguments. The `saealib` command-line help lists only `run`, but the direct `saealib resume --run ...` command exits with a configuration error because resume is not supported in this version.

To rerun an experiment with the same configuration, rebuild the `Optimizer` with the same component settings and create a new runtime with the same seed as shown above.
`Result.history_series()` and the History tables recorded during a run remain available for analyzing a completed run; they are not a resume format.

## Related concepts and reference

- {py:class}`saealib.Optimizer`
- {py:class}`saealib.Runtime`
- {py:class}`saealib.core.OptimizationState`
- {py:class}`saealib.Result`
- {py:class}`saealib.CheckpointCallback`
- {py:func}`saealib.minimize`
