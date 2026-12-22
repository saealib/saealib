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
The seed belongs to the run. Two runtimes created from the same optimizer configuration with the same seed produce identical results when the environment, component configuration, and a deterministic strategy with the same inputs and random streams are the same, and the objective and other evaluated inputs, the order and batches in which results are applied, and the termination behavior are the same. Deterministic objectives, serial evaluation, and time-independent termination meet this condition; asynchronous completion order, OS scheduling, external nondeterminism, and timeouts are not fixed by the seed. The current runtime does not record or replay the order and batches in which asynchronous results are applied.

```python
import numpy as np
from saealib import (
    CrossoverBLXAlpha,
    GA,
    GaussianKernel,
    IndividualBasedStrategy,
    LHSInitializer,
    LocalSurrogateManager,
    MeanPrediction,
    MutationUniform,
    Optimizer,
    Problem,
    RBFSurrogate,
    SequentialSelection,
    TruncationSelection,
    max_fe,
)


def expensive_func(x):
    return np.sum(x**2)


DIM = 10
SEED = 0

problem = Problem(
    func=expensive_func,
    dim=DIM,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-5.0] * DIM,
    ub=[5.0] * DIM,
)


def build_optimizer(max_fe_value):
    algorithm = GA(
        crossover=CrossoverBLXAlpha(0.7, 0.4),
        mutation=MutationUniform(0.3),
        parent_selection=SequentialSelection(),
        survivor_selection=TruncationSelection(),
    )
    manager = LocalSurrogateManager(RBFSurrogate(kernel=GaussianKernel()))
    strategy = IndividualBasedStrategy(
        evaluation_ratio=0.1,
        algorithm=algorithm,
        surrogate_manager=manager,
        acquisition=MeanPrediction(),
    )
    return Optimizer(
        problem,
        strategy=strategy,
        initializer=LHSInitializer(
            n_init_archive=5 * DIM, n_init_population=4 * DIM, seed=SEED
        ),
        termination=max_fe(max_fe_value),
    )


def run_once(max_fe_value):
    with build_optimizer(max_fe_value).create_runtime(seed=SEED) as runtime:
        runtime.run()
        return runtime.result()


result1 = run_once(100)
result2 = run_once(100)
print(np.allclose(result1.x, result2.x), result1.fe, result2.fe)
```

To preserve reproducibility, recreate the `SurrogateManager` and `AcquisitionFunction` with the same configuration for each run, and pass the same seed to `create_runtime`. The constructor `rng` of `ParEGOAcquisition`/`EHVIAcquisition` and a wrapped pymoo engine's configured `seed` apply only outside saealib runs; inside a run the component's position stream supplies randomness.
`LocalSurrogateManager` does not take an acquisition function; pass it separately as the `acquisition` argument of `Optimizer` or the strategy.

## Checkpoint support in this version

The current runtime does not support saving or resuming a run.
`CheckpointCallback` is exported for compatibility but constructing it raises `ConfigurationError`, and `OptimizationState` has no `save` or `load` method.
`Optimizer` also has no `run_from` or `checkpoint_path` arguments.

To rerun an experiment with the same configuration, rebuild the `Optimizer` with the same component settings and create a new runtime with the same seed as shown above.
`Result.history_series()` and the History channels recorded during a run remain available for analyzing a completed run; they are not a resume format.

## Related concepts and reference

- {py:class}`saealib.Optimizer`
- {py:class}`saealib.Runtime`
- {py:class}`saealib.OptimizationState`
- {py:class}`saealib.Result`
- {py:class}`saealib.CheckpointCallback`
- {py:func}`saealib.minimize`
