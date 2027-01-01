---
primary_layer: layer2
page_type: guide
---

# Logging Progress

Record optimization progress with the standard `logging` module.

:::{admonition} What you'll be able to do
:class: tip

By the end of this page, you'll be able to record progress, warnings, and custom events with Python's standard `logging` module.
:::

Use the [High-level API](highlevel_api.md) for a basic optimization, and see the [Low-Level API](lowlevel_api.md) when you need to tune generation-level configuration.
This page shows how to configure the destination and level for standard logging and record built-in or custom events.

## Use the default logging behavior

`Optimizer.create_runtime()` registers `logging_generation` on the run's `CallbackManager` for `GenerationStartEvent`.
`minimize`/`maximize` keep it when `verbose=True` (the default) and unregister it when `verbose=False`.

However, this handler only calls `logging.getLogger(__name__).info(...)`, so nothing is displayed unless INFO-level output is enabled on Python's `logging` module.

```python
import numpy as np
from saealib import minimize


def expensive_func(x):
    return np.sum(x**2)


DIM = 5

# nothing is printed here since logging.basicConfig has not been called yet
result = minimize(
    expensive_func, dim=DIM, lb=[-5.0] * DIM, ub=[5.0] * DIM, max_fe=100, seed=0
)
```

To display progress, enable INFO level with `logging.basicConfig`.

```python
import logging

logging.basicConfig(level=logging.INFO, format="%(message)s")

result = minimize(
    expensive_func, dim=DIM, lb=[-5.0] * DIM, ub=[5.0] * DIM, max_fe=100, seed=0
)
# Generation 0 started. fe: 25. Best f: [14.04274116]
# Generation 1 started. fe: 27. Best f: [14.04274116]
# ...
```

`logging_generation` switches what it records based on the number of objectives: for single-objective it records the best feasible objective value, and for multi-objective it records the size of the best feasible first front and the range of values per objective, using the problem direction as `Result` does. With no row inside the bounds it logs `n/a`.

If you don't want progress recorded at all, specify `verbose=False` to leave the handler unregistered.

```python
result = minimize(
    expensive_func,
    dim=DIM,
    lb=[-5.0] * DIM,
    ub=[5.0] * DIM,
    max_fe=100,
    seed=0,
    verbose=False,
)
```

## Write progress to a file

Adding a `FileHandler` to the `saealib` logger writes progress out to a file.

```python
import logging

file_handler = logging.FileHandler("optimization.log")
file_handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))

saealib_logger = logging.getLogger("saealib")
saealib_logger.addHandler(file_handler)
saealib_logger.setLevel(logging.INFO)

result = minimize(
    expensive_func, dim=DIM, lb=[-5.0] * DIM, ub=[5.0] * DIM, max_fe=100, seed=0
)
```

## Log hypervolume for multi-objective problems

For multi-objective problems, registering the handler returned by `logging_generation_hv(reference_point)` records the hypervolume for each generation. The front and reference point are converted with the problem direction, so pass `reference_point` in raw objective space on the worse side of the front; its shape must be `(n_obj,)` (a scalar or 0-d array is accepted for one objective), and another shape raises `ValidationError` naming both shapes when INFO logging is enabled. With logging disabled the handler does nothing, and it logs nothing when no row is inside the bounds.

```python
import numpy as np
from saealib import (
    GenerationStartEvent,
    Optimizer,
    logging_generation,
    logging_generation_hv,
    max_fe,
)
from saealib.benchmarks import zdt1

problem = zdt1(n_var=5)
optimizer = Optimizer(problem, termination=max_fe(200))

with optimizer.create_runtime(seed=0) as runtime:
    # remove the default logging_generation and swap in the HV-based one
    runtime.callbacks.unregister(GenerationStartEvent, logging_generation)
    runtime.callbacks.register(
        GenerationStartEvent,
        logging_generation_hv(reference_point=np.array([1.1, 1.1])),
    )
    runtime.run()
# Generation 0. fe: 25. HV: 0.612345
# ...
```

By minimization convention, `reference_point` should be a value larger than the best achievable value for each objective.

## Handle warning-level logs

Some components record numerical issues via `logger.warning(...)`.

For example, `sl.surrogate.RBF` issues a warning when the kernel matrix becomes ill-conditioned.

saealib does not configure an output handler of its own. It installs only a `NullHandler`, which
produces no output.

If you want to display warnings or other `saealib` logs, configure Python's `logging` module
yourself. For example, enabling WARNING-level logs makes an ill-conditioned kernel matrix warning
from `sl.surrogate.RBF` visible.

```python
import logging
import numpy as np
import saealib as sl

logging.basicConfig(level=logging.WARNING)

surrogate = sl.surrogate.RBF(kernel=sl.surrogate.rbf_kernel.Gaussian(length_scale=1.0), solver="solve")
surrogate.fit(np.array([[0.0], [0.0], [0.0]]), np.array([1.0, 2.0, 3.0]))
```

## Add custom logging

If you want to log something other than what `logging_generation`/`logging_generation_hv` record, register your own handler on `runtime.callbacks`.

See [CallbackManager](../concepts/observation_and_state/callbacks.md) for the underlying mechanism.

## Related concepts and reference

- {py:func}`saealib.logging_generation` / {py:func}`saealib.logging_generation_hv`
- {py:class}`saealib.CallbackManager` / {py:class}`saealib.GenerationStartEvent`
- {py:func}`saealib.minimize`
- [Diagnostics and observation](../concepts/observation_and_state/diagnostics.md)
