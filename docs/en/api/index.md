---
primary_layer: cross
related_layers: [layer1, layer2, layer3, layer4]
page_type: entry
---

# API reference

The API reference is organized around the root package and its public namespaces.
Deep implementation-module paths are not documented as canonical imports.

## Public API layers

Use the following public layers when choosing an import path.

- **Root convenience API**: everyday entry points and shared data types.

  ```python
  import saealib as sl

  result = sl.minimize(sl.benchmarks.sphere(n_var=2), max_fe=50, seed=0)
  ```

- **Public namespaces**: domain packages grouped by responsibility.

  ```python
  import saealib as sl

  surrogate = sl.surrogate.RBF(kernel=sl.surrogate.rbf_kernel.Gaussian())
  mutation = sl.mutation.Polynomial()
  strategy = sl.strategy.IndividualBased(0.1)
  ```

- **Framework extension API**: components, roles, configuration, and runtime
  controls used to extend a run.

  ```python
  from saealib.component import Component, Role, runtime_parameters, standalone
  from saealib.execution import ReplaceComponent, Runtime, SetParameter
  ```

- Implementation modules below these facades are not substitutes for the
  public API. Private modules use a leading underscore and carry no
  compatibility guarantee.

Names exported from a namespace are not automatically re-exported from the
root, and an existing root import does not by itself make every namespace name
a root export.

Add a new root export only when it is broadly useful, expected to remain
stable, and clearly improves common imports.
Place other names in the corresponding public namespace.

```{toctree}
:maxdepth: 2

imports
core
execution
space
feedback
highlevel
optimizer
exceptions
registry
problem
transforms
variables
comparators
decomposition
population
algorithms
operators
surrogate
acquisition
strategies
initialization
evaluation
termination
callbacks
utils
../references
```
