---
primary_layer: layer4
related_layers: [layer3]
page_type: concept
---

# Component

A component is an ordinary Python object whose execution behavior stays separate from the run that binds it.
The `Component` base class defines the reserved runtime attributes and records how each instance was constructed.

## Component's role

Component owns the boundary between a configurable object and the run that drives it.
It does not own the run's collections or callbacks: an optimizer describes the work, while the runtime holds the published population, archive, Pareto archive, and observation.

`Component` reserves three attribute names. `rng` and `problem` are read-only facts the run binds; reading them outside a bound run raises `ConfigurationError` with code `component_unbound`. `pending` is a view that holds a change for the run's next commit point. On a component no running tree binds, reads are ordinary attribute reads and writes are refused with `component_unbound`; inside a run, `component.pending.name = value` and `del component.pending.name` change or cancel a pending value.

Subclasses keep settings in ordinary attributes and do not need to call `super().__init__()`.
A component declares which settings may change during a run with `@runtime_parameters(...)`; a method that must keep several values consistent is declared with `@updates(...)`.
A component without declarations keeps every setting fixed for the run.

## Roles and behavior

Behavior is carried by role methods defined on a component base class such as `Algorithm`, `OptimizationStrategy`, `Initializer`, `Surrogate`, `AcquisitionFunction`, `Evaluator`, or `Comparator`.
`role_method`, `roles_of`, and `register_role` in `saealib.component` expose the role table; a user normally subclasses the base class instead of registering a new role.
Role methods are validated for compatible overrides, and calls made through a role boundary are observed by the runtime.

Components do not hold the working collections they update through `Population` arguments; a strategy receives the step's working population and archive and returns a `Proposal` or modifies the population in place through its documented contract.

```python
import numpy as np
from saealib import Mutation, runtime_parameters


@runtime_parameters("step_scale")
class ScaledMutation(Mutation):
    def __init__(self, base_scale=0.1):
        self.base_scale = base_scale
        self.step_scale = 1.0

    def mutate_batch(self, candidates_batch, mutate_range, rng=None):
        rng = rng if rng is not None else self.rng
        span = np.asarray(mutate_range[1]) - np.asarray(mutate_range[0])
        noise = rng.normal(0.0, self.base_scale * self.step_scale * span, candidates_batch.shape)
        return np.clip(candidates_batch + noise, *mutate_range)
```

A run binds `rng` and `problem` while the component is active, and a change to `step_scale` through `pending` or `SetParameter` is applied at the next commit point.

## Construction time and use time

The metaclass snapshots each construction call against the signature of its constructor (`__init__`, or `__new__` when `__init__` is `object.__init__`) and stores the arguments in an internal construction record. Copy, deepcopy, and pickle carry that record as part of the component, and rebuilding a component from it is how the runtime reconstructs a component whose non-declared argument changed.

Each run, branch, and cross-validation fold works on a copy of the component, and default values are copied with it.
To tell "not given" from a given value, use `None`, or a member of an `enum` defined at module level when `None` is a valid value:

```python
import enum
from saealib import CrossoverBLXAlpha


class Scale(enum.Enum):
    AUTO = "auto"


class ScaledCrossover(CrossoverBLXAlpha):
    def __init__(self, scale=Scale.AUTO):
        self.scale = scale
        super().__init__(prob=0.9, alpha=0.4 if scale is Scale.AUTO else scale)
```

Do not use `object()` or an instance of an ordinary class for this purpose: its copy is a different object, so an `is` comparison with the default is false inside the run.
If the default must be an instance of your own class, define `__reduce__` to return the name of the module-level variable that holds it, as a string. Such a default cannot be rebuilt from a component spec; an `enum` member can.

Components are bound when `Optimizer.create_runtime()` prepares the run's copy. After that, writing a bound component's attribute from outside its own role execution is refused: the root message points to `runtime.optimizer.pending`, and a descendant message points to a positioned `SetParameter` or `ReplaceComponent` request. The run applies accepted changes at the next commit point.

## Invariants and diagnostics

Reserved names cannot be declared by a subclass or assigned on an instance; violations raise `ConfigurationError` with code `reserved_attribute`. Reading `rng` or `problem` while a column declaration runs raises `declaration_reads_bound_name`. A setting with no `@runtime_parameters` or `@updates` declaration is still changed by `SetParameter` or `pending`: the run rebuilds the component from its constructor arguments, so state the constructor does not restore is lost. Calling `component.set_params(name=...)` with an undeclared name raises `ConfigurationError` with code `parameter_not_settable`, and assigning a bound component's attribute directly is refused with `component_write_needs_pending`.

A component that changes a setting inside its own role method changes its ordinary attribute; a caller that wants a rollback-safe change uses `pending` or a runtime command so it is validated and recorded at the commit point.

## Extension points

Subclass the component base whose role implements the behavior you need and implement its documented methods.
Use `register_role` only when defining a new kind of component base for a library extension; ordinary applications should use the existing roles.
Use `Transition` on `ReplaceComponent` when a replacement also needs to stage population columns or request true evaluations.

## Related pages

See [Runtime](runtime.md) for the run lifecycle and commit point, and [Framework extensions](extensions.md) for extension procedures.
See the [API reference](../api/index.md) for public import paths.

## References

- {py:class}`saealib.component.Component`
- {py:class}`saealib.component.Role`
- {py:class}`saealib.component.RoleMethod`
- {py:class}`saealib.component.runtime_parameters`
