---
primary_layer: layer2
related_layers: [layer3]
page_type: concept
---

# Transforming values

Surrogates, training sets, and acquisition functions compare distances and sizes, so a variable with a wide range outweighs one with a narrow range.
saealib therefore transforms the values right before such a component reads them.
Everything outside the component stays in the units of the problem: the archive, the candidates, the predictions, callbacks, and the result.

## Defaults

- Variables are scaled so that the bounds become 0 and 1, for every surrogate, nearest-neighbor training set, and acquisition function.
- Objectives are scaled for `ParEGOAcquisition` (by their range) and `SklearnGPRSurrogate` (to mean 0 and standard deviation 1). Other components read them as they are.
- In a manager that uses `targets`, a transform without `columns` (including the model's default) applies to every learned target column, including `"g"`. The `training_set` path keeps its existing rule.
- Rows encoded by a `feature_encoder` and variables that have no bounds are left as they are.

A length or distance you give a component counts in the transformed units.
`GaussianKernel(length_scale=0.2)` is a fifth of the box, and so is `delta=0.2` of `CORSDistance`.

`Optimizer.diagnose()` lists the transforms in effect and where each comes from, under the code `transform_selected`.

## Changing them

`with_transform` sets the steps for the variables (`x`), the objectives (`f`), or both.
On an `Optimizer` it counts for the whole run; on a component it counts for that component and everything below it.
The nearest setting wins, separately for `x` and `f`.

```python
import numpy as np
from saealib import (
    BoundsScaling,
    GlobalSurrogateManager,
    IndividualBasedStrategy,
    LogTransform,
    Optimizer,
    Problem,
    SklearnGPRSurrogate,
)

problem = Problem(
    func=lambda x: (np.log10(x[0]) + 2.0) ** 2 + (x[1] - 3.0) ** 2,
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[1e-5, 0.0],
    ub=[1.0, 10.0],
)
surrogate = SklearnGPRSurrogate()
optimizer = Optimizer(
    problem,
    strategy=IndividualBasedStrategy(
        surrogate_manager=GlobalSurrogateManager(surrogate)
    ),
)
optimizer.with_transform(x=[LogTransform(columns=[0]), BoundsScaling()])
surrogate.with_transform(f=None)
```

| Setting | Effect |
|---|---|
| `x=BoundsScaling()` | The bounds become 0 and 1 (the default) |
| `x=LogTransform(columns=[0])` | Column 0 becomes its base-10 logarithm, so one unit is a factor of ten |
| `x=[LogTransform(columns=[0]), BoundsScaling()]` | First the logarithm, then the bounds of the logarithm become 0 and 1 |
| `x=None` | The units of the problem |
| `f=RangeScaling()` | The smallest and largest evaluated value become 0 and 1 |
| `f=StandardScaling()` | Mean 0 and standard deviation 1 over the evaluated rows |

Steps run in order, and each one measures what the earlier steps left, including the bounds.
`RangeScaling` and `StandardScaling` measure the archive rows that are finite and inside the bounds, also for a surrogate that is trained on a few neighbors and for encoded rows.
Each call of a surrogate manager measures them once, and when the archive has no such row these steps are not applied.

`columns` counts from 0. For `f`, a setting on the `Optimizer` or on a component above names the objectives of the problem.
In a manager that uses `training_set`, a surrogate that learns one objective, as in `PerObjectiveSurrogate`, takes the part that concerns it; a setting on that child surrogate itself names its own columns, so its only objective is column 0.
In a manager that uses `targets`, `columns` always names objectives of the problem, also on a surrogate or on a child of `PerObjectiveSurrogate`. For example, `with_transform(f=StandardScaling(columns=(0,)))` scales objective 0 even when `targets=["g", "f"]`. The same column number on a child still means objective 0, not the child's own column 0.
A transform on a manager that uses `targets` without `columns` applies to every learned target column, including `"g"`; the `training_set` path keeps its existing rule.
`minimize` and `maximize` take the same setting as `transform={"x": None}`, and a component spec takes it under the key `transform`.

A setting is part of the configuration, so a run does not accept a new one.
To change it, replace the component with one that has the new setting.
A component called outside a run reads the values as given.

## Limits

- `f` takes only steps that subtract and divide, because a predicted mean and standard deviation cannot be changed back exactly through another function. Return the logarithm of an objective from `func` instead.
- Before the first evaluation, each step for `x` is tried at 33 evenly spaced values between the bounds of each variable. A step that has no finite value there, such as a logarithm of 0 at a bound, or that is not strictly increasing or decreasing is refused. A gap between these values is found only when a component reads such a value, and stops the run.
- Every prediction channel that holds objectives is changed back. A channel that states no `kind` counts as objectives, unless a `predicts` mapping of the manager around the surrogate names another kind for that channel. The `objective` channel stays objectives. For several objectives, `samples` need exactly one axis, besides the first, as long as the number of objectives. `covariance` cannot be rescaled. The error names the component to call `with_transform(f=None)` on.
- In the `training_set` path, labels, ranks, win rates, and constraint values are never transformed. In the `targets` path, a transform without `columns` applies to every learned target column, including constraint targets; explicit column numbers still name problem objectives.
- `with_transform` changes what components read, not where candidates are generated. Sampling, crossover, and mutation still work in the units of the problem.
- Comparators are not affected. `SPEA2Comparator` and `WeightedSumComparator` use the objectives as `func` returns them.
- `ExpectedImprovement(xi=...)` is in the units of the objective unless the acquisition function has a step for `f`.

## Writing your own step

A component contains no code for transforms. A class may state the default of its instances in one line:

```python
from saealib import RBFSurrogate, RangeScaling


class ScaledRBF(RBFSurrogate):
    default_transform = {"f": RangeScaling()}
```

Subclass `Transform` for a function of one value, and `Scaling` for a shift and a width:

```python
import numpy as np
from saealib.transforms import Scaling, Transform


class SquareRoot(Transform):
    def apply(self, values):
        return np.sqrt(values)


class MedianScaling(Scaling):
    def fit(self, values, bounds):
        shift = np.median(values, axis=0)
        return shift, np.median(np.abs(values - shift), axis=0)
```

`apply` has to be strictly increasing or strictly decreasing between the bounds.
A width of 0 leaves its column undivided.

An acquisition function receives an archive whose columns are transformed. It reads them with `archive.x`, `archive.f`, `get_array()`, or `get_knn()`; `archive.genomes` and `archive.extract()` are refused, because they would return the original values.
With a `feature_encoder`, `archive.x` holds the encoded rows, also when the transforms are switched off.

## References

- {py:meth}`saealib.Optimizer.with_transform`
- {py:class}`saealib.BoundsScaling`
- {py:class}`saealib.RangeScaling`
- {py:class}`saealib.StandardScaling`
- {py:class}`saealib.LogTransform`
- {py:class}`saealib.transforms.Transform`
- {py:class}`saealib.transforms.Scaling`
