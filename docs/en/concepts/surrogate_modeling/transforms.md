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
- Objectives are scaled for `sl.acquisition.ParEGO` (by their range) and for `sl.surrogate.SklearnGPR` and `sl.surrogate.Kriging` (to mean 0 and standard deviation 1). Other components read them as they are.
- Rows encoded by a `feature_encoder` and variables that have no bounds are left as they are.

A length or distance you give a component counts in the transformed units.
`sl.surrogate.rbf_kernel.Gaussian(length_scale=0.2)` is a fifth of the box, and so is `delta=0.2` of `sl.acquisition.CORSDistance`.

`Optimizer.diagnose()` lists the transforms in effect and where each comes from, under the code `transform_selected`.

## Changing them

`with_transform` sets the steps for the variables (`x`), the objectives (`f`), or both.
On an `Optimizer` it counts for the whole run; on a component it counts for that component and everything below it.
The nearest setting wins, separately for `x` and `f`.

```python
import numpy as np
import saealib as sl

problem = sl.Problem(
    func=lambda x: (np.log10(x[0]) + 2.0) ** 2 + (x[1] - 3.0) ** 2,
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[1e-5, 0.0],
    ub=[1.0, 10.0],
)
surrogate = sl.surrogate.SklearnGPR()
optimizer = sl.Optimizer(
    problem,
    strategy=sl.strategy.IndividualBased(
        surrogate_manager=sl.surrogate.manager.Global(surrogate)
    ),
)
optimizer.with_transform(x=[sl.transform.Log(columns=[0]), sl.transform.BoundsScaling()])
surrogate.with_transform(f=None)
```

| Setting | Effect |
|---|---|
| `x=sl.transform.BoundsScaling()` | The bounds become 0 and 1 (the default) |
| `x=sl.transform.Log(columns=[0])` | Column 0 becomes its base-10 logarithm, so one unit is a factor of ten |
| `x=[sl.transform.Log(columns=[0]), sl.transform.BoundsScaling()]` | First the logarithm, then the bounds of the logarithm become 0 and 1 |
| `x=None` | The units of the problem |
| `f=sl.transform.RangeScaling()` | The smallest and largest evaluated value become 0 and 1 |
| `f=sl.transform.StandardScaling()` | Mean 0 and standard deviation 1 over the evaluated rows |

Steps run in order, and each one measures what the earlier steps left, including the bounds.
`sl.transform.RangeScaling` and `sl.transform.StandardScaling` measure the archive rows that are finite and inside the bounds, also for a surrogate that is trained on a few neighbors and for encoded rows.
Each call of a surrogate manager measures them once, and when the archive has no such row these steps are not applied.
Each nested `sl.surrogate.rows.RowSelector` computes its distances and objective values with its own `x` and `f` transforms, so an outer selector and an inner selector can use different steps and an inner selector can read untransformed objectives with `f=None`.

`columns` counts from 0. For `f`, a setting on the `Optimizer` or on a component above names the objectives of the problem.
In a manager that uses `training_set`, constraint values, labels, ranks, and win rates are not transformed. A surrogate that learns one objective, as in `sl.surrogate.PerObjective`, takes the part of the transform that concerns it; a setting on that child surrogate itself names its own columns, so its only objective is column 0.
In a manager that uses `targets`, `columns` always names objectives of the problem, also on a surrogate or on a child of `sl.surrogate.PerObjective`. For example, `with_transform(f=sl.transform.StandardScaling(columns=(0,)))` scales objective 0 even when `targets=["g", "f"]`. On a child, the same column number names objective 0, not the child's own column 0. A transform on such a manager without `columns`, including the model's default, applies to every learned target column, including `"g"`. A `sl.surrogate.rows.RowSelector` reads its objective values through its `f` setting, so `with_transform(f=...)` on a row selector (or above it) applies to `data.f`.
`minimize` and `maximize` take the same setting as `transform={"x": None}`, and a component spec takes it under the key `transform`.

A setting is part of the configuration, so a run does not accept a new one.
To change it, replace the component with one that has the new setting.
A component called outside a run reads the values as given.

## Limits

- `f` takes only steps that subtract and divide, because a predicted mean and standard deviation cannot be changed back exactly through another function. Return the logarithm of an objective from `func` instead.
- Before the first evaluation, each step for `x` is tried at 33 evenly spaced values between the bounds of each variable. A step that has no finite value there, such as a logarithm of 0 at a bound, or that is not strictly increasing or decreasing is refused. A gap between these values is found only when a component reads such a value, and stops the run.
- Every {term}`prediction quantity <predicted quantity>` that holds objectives is changed back. A quantity that states no `kind` counts as objectives, unless a `predicts` mapping of the manager around the surrogate names another kind for that quantity. The `objective` quantity stays objectives. For several objectives, `samples` need exactly one axis, besides the first, as long as the number of objectives. `covariance` cannot be rescaled. The error names the component to call `with_transform(f=None)` on.
- `with_transform` changes what components read, not where candidates are generated. Sampling, crossover, and mutation still work in the units of the problem.
- Comparators are not affected. `sl.comparator.SPEA2` and `sl.comparator.WeightedSum` use the objectives as `func` returns them.
- `sl.acquisition.ExpectedImprovement(xi=...)` is in the units of the objective unless the acquisition function has a step for `f`.

## Writing your own step

A component contains no code for transforms. A class may state the default of its instances in one line:

```python
import saealib as sl


class ScaledRBF(sl.surrogate.RBF):
    default_transform = {"f": sl.transform.RangeScaling()}
```

Subclass `sl.transform.Transform` for a function of one value, and `sl.transform.Scaling` for a shift and a width:

```python
import numpy as np
import saealib as sl


class SquareRoot(sl.transform.Transform):
    def apply(self, values):
        return np.sqrt(values)


class MedianScaling(sl.transform.Scaling):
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
- {py:class}`sl.transform.BoundsScaling`
- {py:class}`sl.transform.RangeScaling`
- {py:class}`sl.transform.StandardScaling`
- {py:class}`saealib.transform.Log`
- {py:class}`sl.transform.Transform`
- {py:class}`sl.transform.Scaling`
