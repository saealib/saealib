---
primary_layer: layer3
page_type: concept
---

# Surrogate

`saealib` restricts the responsibility of the predictive model approximating the objective function to `sl.surrogate.Surrogate`, a swappable component.
`sl.surrogate.Surrogate` knows only fit/predict — it knows nothing about how a prediction is converted into a score ([sl.acquisition.AcquisitionFunction](acquisition_functions.md)), or where training data comes from ([sl.surrogate.training_set.TrainingSet](training_set.md), via [sl.surrogate.manager.SurrogateManager](surrogate_manager.md)).

## Surrogate's role

`sl.surrogate.Surrogate` requires two methods to be implemented.

**`fit(train_x, train_y) -> None`**: Trains the model on inputs of shape `(n_samples, n_features)` and outputs of shape `(n_samples, n_obj)` (or `(n_samples,)` for single-objective).

**`predict(test_x) -> SurrogatePrediction`**: Returns predictions for inputs of shape `(n_samples, n_features)`.

The class attribute `provides_uncertainty: bool = False` indicates whether predictions carry uncertainty (standard deviation).
The default is `False`; only Gaussian Process implementations override it to `True`.

There are two marker base classes between `sl.surrogate.Surrogate` and `predict()`.

**`sl.surrogate.RegressionSurrogate`**: A marker for regression surrogates where `train_y` is a real-valued objective function output.

**`sl.surrogate.ComparisonSurrogate`**: For comparison surrogates where `train_y` is a `{0, 1}`-valued binary comparison label.
`predict_proba(test_x) -> SurrogatePrediction` (values are win probabilities in `[0, 1]`) is the primary interface, with `predict()` delegating to `predict_proba()` by default.

## SurrogatePrediction

`predict()`'s return value is `SurrogatePrediction`, a unified dataclass.

| Field | Content |
|---|---|
| `quantities` | Named `PredictedQuantity` values; each quantity holds `value` of shape `(n_samples, n_output)` and optional `std`; `kind` optionally states what the values are |
| `label` | Class labels, only present for classification models |
| `metadata` | A `dict` holding implementation-specific auxiliary information, such as SHAP values |
| `x` | Optional query points, shape `(n_samples, n_features)` |

`value` and `std` are convenience properties for the quantity the prediction points at, `"objective"` by default. `SurrogatePrediction.objective(value, std=None)` builds a single-objective prediction. The [`quantities` an acquisition function declares](acquisition_functions.md) says which quantities it reads.
When a surrogate's prediction represents a quantity that isn't the objective value (such as a novelty score), this mechanism prevents contaminating things like pbest.
Archive-based criteria such as `sl.acquisition.Novelty` instead receive candidate and archive design points directly.

## Built-in Surrogates

**`sl.surrogate.RBF(kernel, polynomial_degree="auto", solver="lstsq", alpha=1e-8)`**: A surrogate using RBF interpolation {cite}`gutmann2001rbf,regis2005cors,rasmussen2006gpml` (the origin of RBF interpolation itself is Hardy, 1971).
`kernel` is a required `sl.surrogate.rbf_kernel.RBFKernel` object with no default (built-in kernels are listed below); a custom kernel is a subclass implementing `evaluate(r)`.
`predict()` explicitly returns `std=None` (RBF interpolation provides no uncertainty).

| Parameter | Values | Role |
|---|---|---|
| `polynomial_degree` | `"auto"` (default) / `None` / `0` / `1` | Augments the system with a polynomial term (from `kernel.auto_polynomial_degree` / none / constant / linear). A conditionally positive definite kernel such as `sl.surrogate.rbf_kernel.ThinPlateSpline` requires one; a strictly positive definite kernel such as `sl.surrogate.rbf_kernel.Gaussian` does not, but resolves `"auto"` to a constant term so that predictions stay unchanged when a constant is added to every objective value. |
| `solver` | `"lstsq"` (default) / `"solve"` / `"tikhonov"` | How the (possibly augmented) linear system is solved: least squares (tolerant of rank-deficient systems) / direct / ridge-regularized via `alpha`. |
| `alpha` | `1e-8` (default) | Ridge regularization strength, used only when `solver="tikhonov"`. |

`kernel` and `polynomial_degree` are the values as configured; `resolved_kernel` and `resolved_polynomial_degree` expose what a `fit()` call actually resolves and uses, keeping the configured `sl.surrogate.rbf_kernel.RBFKernel` instance itself immutable.
Reassigning `kernel`/`polynomial_degree`/`solver`/`alpha` invalidates any fitted state; `predict()` then raises `RuntimeError` until the next `fit()`.

Kernels carrying a `length_scale` field (in the units of the [transformed variables](transforms.md): by default 1 is the width of the bounds) resolve it automatically to the median pairwise training-point distance when left `None`.

Each kernel declares two independent degrees. `min_polynomial_degree` is the lowest degree the kernel accepts — passing anything below it, `None` included, raises `ValidationError`. `auto_polynomial_degree` is what `polynomial_degree="auto"` resolves to, which may be higher than the minimum.

| Kernel | Formula | `min_polynomial_degree` | `"auto"` resolves to |
|---|---|---|---|
| `sl.surrogate.rbf_kernel.Gaussian` | $\exp\left(-\dfrac{r^2}{2\,\ell^2}\right)$ | none | `0` (constant) |
| `sl.surrogate.rbf_kernel.ThinPlateSpline` | $r^2 \log r$ (no `length_scale`) | `1` (linear) | `1` (linear) |
| `sl.surrogate.rbf_kernel.Linear` | $r$ (no `length_scale`) | `0` (constant) | `0` (constant) |
| `sl.surrogate.rbf_kernel.Cubic` | $r^3$ (no `length_scale`) | `1` (linear) | `1` (linear) |
| `sl.surrogate.rbf_kernel.Multiquadric` | $\sqrt{r^2 + \ell^2}$ | `0` (constant) | `0` (constant) |
| `sl.surrogate.rbf_kernel.Matern` (`nu=0.5/1.5/2.5`) | Matérn covariance, `length_scale` = $\ell$ | none | `0` (constant) |

All six kernels and all three `solver` values are supported: each is covered by tests and usable as shipped. Passing `polynomial_degree=None` to `sl.surrogate.rbf_kernel.Gaussian` or `sl.surrogate.rbf_kernel.Matern` is likewise supported, and drops the constant term that `"auto"` would have added.

**`sl.surrogate.Kriging(length_scale=None, nugget=1e-10, *, joint_covariance=False)`**: A dependency-free Gaussian process / Kriging regression surrogate (NumPy/SciPy only) {cite}`sacks1989dace,rasmussen2006gpml`.
It uses a Matérn 5/2 ARD kernel with zero prior mean and defaults to `default_transform={"f": StandardScaling()}` on the objectives, matching `SklearnGPR`.
With the default `length_scale=None`, each `fit()` learns one length scale per variable by maximizing the Gaussian process log marginal likelihood in log-length-scale space with deterministic multi-start L-BFGS-B inside `[1e-2, 1e2]` scaled by each training column's range (using `1.0` for a constant column), so the search bounds and starting points follow the units of `x` and raw input units work without rescaling. The signal variance is the closed-form per-objective profile `(y^T A^{-1} y) / n` for `A = R + nugget * I`, so the learned covariance is `sigma_f^2 * (R + nugget * I)`. If the optimizer fails or every target is constant, `fit` keeps finite positive length scales and emits one `RuntimeWarning`; set `length_scale` explicitly to avoid optimization. For learned fits in a manager, prefer `sl.surrogate.manager.Global` or `sl.surrogate.manager.Single`: the default `Local` manager fits once per candidate. Length-scale learning can be unstable when there are fewer than about 10 training rows per variable, and the predicted standard deviation may then be underestimated. For noisy objectives, raise `nugget`; the observation noise is not learned.
A scalar or sequence `length_scale` fixes the hyperparameters: a scalar is broadcast to every feature, a sequence gives one length scale per feature, the signal variance is one, and `nugget` is added to the training covariance diagonal.
`length_scales` returns a defensive copy of the active per-feature length scales after a fit; a multi-objective learned fit shares one per-feature length-scale vector across objectives and uses one profile signal variance per objective. Changing `length_scale` or `nugget` invalidates the fitted state.
The unit of `length_scale` depends on how the model is called: through a manager, variables are scaled to `[0, 1]` by their bounds, so `1.0` is the full bounds width; a direct `fit(x, y)` call counts in the raw units of `x`. Use `with_transform(x=None)` on the manager to keep raw input units there as well.
`fit` raises `ValidationError` when the inputs are invalid, when `nugget=0` and exact duplicate rows are present, when `joint_covariance=True` receives more than one output column, or when the training covariance is not positive definite.
`predict` returns `value` and `std` of shape `(n_test, n_obj)` for independent per-objective processes and solves the triangular system without forming a dense inverse; a very small positive `length_scale` behaves like the zero-correlation limit instead of producing NaN.
With the default `joint_covariance=False`, `covariance` is `None`; this keeps the default manager usable when one fit learns objectives and constraints together.
With `joint_covariance=True`, `predict` also returns the posterior `covariance` across test points with shape `(n_test, n_test)` and the model is restricted to single-objective regression: preparation refuses `joint_covariance=True` for a multi-objective problem before any evaluation, and `fit` refuses more than one output column. For a single objective, `StandardScaling` inverse rescaling returns the covariance in the original objective unit. Because a covariance that spans both objectives and constraints is refused by the manager, a model with `joint_covariance=True` should use separate managers for objectives and constraints or limit the manager to one target kind, such as `targets=["f"]`.
`sl.acquisition.BatchExpectedImprovement` requires `joint_covariance=True` with `Kriging` to use candidate correlations; with the default `covariance=None` it treats candidates as independent.

**`sl.surrogate.Quadratic()`**: A dependency-free second-order polynomial response surface fitted by ordinary least squares (`numpy.linalg.lstsq`) (NumPy/SciPy only) {cite}`sacks1989dace`.
Its basis is the constant, every linear term, every squared term, and every pairwise cross term, `1 + d + d(d + 1) / 2` coefficients in `d` features, ordered `[1, x_0, ..., x_{d-1}, x_0^2, x_0 x_1, ..., x_{d-1}^2]`.
Underdetermined and rank-deficient training sets return the minimum-norm least-squares solution instead of failing.
`predict` returns `value` of shape `(n_test, n_obj)` and `std=None`, and the model declares `provides_uncertainty = False`.

### Choosing between `Kriging` and `SklearnGPR`

Choose `sl.surrogate.Kriging` when you cannot depend on scikit-learn, when you need the single-objective candidate-joint posterior covariance for `BatchExpectedImprovement`, or when you want to fix length scales explicitly. Choose `sl.surrogate.SklearnGPR` when you need other kernels from scikit-learn, optimizer restarts, or its broader hyperparameter options; for several hundred rows with a fixed kernel, `SklearnGPR(kernel=..., optimizer=None)` is also the faster choice. `SklearnGPR()` uses a fixed default kernel unless you pass a trainable kernel or an optimizer, so it does not learn length scales by default; `Kriging()` learns ARD length scales by default. Both standardize objectives by default.


```python
import numpy as np
import saealib as sl

train_x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
train_y = np.array([0.0, 1.0, 1.0, 2.0])
test_x = np.array([[0.5, 0.5]])

kriging = sl.surrogate.Kriging(length_scale=1.0, nugget=1e-10)
kriging.fit(train_x, train_y)
prediction = kriging.predict(test_x)
assert prediction.value.shape == (1, 1)
assert prediction.std is not None
assert prediction.quantities["objective"].covariance is None

joint_kriging = sl.surrogate.Kriging(
    length_scale=1.0, nugget=1e-10, joint_covariance=True
)
joint_kriging.fit(train_x, train_y)
joint_prediction = joint_kriging.predict(test_x)
assert joint_prediction.quantities["objective"].covariance.shape == (1, 1)

quadratic = sl.surrogate.Quadratic()
quadratic.fit(train_x, train_y)
quadratic_prediction = quadratic.predict(test_x)
assert quadratic_prediction.value.shape == (1, 1)
assert quadratic_prediction.std is None
```

Both models can be passed through a targeted manager to a surrogate-assisted strategy.

```python
import numpy as np
import saealib as sl

problem = sl.Problem(
    lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-5.0, -5.0],
    ub=[5.0, 5.0],
)
manager = sl.surrogate.manager.Single(
    sl.surrogate.Kriging(length_scale=1.0, nugget=1e-10),
    targets=["f"],
    rows=sl.surrogate.rows.AllRows(),
    fit_scope="shared",
)
optimizer = sl.Optimizer(
    problem,
    strategy=sl.strategy.IndividualBased(0.5, surrogate_manager=manager),
    initializer=sl.initializer.LHS(8, 8),
    termination=sl.max_fe(16),
)
```

**`sl.surrogate.PerObjective(surrogates)`**: A `sl.surrogate.RegressionSurrogate` subclass, a composite class that assigns a different surrogate per objective.
Raises `ValueError` at `fit` time if `train_y`'s column count doesn't match `len(surrogates)`.
`check_fit(data)` checks that column count, then asks each child about its single corresponding column and `n_features`. It returns the first refusal, or `None` when no child refuses and any child returns `None`.
`provides_uncertainty` is a composite judgment, returning `True` only if every constituent surrogate is `True`.

### External library adapters

Regression surrogates via a scikit-learn-compatible API carry a `Sklearn` prefix.

| Class | Model |
|---|---|
| `sl.surrogate.SklearnGPR` | Gaussian Process {cite}`sacks1989dace,rasmussen2006gpml`; provides `provides_uncertainty=True` |
| `sl.surrogate.SklearnRFR` | Random Forest regression |
| `sl.surrogate.SklearnSVM` | SVM |
| `sl.surrogate.SklearnNN` | MLP |
| `sl.surrogate.SklearnXGB` | XGBoost (the `xgboost` extra) |
| `sl.surrogate.SklearnLGBM` | LightGBM (the `lightgbm` extra) |
| `sl.surrogate.Torch` | PyTorch-based models (the `torch` extra) |

`sl.surrogate.SklearnGPR` computes standard deviation from the GP kernel via `return_std=True`, and returns `provides_uncertainty=True`.
When `kernel` is omitted it uses the fixed kernel `ConstantKernel(1.0, "fixed") * RBF(1.0, "fixed")` so few scaled rows do not collapse the fit; pass a `kernel` with free bounds to train it, or `kernel=None` for scikit-learn's own default.
`sl.surrogate.Kriging` also returns `provides_uncertainty=True` through its posterior standard deviation.

The following classes are classification surrogates aimed at feasibility prediction.

| Class | Model |
|---|---|
| `sl.surrogate.SklearnClassificationSurrogate` | Classification models compatible with scikit-learn in general |
| `sl.surrogate.SklearnRFCClassification` | Random Forest classification |
| `sl.surrogate.SklearnSVCClassification` | SVM classification |

See [sl.surrogate.training_set.TrainingSet](training_set.md)'s `sl.surrogate.training_set.FeasibilityClassification` for how training data is extracted for these classification surrogates.
For pairwise comparison, use the dedicated `sl.surrogate.ComparisonSurrogate`-family implementations rather than these classification surrogates, paired with [sl.surrogate.manager.SurrogateManager](surrogate_manager.md)'s `sl.surrogate.manager.Pairwise` and `sl.surrogate.training_set.PairwiseComparison`.

See [Installation](../../getting_started/installation.md) for how to install each extra.

```{note}
Adapters for BoTorch/SMT surrogates, beyond scikit-learn/XGBoost/LightGBM/PyTorch, are not currently implemented in `saealib`.
`pyproject.toml` has no corresponding extra either.
pymoo has adapters, but at the [Problem](../problem_and_ranking/problem.md)/[sl.crossover.Crossover](../search_algorithms/crossover.md)/[sl.mutation.Mutation](../search_algorithms/mutation.md)/[sl.algorithm.Algorithm](../search_algorithms/algorithm.md) level, not as a `sl.surrogate.Surrogate` — pymoo doesn't provide surrogate models.
```

## Extension hooks

If you just want to add post-fit processing, you can add it to an existing `sl.surrogate.Surrogate` instance with `with_post_fit(fn)` instead of creating a new subclass.
`with_post_fit` doesn't modify the original instance — it returns a copy with `fn` added.

```python
import saealib as sl


def log_fit(train_x, train_y, ctx=None):
    print(f"fit on {len(train_x)} samples")


base = sl.surrogate.RBF(kernel=sl.surrogate.rbf_kernel.Gaussian())
logged = base.with_post_fit(log_fit)
```

`fn`'s signature is `fn(train_x, train_y, progress) -> None`; the manager passes its `self.progress` as the third argument.
`sl.surrogate.PostFitSurrogate` wraps another surrogate and returns the wrapped model's answer from `check_fit`.

## Implementing a custom Surrogate

If you need a custom predictive model, subclass `sl.surrogate.Surrogate` and implement `fit()`/`predict()`.
Choose `sl.surrogate.RegressionSurrogate` for regression, or `sl.surrogate.ComparisonSurrogate` (implementing `predict_proba()`) for comparison, as the class to subclass.

When a manager that uses `targets` saves fitted state (`fit_scope.one_fit=True`), represent that state with ordinary instance attributes. A model that keeps fitted state in a `__slots__` attribute is refused with its class name and attribute name; this also checks inherited slots and child models. Candidate-by-candidate learning does not save state.

The following example is a simple regression surrogate that returns the nearest training point's objective value directly as the prediction.

```python
import numpy as np
import saealib as sl


class NearestNeighborSurrogate(sl.surrogate.RegressionSurrogate):
    """A simple surrogate that returns the nearest point's objective value directly as the prediction."""

    def fit(self, train_x, train_y):
        self.train_x = np.asarray(train_x, dtype=float)
        self.train_y = np.asarray(train_y, dtype=float)

    def predict(self, test_x):
        test_x = np.atleast_2d(test_x)
        dists = np.linalg.norm(self.train_x[None, :, :] - test_x[:, None, :], axis=2)
        nearest = dists.argmin(axis=1)
        value = self.train_y[nearest]
        return sl.SurrogatePrediction.objective(value)
```

## Uncertainty support table

To use an uncertainty-based [sl.acquisition.AcquisitionFunction](acquisition_functions.md), `sl.surrogate.Surrogate` needs to return `std`.

| Class | `provides_uncertainty` |
|---|---|
| `sl.surrogate.SklearnGPR` / `sl.surrogate.Kriging` | `True` |
| `sl.surrogate.RBF` / `sl.surrogate.Quadratic` / `sl.surrogate.SklearnRFR` / `sl.surrogate.SklearnSVM` / `sl.surrogate.SklearnNN` / `sl.surrogate.SklearnXGB` / `sl.surrogate.SklearnLGBM` / `sl.surrogate.Torch` | `False` |
| `sl.surrogate.PerObjective` | `True` only if every constituent surrogate is `True` |

`Optimizer.validate()` checks uncertainty support per {term}`prediction quantity <predicted quantity>`. If an acquisition requires uncertainty and its matching surrogate does not provide it, validation reports an ERROR diagnostic.

## Related components

- [sl.surrogate.manager.SurrogateManager](surrogate_manager.md): Coordinates `sl.surrogate.Surrogate`'s fit/predict
- [sl.surrogate.training_set.TrainingSet](training_set.md): How training data passed to `sl.surrogate.Surrogate` is extracted
- [sl.acquisition.AcquisitionFunction](acquisition_functions.md): Converts `predict()`'s result into a score
- [Surrogate accuracy evaluation and dynamic switching](surrogate_switching.md): Evaluating a surrogate's generalization performance
- [Installation](../../getting_started/installation.md): How to install each extra

## References

- {py:class}`sl.surrogate.Surrogate`
- {py:class}`sl.surrogate.RegressionSurrogate`
- {py:class}`sl.surrogate.ComparisonSurrogate`
- {py:class}`saealib.SurrogatePrediction`
- {py:class}`saealib.surrogate.RBF`
- {py:class}`saealib.surrogate.Kriging`
- {py:class}`saealib.surrogate.Quadratic`
- {py:class}`sl.surrogate.rbf_kernel.RBFKernel`
- {py:class}`saealib.surrogate.rbf_kernel.Gaussian`
- {py:class}`saealib.surrogate.rbf_kernel.ThinPlateSpline`
- {py:class}`saealib.surrogate.rbf_kernel.Linear`
- {py:class}`saealib.surrogate.rbf_kernel.Cubic`
- {py:class}`saealib.surrogate.rbf_kernel.Multiquadric`
- {py:class}`saealib.surrogate.rbf_kernel.Matern`
- {py:class}`saealib.surrogate.PerObjective`
- {py:class}`saealib.surrogate.SklearnGPR`
- {py:class}`saealib.surrogate.SklearnRFR`
- {py:class}`saealib.surrogate.SklearnSVM`
- {py:class}`saealib.surrogate.SklearnNN`
- {py:class}`saealib.surrogate.SklearnXGB`
- {py:class}`saealib.surrogate.SklearnLGBM`
- {py:class}`saealib.surrogate.Torch`
- {py:class}`sl.surrogate.SklearnClassificationSurrogate`
- {py:class}`saealib.surrogate.SklearnRFCClassification`
- {py:class}`saealib.surrogate.SklearnSVCClassification`
