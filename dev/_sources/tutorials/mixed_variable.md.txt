---
primary_layer: layer1
related_layers: [layer2]
page_type: tutorial
---

# Mixed-Variable Optimization

Solve problems that include not only continuous variables but also integer and categorical variables, using `saealib`.

With `minimize()`, you can specify strings or instances for the algorithm, surrogate model, and evaluation strategy.
The examples on this page add only problem-specific settings and use defaults for everything else.

:::{admonition} What you'll be able to do
:class: tip

By the end of this page, you'll be able to define continuous, integer, and categorical variables in a `Problem` and run type-aware search.
:::

For ordinary continuous variables, use the [high-level API](highlevel_api.md); to add custom variables or operators, see [Custom components](custom_components.md).
This page defines variable types in a `Problem` and runs search with type-aware built-in operators.

## Set up the problem

Assume an objective function where each design variable is one of three types: continuous, integer, or categorical.

```python
def func(x):
    # x[0]: continuous, x[1]: integer, x[2]: categorical index
    return x[0] ** 2 + (int(x[1]) - 3) ** 2 + (0.0 if int(x[2]) == 1 else 5.0)
```

`x[2]` represents one of three categories (`0`, `1`, `2`), and no penalty is applied only when `1` is chosen.
When a problem contains continuous and integer variables without categorical ones, `x` is a floating-point array; cast integer entries with `int(x[i])` when an integer is needed. When every variable is an `IntegerVariable`, `x` passed to the objective and constraints is an integer array. Initial rows that already carry `f`, stored rows, and values passed directly to `Problem.evaluate`/`Problem.evaluate_constraints` must be integral (fractional values are refused rather than rounded), while candidates returned by `ask()` and unevaluated initial rows are rounded to integers before evaluation; payload rows returned by an `EvaluationAdapter` are passed through unchanged. `GradientRepair` works on continuous and mixed continuous-plus-integer problems because finite differences can perturb the floating-point array; it refuses an integer-only problem before a run and on direct repair calls.

## Define variables

Each dimension's type is specified with a subclass of `Variable`, passed to `Problem`'s `variables` argument.

| Class | Meaning |
|--------|------|
| `ContinuousVariable(lb, ub)` | Continuous value. A regular `Problem` with `lb`/`ub` omitted is treated as this type |
| `IntegerVariable(lb, ub)` | Integer value |
| `CategoricalVariable(categories)` | Selects one from a list of categories |

```python
import numpy as np
from saealib import Problem, ContinuousVariable, IntegerVariable, CategoricalVariable

variables = [
    ContinuousVariable(-5.0, 5.0),
    IntegerVariable(0, 10),
    CategoricalVariable([0, 1, 2]),
]

problem = Problem(
    func=func,
    dim=3,
    n_obj=1,
    direction=np.array([-1.0]),
    variables=variables,
)
```

Passing `variables` automatically derives `Problem.lb`/`Problem.ub` from each element's `lb`/`ub`, so you don't specify the `lb`/`ub` arguments.

## Run minimize

```python
from saealib import minimize

result = minimize(problem, max_fe=500, seed=0)
print(result.x, result.f)
```

`GA` comes with dedicated crossover and mutation operators for each variable type by default (`CrossoverIntegerSBX`/`MutationIntegerUniform` for integers, `CrossoverCategorical`/`MutationCategorical` for categorical variables), so passing `variables` alone gives you type-aware search.
At construction, `GA` copies `crossover.prob` and `mutation.prob_var` into the default integer and categorical operators when the bundled operators accept them; otherwise those defaults use `prob=1.0` and `prob_var=None`. It does not copy `mutation.prob`. Later assignments and `SetParameter` calls leave the copied attributes unchanged.

For each parent pair, `GA` uses the current `crossover.prob` to make one crossover decision for all variable types. Changing `prob` on a built-in integer or categorical crossover has no effect on that decision. To set mutation rates by type, pass `integer_mutation` or `categorical_mutation`. To change the per-variable probability for integer crossover, set `prob_var` on `integer_crossover`.

`PSO` is a velocity-based update scheme and cannot correctly handle integer and categorical variables.

For mixed-variable problems, stick with `algorithm='GA'` (the default).

## Customize operators

The operators for integer and categorical variables can also be specified individually via `GA`'s keyword arguments.

```python
from saealib import (
    GA,
    CrossoverBLXAlpha,
    MutationUniform,
    SequentialSelection,
    TruncationSelection,
    CrossoverIntegerSBX,
    CrossoverCategorical,
    MutationIntegerUniform,
    MutationCategorical,
)

ga = GA(
    crossover=CrossoverBLXAlpha(0.7, 0.4),
    mutation=MutationUniform(prob_var=0.3),
    parent_selection=SequentialSelection(),
    survivor_selection=TruncationSelection(),
    integer_crossover=CrossoverIntegerSBX(0.7, eta=15.0),
    integer_mutation=MutationIntegerUniform(prob_var=0.3),
    categorical_crossover=CrossoverCategorical(0.7),
    categorical_mutation=MutationCategorical(prob_var=0.3),
)

result = minimize(problem, algorithm=ga, max_fe=500, seed=0)
```

See [Algorithm](../concepts/search_algorithms/algorithm.md) for details on each operator.

## Related concepts and reference

- {py:class}`saealib.Problem`
- {py:class}`saealib.ContinuousVariable` / {py:class}`saealib.IntegerVariable` / {py:class}`saealib.CategoricalVariable`
- {py:class}`saealib.GA`
- {py:func}`saealib.minimize`
