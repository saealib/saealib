---
primary_layer: layer2
related_layers: []
page_type: concept
---

# ES (Evolution Strategy)

Evolution strategies search by recombining a family of parents, applying Gaussian mutation scaled by a step size, and selecting survivors.
`sl.algorithm.ES` assembles the common variants from swappable parts, and `sl.algorithm.CMAES` specializes it with weighted recombination, cumulative step-size adaptation, and covariance adaptation.

## Overview

An {term}`evolution strategy` keeps `mu` parent rows and generates `lam` offspring per generation.
Each offspring starts from a recombined parent family of `rho` rows and is perturbed by a Gaussian sample scaled by a {term}`step size`.
A covariance component can transform the Gaussian sample before it is added, and survivor selection keeps `mu` rows for the next generation.

The family covers seven configurations: `(1+1)` ES with the one-fifth success rule, `(mu, lambda)` comma-selection ES, `(mu + lambda)` plus-selection ES, `(mu/rho, lambda)` ES with multi-parent recombination, CSA-ES, sep-CMA-ES, and CMA-ES.
The recombination, log-normal self-adaptation, and one-fifth rules follow Beyer and Schwefel {cite}`beyer2002essurvey`.
CMA-ES uses the cumulative step-size and covariance adaptation of Hansen and Ostermeier {cite}`hansen2001cmaes` and the tutorial formulation of Hansen {cite}`hansen2016cmaes`.
Both `sl.algorithm.ES` and `sl.algorithm.CMAES` optimise a single objective; a multi-objective problem is refused before the run.

## Pseudocode

```{prf:algorithm} ES
:label: alg-es

**Inputs** objective function, parent count $\mu$, offspring count $\lambda$, recombination mixing number $\rho$, initial step size
**Output** the population of the final generation

1. Initialize and evaluate parent rows with the initializer; the optional `step_size` column may be missing or contain NaN and is filled at the first generation from `initial_step` or $0.3$ times the mean bound width. The run needs at least $\rho$ evaluated parent rows, and at least $\mu$ rows when a full parent set is expected
2. Generate $\lambda$ offspring: for each offspring, choose a family of $\rho$ parents, recombine coordinates and step sizes, propose child step sizes, and add Gaussian mutation transformed by the covariance component
3. Evaluate the offspring with the configured evaluation strategy
4. Build the selection pool with parents first and offspring after them; comma selection ranks offspring only, while plus selection ranks the combined pool
5. Select $\mu$ survivors with the active comparator, preserving their row identities and step-size columns
6. Update the step-size component from selected steps or the success rate, and update the covariance component from selected normalized steps; write global step sizes onto the survivors
7. Repeat from step 2 until termination
```

## Flowchart

```{mermaid}
flowchart TD
    INIT["Initializer<br/>Sample and evaluate parent rows; step sizes are<br/>resolved at first ask when missing<br/>(L1)"] --> GEN
    subgraph GEN["One generation (Runtime.step)"]
        direction TB
        ASK["ES.ask()<br/>Rank parents, form rho-parent families,<br/>recombine and sample Gaussian children<br/>(L2)"] --> EVAL["Evaluation<br/>Direct or surrogate-assisted strategy<br/>(L3)"]
        EVAL --> TELL["ES.tell()<br/>Build pool and select mu survivors<br/>(L4-L5)"]
        TELL --> ADAPT["step_size.learn() and covariance.learn()<br/>update adaptation state<br/>(L6)"]
    end
    GEN --> TERM{"Termination condition<br/>reached?"}
    TERM -- "Not yet (L7)" --> GEN
    TERM -- "Reached" --> RESULT(["Population of the final generation"])
```

## Configuration in saealib

| Role | saealib implementation | Corresponding step |
|---|---|---|
| Search algorithm | `sl.algorithm.ES` for the general family and `sl.algorithm.CMAES` for the CMA-ES specialization | L2, L4-L6 |
| Recombination | `sl.algorithm.es.IntermediateRecombination`, `sl.algorithm.es.WeightedRecombination`, `sl.algorithm.es.DominantRecombination` | L2 |
| Step size | `sl.algorithm.es.SelfAdaptationStepSize`, `sl.algorithm.es.OneFifthStepSize`, `sl.algorithm.es.CSAStepSize` | L2, L6 |
| Covariance component | `None` for isotropic sampling, or `sl.algorithm.es.DiagonalCovariance` / `sl.algorithm.es.FullCovariance` | L2, L6 |
| Survivor selection | `sl.survivor_selection.OffspringTruncation` for comma selection and `sl.survivor_selection.Truncation` for plus selection | L4-L5 |
| Evaluation strategy | `sl.strategy.Direct` for true evaluation of every offspring, or a surrogate-assisted strategy that delivers rows to `tell()`; `sl.strategy.SteadyState` is not compatible because its refill requests concurrent asks | L3 |
| Comparator | The active comparator ranks parents, offspring, and survivors; constraints and maximization follow its rules | L5-L6 |

The following example runs all seven variants with a fixed seed and a small evaluation budget.
It uses `sl.strategy.Direct` so that every generated offspring is evaluated with the true objective.

```python
import numpy as np
import saealib as sl

problem = sl.Problem(
    lambda x: float(np.sum((np.asarray(x) - 0.4) ** 2)),
    dim=3,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-2.0] * 3,
    ub=[2.0] * 3,
)

results = {}


def run_variant(label, algorithm, max_fe=120):
    optimizer = sl.Optimizer(
        problem,
        strategy=sl.strategy.Direct(algorithm=algorithm),
        initializer=sl.initializer.LHS(10, 6),
        termination=sl.max_fe(max_fe),
    )
    with optimizer.create_runtime(seed=11) as runtime:
        runtime.run()
        result = runtime.result()
        placed = runtime.optimizer.strategy.algorithm
    results[label] = result
    extra = ""
    if isinstance(placed, sl.algorithm.CMAES):
        extra = (
            f" lam={placed.lam} mu={placed.mu}"
            f" covariance={type(placed.covariance).__name__}"
        )
    print(
        f"{label:20s} fe={result.fe:3d} "
        f"f={float(np.ravel(result.f)[0]):.6f}{extra}"
    )


run_variant(
    "(1+1) one-fifth",
    sl.algorithm.ES(
        1,
        1,
        survivor_selection=sl.survivor_selection.Truncation(),
        step_size=sl.algorithm.es.OneFifthStepSize(),
    ),
    80,
)
run_variant(
    "(3,9) comma",
    sl.algorithm.ES(
        3,
        9,
        survivor_selection=sl.survivor_selection.OffspringTruncation(),
        recombination=sl.algorithm.es.IntermediateRecombination(),
        step_size=sl.algorithm.es.SelfAdaptationStepSize(),
    ),
)
run_variant(
    "(3+9) plus",
    sl.algorithm.ES(
        3,
        9,
        survivor_selection=sl.survivor_selection.Truncation(),
        recombination=sl.algorithm.es.DominantRecombination(),
        step_size=sl.algorithm.es.SelfAdaptationStepSize(),
    ),
)
run_variant(
    "(4/2,10)",
    sl.algorithm.ES(
        4,
        10,
        rho=2,
        recombination=sl.algorithm.es.IntermediateRecombination(),
    ),
)
run_variant(
    "(4/4,10) CSA",
    sl.algorithm.ES(
        4,
        10,
        rho=4,
        recombination=sl.algorithm.es.WeightedRecombination(),
        step_size=sl.algorithm.es.CSAStepSize(),
    ),
)
run_variant(
    "sep-CMA-ES",
    sl.algorithm.CMAES(
        lam=10,
        covariance=sl.algorithm.es.DiagonalCovariance(),
    ),
)
run_variant(
    "CMA-ES",
    sl.algorithm.CMAES(
        covariance=sl.algorithm.es.FullCovariance(),
    ),
)
```

## Differences from the source

- **Randomness and parent population.** saealib implements the algorithm as an ask/tell component over an evaluated parent population; the initial center is derived from the parent rows, not from an explicit single `x0` vector. The default `initial_step` is `0.3` times the mean bound width, while pycma is configured with an explicit initial standard deviation.
- **Variable scaling.** The default `initial_step` is one scalar derived from the mean bound width and the initial covariance is the identity. Hansen's tutorial notes that variable intervals of different widths can be reflected in the initial diagonal covariance, and that intervals differing by several orders of magnitude call for scaling the variables first. When bounds span widely different orders of magnitude, scale or transform the variables or pass a suitable `initial_step` and covariance adaptation instead of relying on the scalar default.
- **Bounds and variable types.** `sl.algorithm.ES` and `sl.algorithm.CMAES` do not apply a covariance-space bound transformation. Candidates are repaired and projected by the `Optimizer` at the ask exit; integer variables are rounded there, and categorical problems are refused. pycma's default `BoundTransform` therefore differs from the saealib projection path. Avoid `sl.repair.BoundReinit` with ES or CMA-ES near bounds or corners: random reinitialization of out-of-bounds points creates large moves that inflate the learned step size; clipping and `sl.repair.BoundReflect` do not.
- **Covariance adaptation.** The covariance update is passive: active CMA negative weights are not implemented. pycma enables active covariance adaptation by default, so passive alignment requires disabling it. With `CSAStepSize`, covariance learning applies Hansen's `h_sigma` stall gate to the covariance path and the `delta(h_sigma) = (1 - h_sigma) c_c (2 - c_c)` compensation to the covariance decay in both `DiagonalCovariance` and `FullCovariance`; other step-size components have no cumulative evolution path and leave the gate open. Restarts, IPOP/BIPOP, `(1+1)`-CMA-ES, MO-CMA-ES, and FEP are not part of this family.
- **Cumulative step-size constants.** `sl.algorithm.es.CSAStepSize` follows the Hansen tutorial formulation: `c = (mu_eff + 2) / (dim + mu_eff + 5)`, damping `1 + 2 * max(0, sqrt((mu_eff - 1) / (dim + 1)) - 1) + c`, and the expected-normal-norm approximation `sqrt(dim) * (1 - 1 / (4 * dim) + 1 / (21 * dim**2))`. pycma 4.4.4 uses a different `cs` denominator and the exact gamma-based norm, so one-step step-size values can differ slightly even when the mean and covariance path agree.
- **Separable diagonal covariance.** `sl.algorithm.es.DiagonalCovariance` applies the diagonal restriction of the same CMA-ES path, rank-one, and rank-mu update used by `FullCovariance`. It uses the full-CMA learning rates instead of dimension-scaled sep-CMA-ES rates, so in higher dimensions it can converge more slowly than a dedicated sep-CMA-ES. It does not use the separate constants or diagonal scale representation of pycma 4.4.4's `CMA_diagonal=True` mode, and it makes no exact parity claim for separately tuned sep-CMA-ES constants. Its `root()` and `inverse()` return dense diagonal matrices, so the sampling transform is still dense; a vector diagonal fast path is not part of this implementation.
- **Rank weights.** `sl.algorithm.CMAES` uses normalized Hansen rank weights `log((lam + 1) / 2) - log(i)` for its default `WeightedRecombination`. The standalone `sl.algorithm.es.WeightedRecombination` default remains the count-based `log(count + 0.5) - log(i)`, and explicit `weights=` always take precedence.
- **Evaluation and selection.** Generations are evaluated through the configured strategy and ranked with the active comparator, so constrained and maximization problems use saealib's normal comparator semantics rather than a separate ES-specific comparison rule. Offspring rows returned by the feedback builder may be truly evaluated, predicted, or filled by `feedback.ComparatorWorstFallback()`, and all of them count toward the `min(mu, lam)` rows required by `tell()`. Selected predicted or fallback rows participate in ranking and adaptation like evaluated rows; the archive keeps their `objective_source`. With plus selection and `lam < mu`, the minimum is `lam` because parent rows compete in the selection pool.
- **Adaptation state on components.** Step-size and covariance components mark themselves started whenever `start()` runs, for built-in components, custom subclasses, and components initialized inside a `Transition`, so the next `ask()` does not start them again or overwrite transferred state and custom subclasses do not need to override `is_started`. Copies and pickles therefore keep learned `sigma`, evolution paths, and covariance. Replacing `covariance` without a `Transition` starts the new component at the identity covariance while the learned global `sigma` stays. Replacing `step_size` inside an already-running algorithm without a `Transition` starts the incoming component from the current global step size found on the population rows, or from `initial_step` when none is available. Replacing the whole `ES` or `CMAES` algorithm with an explicit `initial_step` applies that value to `CMAES` and to step-size components that keep the step size themselves (`CSAStepSize`, `OneFifthStepSize`) instead of the previous population rows; `SelfAdaptationStepSize` continues from the step sizes stored on the population rows and does not use `initial_step`. When `initial_step` is `None`, the replacement continues from the current population rows when present and otherwise uses `0.3` times the mean bound width. Changing `initial_step` during a run does not change an already-started step size. A `Transition` that transfers custom step-size or covariance state should call `start()` on the incoming component so that it is marked started; assigning the transferred state without calling `start()` leaves the component unstarted and lets the next `ask()` overwrite it. Use a `Transition` for custom or non-default state that must be transferred explicitly.
- **External population changes.** `ES` and `CMAES` implement a no-op `on_population_change(population, removed, added)` hook: learned step sizes, paths, and covariance are left intact when rows are injected or migrated, without rebuilding adaptation state from the changed population, and injected rows without a `step_size` column use `initial_step` at the next ask.

## Parameters and variants

### Built-in variants

| Variant | Configuration | Notes |
|---|---|---|
| `(1+1)` one-fifth | `ES(1, 1, survivor_selection=Truncation(), step_size=OneFifthStepSize())` | Plus selection is required because the default comma selection refuses `mu >= lam`; the success window is `dim` generations with factor `0.85` and target success rate `1/5` |
| `(mu, lambda)` comma | `ES(mu=3, lam=9)` | Defaults to `OffspringTruncation`, `IntermediateRecombination`, and `SelfAdaptationStepSize(per_variable=False)` |
| `(mu + lambda)` plus | `ES(mu=3, lam=9, survivor_selection=Truncation(), recombination=DominantRecombination())` | Ranks parents and offspring together |
| `(mu/rho, lambda)` | `ES(mu=4, lam=10, rho=2, recombination=IntermediateRecombination())` | Each offspring recombines `rho` distinct parent rows |
| CSA-ES | `ES(mu=4, lam=10, rho=4, recombination=WeightedRecombination(), step_size=CSAStepSize())` | Cumulative step-size adaptation requires `rho == mu` |
| sep-CMA-ES | `CMAES(lam=10, covariance=DiagonalCovariance())` | Diagonal covariance adaptation on a `CMAES` specialization |
| CMA-ES | `CMAES(covariance=FullCovariance())` or `CMAES()` | Full covariance adaptation with CMA-ES defaults |

### ES and CMA-ES defaults

`sl.algorithm.ES(mu, lam, rho=1, *, survivor_selection=None, recombination=None, step_size=None, covariance=None, initial_step=None)` accepts positive integer `mu`, `lam`, and `rho`.
When omitted, `survivor_selection` is `OffspringTruncation()`, `recombination` is `IntermediateRecombination()`, `step_size` is `SelfAdaptationStepSize()`, and `covariance` is `None`, which uses identity sampling.
`initial_step` must be a positive finite number; when omitted, it is `0.3` times the mean of `ub - lb` over decision variables.
`mu` and `lam` are runtime parameters. Changing them validates the same combination rules as construction, and changing `mu` is refused while `rho == mu`. A valid change refreshes dependent step-size and covariance constants from the new effective parent count while retaining learned step sizes, paths, and covariance; incompatible parameter values and component replacements are refused atomically and leave the published configuration and state usable.

`sl.algorithm.CMAES(lam=None, *, mu=None, survivor_selection=None, recombination=None, step_size=None, covariance=None, initial_step=None)` is a thin specialization of `ES`.
When `lam` is omitted, the run derives `lam = 4 + floor(3 * ln(dim))`, `mu = floor(lam / 2)`, and `rho = mu` from the problem dimension when it first asks or tells.
The template keeps `lam=None` and serializes it that way; the running copy holds the resolved integers. Explicit `mu` requires `lam`. `rho` is always `mu` and is not accepted as a constructor argument.
With an explicit `lam`, `mu` defaults to `floor(lam / 2)` (so `lam` must be at least `2` when `mu` is omitted), and `rho` is always `mu`.
Its defaults are `WeightedRecombination()`, `CSAStepSize()`, `OffspringTruncation()`, and `FullCovariance()`.
Because `CMAES` requires a covariance component and always uses `rho == mu`, `mu` cannot change during a run and must be set through `lam` or `mu` before the run. `lam` can change while it remains at least `2 * mu`, so all passive selected rank weights stay strictly positive. Runtime size or recombination-weight changes refresh the step-size and covariance constants from the new effective parent count while retaining the learned step size, paths, and covariance. The constructor settings and runtime changes to sizes and components round-trip through registry specs and presets.

### Recombination, step size, and covariance parts

- `IntermediateRecombination()` returns the centroid of the parent family.
- `WeightedRecombination(weights=None)` uses explicit normalized weights of length `rho`, or default weights `log(count + 0.5) - log(i)` for `count` parents; `CMAES` supplies its own `lam`-based default.
- `DominantRecombination()` copies each coordinate from a uniformly chosen parent.
- `SelfAdaptationStepSize(per_variable=False)` multiplies each child's step size by `exp(tau * N(0, 1))` with `tau = 1 / sqrt(dim)` for one scalar step per individual. With `per_variable=True`, each coordinate uses `exp(tau_0 * N_0(0, 1) + tau * N_i(0, 1))` with `tau_0 = 1 / sqrt(2 * dim)` and `tau = 1 / sqrt(2 * sqrt(dim))`.
- `OneFifthStepSize()` keeps one global step size, observes successes over a period of `dim` generations, and multiplies or divides the step size by `0.85` when the observed success rate is below or above `1/5`. Beyer and Schwefel consider this period reasonable for dimensions at least 30.
- `CSAStepSize()` keeps a global step size and an evolution path; it updates the path with `sqrt(c * (2 - c) * mu_eff)` and scales the step size by `exp((c / damping) * (||path|| / chi - 1))`. It exposes the stall coefficient `h_sigma` used by covariance components.
- `DiagonalCovariance()` adapts one variance per coordinate and supplies dense diagonal square-root and inverse transforms; its `learn` accepts the current `mu_eff` to refresh constants and the `h_sigma` stall coefficient for the path gate and decay compensation.
- `FullCovariance()` adapts the full symmetric covariance matrix, symmetrizes each update, floors eigenvalues at `1e-20`, and supplies symmetric square-root and inverse square-root transforms; it accepts the same `mu_eff` refresh and `h_sigma` gate.
- Custom `Recombination` subclasses used with `CSAStepSize` or a covariance component must implement `weights_for(count)` so it matches the mixing performed by `combine()`. The algorithm derives `mu_eff` and covariance rank-mu weights from `weights_for()`.

### Validation and limits

- `OffspringTruncation` implements comma selection and requires `mu < lam`; `Truncation` gives plus selection.
- `rho` must not exceed `mu`.
- `CSAStepSize` requires `rho == mu`; `OneFifthStepSize` requires `mu == 1` and `lam == 1`.
- A covariance component requires `rho == mu` and cannot be combined with `DominantRecombination`: both conditions assume every offspring starts from one common centre, while dominant recombination draws each coordinate from a random parent independently per offspring. These combinations are refused at construction with `ConfigurationError`. During a runtime parameter change or replacement, rejection raises `ReplacementRejectedError` under `on_rejection="stop"` and emits a `RuntimeWarning` under the default `on_rejection="continue"`, leaving the published configuration and adaptation state usable.
- `CMAES` requires a covariance component: `covariance=None` selects `FullCovariance()` at construction, and assigning or replacing the covariance with `None` is refused. Use `sl.algorithm.ES` with `covariance=None` for isotropic sampling without covariance.
- `CSAStepSize` and `DominantRecombination` cannot be combined: CSA assumes every offspring starts from one common centre, while dominant recombination draws each coordinate from a random parent independently per offspring.
- Explicit `WeightedRecombination.weights` must have length `rho`; weights must be finite, non-negative numbers (not booleans), normalized without overflow, and passive CMA-ES default rank weights must be strictly positive for every selected rank.
- A live replacement whose required `rho` exceeds the current population row count is refused before publication, leaving the published algorithm and adaptation state usable.
- `tell()` requires at least `min(mu, lam)` offspring rows, whether evaluated, predicted, or fallback-filled. A smaller partial generation raises `ValidationError` with the count and remedies; comma selection also requires enough offspring rows to select `mu` survivors. For plus selection with `lam < mu`, the minimum is `lam`.
- Multi-objective problems (`n_obj != 1`) are refused before a run: ES and CMA-ES optimise a single objective.
- Categorical problems are refused before a run; integer variables are allowed and rounded at the ask exit.
- The algorithm asks for `lam` candidates and ignores the strategy's `n_offspring`, because `lam` is the ES offspring count. `SteadyState` is not compatible because it requests concurrent asks.
- CMA-ES and the covariance variants do not implement active covariance, restarts, multi-region variants, or checkpoint save/resume.

### Complexity

For dimension $d$ and offspring count $\lambda$: choosing parent families costs $O(\lambda)$ when $\rho = 1$ or $\rho = \mu$, and $O(\lambda \mu \log \mu)$ from sorting random draws otherwise.
Recombination itself costs $O(\lambda \rho d)$.
Without covariance, sampling costs $O(\lambda d)$; with either covariance component, `root()` and `inverse()` supply dense $d \times d$ transforms, so sampling and transform construction cost $O(\lambda d^2)$ and $O(d^2)$ memory even for `DiagonalCovariance`.
Selection costs depend on the active comparator and the `mu + lambda` or `lambda` pool size.
`DiagonalCovariance` updates its variances in $O(\mu d)$ arithmetic, then builds dense diagonal transforms in $O(d^2)$; `FullCovariance` spends $O(\mu d^2)$ for the rank-mu update and $O(d^3)$ for the eigendecomposition.

## Related

- [References](../references.md): Full bibliographic details for the ES and CMA-ES sources
- [sl.algorithm.Algorithm](../concepts/search_algorithms/algorithm.md): The ask/tell contract implemented by `sl.algorithm.ES` and `sl.algorithm.CMAES`
- [sl.survivor_selection.SurvivorSelection](../concepts/search_algorithms/survivor_selection.md): Comma selection with `sl.survivor_selection.OffspringTruncation` and plus selection with `sl.survivor_selection.Truncation`
- [sl.strategy.OptimizationStrategy](../concepts/execution_and_evaluation/strategies.md): Evaluation strategies that decide which offspring receive true evaluation
- [sl.comparator.Comparator](../concepts/problem_and_ranking/comparators.md): Ranking used for parent selection, survival, and one-fifth success evaluation
- [Glossary](../glossary.md): Definitions of {term}`evolution strategy`, {term}`recombination`, {term}`step size`, and {term}`covariance component`

## References

- {py:class}`saealib.algorithm.ES`
- {py:class}`saealib.algorithm.CMAES`
- {py:class}`saealib.algorithm.es.Recombination`
- {py:class}`saealib.algorithm.es.IntermediateRecombination`
- {py:class}`saealib.algorithm.es.WeightedRecombination`
- {py:class}`saealib.algorithm.es.DominantRecombination`
- {py:class}`saealib.algorithm.es.StepSize`
- {py:class}`saealib.algorithm.es.SelfAdaptationStepSize`
- {py:class}`saealib.algorithm.es.OneFifthStepSize`
- {py:class}`saealib.algorithm.es.CSAStepSize`
- {py:class}`saealib.algorithm.es.Covariance`
- {py:class}`saealib.algorithm.es.DiagonalCovariance`
- {py:class}`saealib.algorithm.es.FullCovariance`
- {py:class}`saealib.survivor_selection.OffspringTruncation`
- {py:class}`saealib.survivor_selection.Truncation`
