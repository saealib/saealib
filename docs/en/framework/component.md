---
primary_layer: layer4
related_layers: [layer3]
page_type: concept
---

# Component

A component is an ordinary Python object whose execution behavior stays separate from the run that binds it.
The `Component` base class defines the reserved runtime attributes and records how each instance was constructed.

## Component's role

Component owns the boundary between a configurable object and the run that uses it.
It does not own the run's {term}`collections <collection>` or callbacks: an optimizer describes the work, while the runtime holds the published population, archive, Pareto archive, and {term}`observation <observation>`.

`Component` reserves six attribute names. `rng` and `problem` are read-only facts the run binds; reading them outside a bound run raises `ConfigurationError` with code `component_unbound`. `pending` is a view that holds a change for the run's next {term}`commit point <commit point>`. On a component no running tree binds, reads are ordinary attribute reads and writes are refused with `component_unbound`; inside a run, `component.pending.name = value` and `del component.pending.name` change or cancel a {term}`pending value <pending>`. `progress` is a read-only `Progress` carrying `step`, `fe`, `gen`, and `decision_count`, and exposing the derived `max_fe` and `ratio`, built on each read for the optimization that owns the component's {term}`position <position>`. Reading `progress` outside a {term}`binding <binding>`, on an optimization that has not started, or while a column declaration runs raises `ConfigurationError` with code `component_unbound` or `declaration_reads_bound_name`; a child optimization starts through `step_once()`, and a separate optimization copy runs through `solve()` or `branch()`, so calling a child optimizer's {term}`role <role>` methods directly is not supported. `shared` is the view of the values the optimization shares among its components, and `archives` is the view of the optimization's named archives.

Subclasses keep settings in ordinary attributes and do not need to call `super().__init__()`.
A component declares which settings may change during a run with `@runtime_parameters(...)`; a method that must keep several values consistent is declared with `@updates(...)`.
A component without declarations keeps every setting fixed for the run.

## Roles and behavior

Behavior is carried by role methods defined on a component base class such as `sl.algorithm.Algorithm`, `sl.strategy.OptimizationStrategy`, `sl.initializer.Initializer`, `sl.surrogate.Surrogate`, `sl.acquisition.AcquisitionFunction`, `sl.evaluator.Evaluator`, or `sl.comparator.Comparator`.
`role_method`, `roles_of`, and `register_role` in `saealib.component` expose the role table; a user normally subclasses the base class instead of registering a new role.
Role methods are validated for compatible overrides, and calls made through a {term}`role boundary <boundary>` are observed by the runtime.

Components do not hold the working collections they update through `Population` arguments; a strategy receives the step's working population and archive, returns a `Proposal` from `propose()`, and returns the next `Population` from `apply_results()` without changing the given collections.

```python
import numpy as np
import saealib as sl


@sl.runtime_parameters("step_scale")
class ScaledMutation(sl.mutation.Mutation):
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

## Progress counters

A component reads the counters of its optimization through `self.progress` inside a run or a `standalone` block. Each read returns a fresh `Progress` carrying `step`, `fe`, `gen`, and `decision_count`: `fe` counts submitted rows, so it also advances inside `ask` when `solve()` evaluates the same problem, includes rows still in flight with asynchronous evaluation, and includes rows that arrived earlier in the same step when the run refills; `gen` counts finished generations. Inside a termination condition each counter equals the same counter of the observation. `max_fe` is the evaluation bound known from the termination and the problem's `source` chain, and `ratio` is `min(1, fe / max_fe)`, or `1` when `max_fe` is `0`. See [sl.termination.Termination](../concepts/execution_and_evaluation/termination.md) for the bound rules, `reads = ("progress.max_fe",)`, and islands.

```python
import numpy as np
import saealib as sl


class RecordedMutation(sl.mutation.Polynomial):
    reads = ("progress.max_fe",)

    def mutate_batch(self, candidates_batch, mutate_range, rng=None):
        self.last_progress = self.progress
        self.last_ratio = self.progress.ratio
        return super().mutate_batch(candidates_batch, mutate_range, rng)


optimizer = sl.Optimizer(
    sl.Problem(
        lambda x: float(np.sum(np.asarray(x) ** 2)),
        dim=2,
        n_obj=1,
        direction=[-1.0],
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
    ),
    strategy=sl.strategy.Direct(
        algorithm=sl.algorithm.GA(
            sl.crossover.SBX(prob=0.9, eta=15),
            RecordedMutation(eta=20),
            sl.parent_selection.Tournament(2),
            sl.survivor_selection.Truncation(),
        )
    ),
    initializer=sl.initializer.Random(4, 4),
    termination=sl.max_fe(12),
)
with optimizer.create_runtime(seed=0) as runtime:
    runtime.step()
    runtime.step()
    mutation = runtime.optimizer.strategy.algorithm.mutation
    counters = mutation.last_progress
    print(
        counters.step,
        counters.fe,
        counters.gen,
        counters.max_fe,
        mutation.last_ratio,
    )
```

## Shared values

`Optimizer(..., shared={"name": value})` supplies start values that every component of the optimization reads and writes as `self.shared[name]`. A value is a number, a string, `None`, a numeric array, or a tuple of these; NumPy scalars become Python numbers, and arrays are copied on entry and handed out read-only. A component declares the dotted names it reads in `reads` and the names it writes in `writes`, such as `"shared.count"` or `"progress.max_fe"` (both default to `()`, and a write also allows reading). The view supports item access, `in`, iteration, and `len` over the declared names, and reading or writing an undeclared name raises `ConfigurationError` with code `undeclared_shared_value` naming the line to add. Arrays are not modified in place; write a new array as `self.shared["v"] = self.shared["v"] + 1`. Each copy made for a fold or a held-out row during accuracy evaluation binds `self.rng`, `self.problem`, `self.progress`, `self.shared`, and `self.archives` as in the original; its shared values and named archives are taken from the current values when a component of the copy first uses them, shared arrays stay read-only and are not copied, and shared and archive writes stay in that copy.

Start values belong to the `Optimizer` and do not change; every run, island, and `solve()`/`branch()` copy starts from its own copy. `solve(..., shared=)` and `branch(..., shared=)` replace the start values of that copy only: a name not given keeps the template's value, a name the template has no start value for raises `unknown_shared_value`, and a failed call leaves the template's values unchanged. A write is {term}`journaled <journal>` for the {term}`trial <trial>` and returns to the last published value when the step fails or is retried; it survives replacing a component during the run. Writes are allowed only in the methods the run calls, such as `mutate_batch`, during a step, and in a `standalone` block; termination conditions and commit points raise `shared_write_outside_step`. With asynchronous evaluation, the order in which results arrive decides the order in which component writes happen.

Before the run, at a replacement, and for templates, {term}`preparation <preparation>` refuses a declared name without a start value (`unknown_shared_value`); an unused start value is allowed. `reads` and `writes` must be tuples of dotted names or properties, refused at class definition with `unknown_declared_value`; a built-in base class keeps its own declarations and a subclass adds its own, while among ordinary user classes a subclass value replaces the inherited one. `shared` is reserved like `progress`; controllers cannot access it, and `minimize()` and `maximize()` do not take `shared=`. `Islands` takes no `shared=`; pass the start values to the `Optimizer` of each island. `to_spec()` and `save_preset()` write the optimizer's shared start values, never its running values; arrays of `longdouble` or `clongdouble` dtype are refused with `ConfigurationError` (`shared_values_not_serializable`). Saving an `Optimizer` subclass that has its own constructor and holds shared values runs that constructor once more on the written arguments unless an argument that could not be written is among them (supply the missing argument with `fill`, keyed by the marker's position), and refuses with `shared_values_not_serializable` when they do not give back the same shared values; the check is not made when `shared` is empty or an argument that could not be written is among the arguments, so arguments changed after construction can give other shared values after loading.

Several components may write the same shared name or the same method archive. A component that reads a value records the version it last read at its tree position, and the record lasts across steps until that position is replaced or rebuilt; replacing or rebuilding a component forgets the records at its position, so its first replacement is accepted. Replacing the value after another component changed it since that read raises `ConfigurationError` with code `stale_access_write`; a component that never read the name may replace it freely, and reading again refreshes the version. A failed step restores the recorded versions together with the values. The check cannot see a local variable kept from an earlier read: if a component reads again and then assigns a value computed from the old local variable, the replacement is accepted, so build replacements from the current value.

```python
import numpy as np
import saealib as sl


class CountingMutation(sl.mutation.Polynomial):
    writes = ("shared.count",)

    def mutate_batch(self, candidates_batch, mutate_range, rng=None):
        self.shared["count"] = self.shared["count"] + 1
        return super().mutate_batch(candidates_batch, mutate_range, rng)


class RecordingCrossover(sl.crossover.SBX):
    reads = ("shared.count",)

    def crossover_batch(self, parents_batch, bounds=None, rng=None):
        self.last_count = self.shared["count"]
        return super().crossover_batch(parents_batch, bounds, rng)


optimizer = sl.Optimizer(
    sl.Problem(
        lambda x: float(np.sum(np.asarray(x) ** 2)),
        dim=2,
        n_obj=1,
        direction=[-1.0],
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
    ),
    strategy=sl.strategy.Direct(
        algorithm=sl.algorithm.GA(
            RecordingCrossover(prob=0.9, eta=15),
            CountingMutation(eta=20),
            sl.parent_selection.Tournament(2),
            sl.survivor_selection.Truncation(),
        )
    ),
    initializer=sl.initializer.Random(4, 4),
    termination=sl.max_gen(2),
    shared={"count": 0},
)
with optimizer.create_runtime(seed=0) as runtime:
    runtime.run()
    algorithm = runtime.optimizer.strategy.algorithm
    print(algorithm.mutation.shared["count"], algorithm.crossover.last_count)
```

The following example solves the same template twice, once with `shared=` and once without, and prints the offset each copy's mutation reads.

```python
import numpy as np
import saealib as sl


class OffsetMutation(sl.mutation.Polynomial):
    reads = ("shared.offset",)

    def mutate_batch(self, candidates_batch, mutate_range, rng=None):
        self.last_offset = self.shared["offset"]
        return super().mutate_batch(
            candidates_batch + self.last_offset, mutate_range, rng
        )


template = sl.Optimizer(
    strategy=sl.strategy.Direct(
        algorithm=sl.algorithm.GA(
            sl.crossover.SBX(prob=0.9, eta=15),
            OffsetMutation(eta=20),
            sl.parent_selection.Tournament(2),
            sl.survivor_selection.Truncation(),
        )
    ),
    initializer=sl.initializer.Random(2, 2),
    termination=sl.max_gen(1),
    shared={"offset": 0.0},
)


class LocalSearch(sl.strategy.OptimizationStrategy):
    requires_surrogate = False
    reads = ("progress.step",)

    def __init__(self, template):
        self.template = template

    def propose(self, population, archive, *, limit, comparator=None):
        if self.progress.step == 1:
            given = self.solve(self.template, key="given", shared={"offset": 0.25})
            kept = self.solve(self.template, key="kept")
            print(
                given.tree.root.strategy.algorithm.mutation.last_offset,
                kept.tree.root.strategy.algorithm.mutation.last_offset,
            )
        return sl.strategy.Proposal(candidates=population.empty_like())

    def apply_results(self, results, population, archive, *, comparator=None):
        return population


problem = sl.Problem(
    lambda x: float(np.sum(np.asarray(x) ** 2)),
    dim=2,
    n_obj=1,
    direction=[-1.0],
    lb=[-1.0, -1.0],
    ub=[1.0, 1.0],
)
optimizer = sl.Optimizer(
    problem,
    strategy=LocalSearch(template),
    initializer=sl.initializer.Random(1, 1),
    termination=sl.max_gen(1),
)
with optimizer.create_runtime(seed=0) as runtime:
    runtime.run()
```

## Named archives

Each optimization owns named archives that components read and replace as `self.archives[name]`. The library writes `main` (true evaluations of the answer function), `pareto` (non-dominated rows), and `evaluations` (every evaluation attempt, including failed rows and repeated evaluations). A component reads the archives it declares with dotted names in `reads` or `writes`, and replaces a method archive as a whole by assigning a `Population` or archive to `self.archives[name]`. Method archives own independent rows and start empty; assigning rows copies them, so changing the given collection later does not change the archive, and reading an archive returns a frozen snapshot whose arrays cannot be changed. Method archives keep `objective_source`, so rows with predictions can be stored beside true evaluations without entering `main`. Library archives are updated only by the library, and a component declaring one of them in `writes` is refused before the run (`reserved_archive_name`). A declared method archive with no component writing it is refused before the run (`missing_archive_writer`). Replacing the last component that declares a method archive, or changing dynamic declarations so a name is no longer declared, hides that archive from observations while retaining its rows in the optimization; declaring the name again shows the retained rows. Assigning rows keeps one row per point under the archive's duplicate policy and records aliases for duplicate candidate IDs, copies object cells so later changes to the input do not change the archive, and refuses rows from another run. Assigned rows that repeat a point keep the first row and its values. Assigning `evaluations` to a method archive keeps one row per point under the archive's duplicate policy; after a retry a failed row can carry the same candidate ID as a later successful row, so filter out rows whose `failed` column is set before assigning when the successful rows are wanted. Object cells are copied with `copy.deepcopy`, so lists, tuples, arrays, and dictionaries stay as cell values, while values that cannot be copied are refused with `ValidationError`. Unnumbered rows of a `Population` are numbered when assigned, so their IDs agree with the candidates the proposal returns. Archive names stay separate per optimization: each island, branch, and `solve()` copy keeps its own method archives and fails a run independently.

The library copies the values of custom columns declared by components into `main` at evaluation time; changing that column in `tell()` or later does not change the archived row. Custom column names used by the library's `evaluations` record (`request_id`, `sequence`, `attempt`, `status_code`, `failed`, `cost`, `noise`, `function`, and `args`) are reserved and declaring one is refused with `reserved_column_name`. Repeated evaluation of a point keeps the first received row in `main`, including its custom column values, while every received row and its values are retained in `evaluations`. The `function` and `args` columns of `evaluations` hold `"main"` and `"{}"` for every row. A failed step does not publish its evaluation rows at once; they become visible in `evaluations` when a later step publishes. In partial {term}`deliveries <delivery>`, the values of custom columns recorded in `main` are the proposal values from evaluation time, matching `evaluations` even when `apply_results` later changes the candidates. `archive.resolve(ids)` follows candidate-ID aliases to retained row IDs on `main`, `pareto`, and copied method archives. `main`, `pareto`, `evaluations`, and method archives are exposed through `OptimizationState.archives` as read-only views. `diagnose()` reports each component's archive and shared reads and writes, and several components may declare writes on one method archive.

```python
import numpy as np
import saealib as sl


class TwoArchives(sl.algorithm.Algorithm):
    writes = ("archives.elite",)
    reads = ("archives.main",)

    def ask(self, population, archive, *, n_offspring, comparator):
        if len(self.archives["elite"]) == 0:
            rows = archive.extract(np.flatnonzero(archive.get_array("in_bounds")))
            self.archives["elite"] = rows
        best = self.archives["elite"].get_array("x")[:1]
        proposal = np.clip(
            best + self.rng.normal(0.0, 0.05, size=best.shape), 0.0, 1.0
        )
        candidates = population.empty_like(capacity=1)
        candidates.extend({"x": proposal})
        return candidates

    def tell(self, population, offspring, feedback, *, comparator):
        return population
```

`OptimizationState.archives` keeps the library archives `main`, `pareto`, and `evaluations`, plus every declared method archive of that optimization. The `standalone(...)` block binds no optimization and therefore has no named archives; reading `self.archives` there raises `ConfigurationError` with code `component_unbound`.

## Standalone blocks

`standalone(component, *, problem=None, rng=None, fe=0, gen=0, step=0, decision_count=0, max_fe=None, shared=None)` binds the component and every child for the block, yields the component, and always unbinds them. The counters of a block remain as given; while a strategy with inner generations runs, its finished inner generations are added to `gen`. `sl.strategy.GenerationBased.propose` starts again from the given `gen`; an overridden `propose` that reads `self.progress.gen` before it calls `super().propose()` still sees the finished inner generations of the preceding proposal in the same block. Open a new block for each step; runs are not affected. `shared` gives the values components read and write as `self.shared` until the block ends, without changing the caller's dict or arrays. `max_fe` gives the evaluation bound components read as `self.progress.max_fe` and `self.progress.ratio`; omitted, those reads raise `ConfigurationError` with code `unknown_max_fe` and point to `max_fe=`. `standalone` does not refuse a component that declares `reads = ("progress.max_fe",)`. It refuses a component already bound by a run or another block before changing anything. Without `problem`, reading `self.problem` raises `component_unbound`. Every bound component draws from the generator bound to it: a component with an explicit `seed` gets a fresh generator from that seed and ignores `rng`; every other component uses `rng`, or one fresh standalone generator when `rng` is omitted. A transform set with `with_transform` has no effect inside a block without a problem. A role call that numbers candidates inside a block, such as `ask`, does so from the population it is given without knowing an archive, so new candidate IDs can repeat IDs an archive of the same run holds. When the block ends, also by an exception or a failed binding, every component's remembered direction returns to its value at entry to the block.

```python
import numpy as np
import saealib as sl

ga = sl.algorithm.GA(
    sl.crossover.SBX(prob=0.9, eta=15),
    sl.mutation.Polynomial(eta=20),
    sl.parent_selection.Tournament(2),
    sl.survivor_selection.Truncation(),
)
bounds = (np.full(2, -1.0), np.full(2, 1.0))
with sl.standalone(
    ga, rng=np.random.default_rng(0), fe=8, gen=3, max_fe=200
) as bound:
    offspring = bound.mutation.mutate_batch(np.zeros((4, 2)), bounds)
    print(bound.mutation.progress, bound.mutation.progress.ratio)
```

## Construction time and use time

The metaclass snapshots each construction call against the signature of its constructor (`__init__`, or `__new__` when `__init__` is `object.__init__`) and stores the arguments in an internal construction record. Copy, deepcopy, and pickle carry that record as part of the component, and rebuilding a component from it is how the runtime reconstructs a component whose non-declared argument changed.

Each run, branch, and cross-validation fold works on a copy of the component, and default values are copied with it.
To tell "not given" from a given value, use `None`, or a member of an `enum` defined at module level when `None` is a valid value:

```python
import enum
import saealib as sl


class Scale(enum.Enum):
    AUTO = "auto"


class ScaledCrossover(sl.crossover.BLXAlpha):
    def __init__(self, scale=Scale.AUTO):
        self.scale = scale
        super().__init__(prob=0.9, alpha=0.4 if scale is Scale.AUTO else scale)
```

Do not use `object()` or an instance of an ordinary class for this purpose: its copy is a different object, so an `is` comparison with the default is false inside the run.
If the default must be an instance of your own class, define `__reduce__` to return the name of the module-level variable that holds it, as a string. Such a default cannot be rebuilt from a component spec; an `enum` member can.

Components are bound when `Optimizer.create_runtime()` prepares the run's copy. After that, writing a bound component's attribute from outside its own role execution is refused: the root message points to `runtime.optimizer.pending`, and a descendant message points to a positioned `SetParameter` or `ReplaceComponent` request. The run applies accepted changes at the next commit point.

## Outside population changes and rollback

`sl.algorithm.Algorithm.tell()` and `sl.strategy.OptimizationStrategy.apply_results()` return the next `Population`, leave the given populations and arrays unchanged, and return a `Population` (returning `None` is refused, as is a population with repeated candidate IDs, with `duplicate_population_ids`). The same contract applies inside `standalone` blocks. Repeated seats (for example particles sharing one solution ID) are kept in method state, not as duplicate population rows.

A role call is rolled back when it raises: component attributes, slots, built-in containers (`list`, `dict` including `Counter`, `OrderedDict`, `defaultdict`, and subclasses with their own attributes and update methods, `set`, `deque`, `bytearray`, `array`), user objects and their `__slots__`, owned NumPy generators, Python `random.Random` state, and `saealib.population` objects such as `Population` return to their values at the call boundary, including changes made in nested components and `shared` values written inside the failed call. Iterators such as `itertools.count` and other objects whose state is not held in ordinary attributes are not restored; keep the current position in an ordinary integer attribute when it must roll back. State held in objects from excluded packages (`sklearn`, `torch`, `scipy`, `deap`, `pymoo`, `joblib`, `xgboost`, `lightgbm`) is not copied or restored, including instances of user classes derived from classes in those packages. On any rollback, of a role call or of a step, one `RuntimeWarning` names every component attribute that reaches such an object through built-in containers or user objects, with its module (for example `MyStrategy.model (sklearn.linear_model._base)`), and says that it was not restored and may have changed. Holders such as a bound method (`model.predict`), a `functools.partial`, a closure, or a class attribute are not named. The warning does not prove that the object changed: it is emitted whether or not the object's content changed, and successful calls do not inspect the object's content. A fitted estimator therefore remains fitted with the coefficients and other state it has when the rollback occurs. A warning does not replace the original failure even when `RuntimeWarning` is treated as an error. An attribute that cannot be copied raises `ConfigurationError` (`uncopyable_attribute`) naming the attribute when a failed call has to restore its change; a successful call does not check copyability, so a lock or another noncopyable object assigned during a successful call is kept and is only detected later if a failed call has to restore it. An inner role call that fails restores only its own changes, so an outer method may catch the failure and keep earlier successful work.

Rollback backups are taken at entry to each outer role boundary, so mutable state is copied there: a large writable array, container, or ordinary object adds copying cost to every top-level call of a component that holds it, even when the call does not change it. Nested boundaries reuse unchanged backups from the enclosing snapshot. Immutable values and read-only NumPy arrays are not copied by these backups, so hold a large constant array read-only (`array.setflags(write=False)`) to avoid the repeated boundary copies; the run's prepared copy keeps the flag.

When rows of a population are replaced from outside the method (migration or population editing), an algorithm that keeps state derived from the whole population implements `on_population_change(population, removed, added)` and rebuilds it there. An algorithm that cannot accept outside rows declares `accepts_population_change = False` (or `_assumptions = {"population.accepts_injected_rows": False}`); islands refuse such a setup before the run and row injection is refused at acceptance. A component with neither hook nor opt-out that keeps running state changed since the run started gets a `RuntimeWarning` naming those attributes when rows change from outside. The hook declaration must be callable with three arguments, and `accepts_population_change` and `_assumptions` values must be booleans.

## Invariants and diagnostics

Reserved names cannot be declared by a subclass or assigned on an instance; violations raise `ConfigurationError` with code `reserved_attribute`. `reads` and `writes` must be tuples of dotted names or properties; another declaration raises `ConfigurationError` with code `unknown_declared_value` when the class is defined, and an invalid value returned by a property is refused before the run. A component that reads progress counters declares every one it reads (`step`, `fe`, `gen`, `decision_count`, `max_fe`, `ratio`) in `reads` too (for example `reads = ("progress.max_fe", "progress.step")`); reading an undeclared value in a role method raises `ConfigurationError` with code `undeclared_access`. `create_runtime()` warns before the first evaluation about detectable missing declarations, `check_problem()` warnings, and other problem-dependent preparation warnings. Reading `rng`, `problem`, `progress`, `shared`, or `archives` while a column declaration runs raises `declaration_reads_bound_name`. A setting with no `@runtime_parameters` or `@updates` declaration is still changed by `SetParameter` or `pending`: the run rebuilds the component from its constructor arguments, so state the constructor does not restore is lost, while declared shared values and declared method archives are retained. Calling `component.set_params(name=...)` with an undeclared name raises `ConfigurationError` with code `parameter_not_settable`, and assigning a bound component's attribute directly is refused with `component_write_needs_pending`.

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
- {py:func}`saealib.component.standalone`
