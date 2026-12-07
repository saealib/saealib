"""Static scan for randomness that does not come from a run's seeded stream."""

from __future__ import annotations

import ast
from collections import Counter, namedtuple
from dataclasses import dataclass
from pathlib import Path

SOURCE_ROOT = Path(__file__).parents[1] / "src" / "saealib"

_ALLOWED_RANDOM_MEMBERS = frozenset(
    {"BitGenerator", "Generator", "MT19937", "PCG64", "PCG64DXSM"}
) | frozenset({"Philox", "SFC64", "SeedSequence", "default_rng"})
_CONSTRUCTIONS = frozenset(f"numpy.random.{name}" for name in _ALLOWED_RANDOM_MEMBERS)

_Finding = namedtuple("_Finding", "path qualname rule line")


def _own_nodes(body):
    """Yield the nodes of one scope, stopping at nested definitions."""
    stack = list(body)
    while stack:
        node = stack.pop()
        if not isinstance(
            node,
            (
                ast.ClassDef,
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.Lambda,
                ast.ListComp,
                ast.SetComp,
                ast.DictComp,
                ast.GeneratorExp,
            ),
        ):
            yield node
            stack.extend(ast.iter_child_nodes(node))


def _is_numpy_binding(target: str | None) -> bool:
    return target is not None and (target == "numpy" or target.startswith("numpy."))


def _bind_import(bindings: dict[str, str | None], name: str, target: str) -> None:
    existing = bindings.get(name)
    if existing is not None and _is_numpy_binding(existing):
        return
    if existing is None or _is_numpy_binding(target):
        bindings[name] = target


def _scope_bindings(
    body, arguments: ast.arguments | None = None
) -> dict[str, str | None]:
    """Map the import bindings and shadowing locals of one scope."""
    bindings: dict[str, str | None] = {}
    for node in _own_nodes(body):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.asname or alias.name.split(".", 1)[0]
                _bind_import(bindings, name, alias.name if alias.asname else name)
        elif (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module is not None
        ):
            for alias in node.names:
                _bind_import(
                    bindings,
                    alias.asname or alias.name,
                    f"{node.module}.{alias.name}",
                )
    if arguments is not None:
        for argument in [
            *arguments.posonlyargs,
            *arguments.args,
            *arguments.kwonlyargs,
            arguments.vararg,
            arguments.kwarg,
        ]:
            if argument is not None:
                bindings[argument.arg] = None
    for node in _own_nodes(body):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bindings[node.id] = None
    return bindings


class _RandomnessVisitor(ast.NodeVisitor):
    def __init__(self, path: str, module: dict[str, str | None]) -> None:
        self.path = path
        self.module = module
        self.findings: list[_Finding] = []
        self._scope: list[str] = []
        self._bindings: list[dict[str, str | None]] = []
        self._in_default_expression = 0

    def _qualname(self) -> str:
        return ".".join(self._scope) or "<module>"

    def _add(self, rule: str, line: int) -> None:
        self.findings.append(_Finding(self.path, self._qualname(), rule, line))

    def _target(self, node: ast.expr) -> str | None:
        if isinstance(node, ast.Name):
            for bindings in reversed(self._bindings):
                if node.id in bindings:
                    return bindings[node.id]
            return self.module.get(node.id)
        if isinstance(node, ast.Attribute):
            base = self._target(node.value)
            if base is not None:
                return f"{base}.{node.attr}"
        return None

    def _defaults(self, arguments: ast.arguments) -> None:
        for default in [*arguments.defaults, *arguments.kw_defaults]:
            for node in ast.walk(default) if default is not None else ():
                if isinstance(node, ast.Call) and (
                    self._target(node.func) in _CONSTRUCTIONS
                ):
                    self._add("default-argument-generator", node.lineno)

    def _arguments(self, arguments: ast.arguments) -> None:
        named = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]
        for argument in [*named, arguments.vararg, arguments.kwarg]:
            if argument is not None and argument.annotation is not None:
                self.visit(argument.annotation)
        if self._in_default_expression == 0:
            self._defaults(arguments)
        self._in_default_expression += 1
        try:
            for default in [*arguments.defaults, *arguments.kw_defaults]:
                if default is not None:
                    self.visit(default)
        finally:
            self._in_default_expression -= 1

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for child in [*node.decorator_list, node.returns]:
            if child is not None:
                self.visit(child)
        self._scope.append(node.name)
        self._arguments(node.args)
        self._bindings.append(_scope_bindings(node.body, node.args))
        for statement in node.body:
            self.visit(statement)
        self._bindings.pop()
        self._scope.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.visit_FunctionDef(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._arguments(node.args)
        self._bindings.append(_scope_bindings((), node.args))
        self.visit(node.body)
        self._bindings.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._scope.append(node.name)
        self.generic_visit(node)
        self._scope.pop()

    def visit_Call(self, node: ast.Call) -> None:
        if self._target(node.func) in _CONSTRUCTIONS:
            rule = self._construction_rule(node)
            if rule is not None:
                self._add(rule, node.lineno)
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._check(self._target(node), node.lineno)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            self._check(self._target(node), node.lineno)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name == "random" or alias.name.startswith("random."):
                self._add("stdlib-random", node.lineno)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level == 0 and node.module == "random":
            self._add("stdlib-random", node.lineno)

    def _construction_rule(self, node: ast.Call) -> str | None:
        if any(isinstance(argument, ast.Starred) for argument in node.args):
            return None
        if any(keyword.arg is None for keyword in node.keywords):
            return None
        seed = node.args[0] if node.args else None
        for keyword in node.keywords:
            if keyword.arg in {"bit_generator", "entropy", "seed"}:
                seed = keyword.value
                break
        if seed is None or (isinstance(seed, ast.Constant) and seed.value is None):
            return "unseeded-generator"
        if isinstance(seed, ast.UnaryOp) and isinstance(seed.op, (ast.UAdd, ast.USub)):
            seed = seed.operand
        if isinstance(seed, ast.Constant) and isinstance(
            seed.value, (bool, int, float, complex, str, bytes)
        ):
            return "literal-seed"
        return None

    def _check(self, target: str | None, line: int) -> None:
        if target is None:
            return
        prefix = "numpy.random."
        if target.startswith(prefix):
            member = target[len(prefix) :]
            if "." not in member and member not in _ALLOWED_RANDOM_MEMBERS:
                self._add("global-numpy-random", line)
        if target.startswith(("os.urandom", "secrets.")) or target in {
            "uuid.uuid1",
            "uuid.uuid4",
        }:
            self._add("os-entropy", line)


def _scan_source(source: str, path: str) -> list[_Finding]:
    """Return the randomness that ``source`` spells out directly.

    Names resolve through the module imports and the imports and shadowing
    locals of the enclosing functions, nearest scope first; a relative import
    is ignored. Only plain ``import``/``from ... import`` aliases and attribute
    chains on them are followed, so randomness reached through ``getattr``,
    ``importlib``, star imports, or names carried in variables is not reported
    and an unresolvable name is neither a finding nor an error. Qualified names
    join nested definitions with ``.`` (``outer.inner``) and are ``<module>``
    outside any definition; lambdas add no component, and a lambda inside a
    default argument is scanned through its body. Code built with
    ``eval``/``exec`` is invisible, and a relative import that shadows an outer
    name is not treated as a shadow.
    """
    tree = ast.parse(source, filename=path)
    visitor = _RandomnessVisitor(path, _scope_bindings(tree.body))
    visitor.visit(tree)
    return sorted(visitor.findings, key=lambda finding: (finding.line, finding.rule))


def _scan_tree(root: Path = SOURCE_ROOT) -> list[_Finding]:
    findings: list[_Finding] = []
    for path in sorted(root.glob("**/*.py")):
        relative = path.relative_to(root).as_posix()
        findings.extend(_scan_source(path.read_text(encoding="utf-8"), relative))
    return findings


@dataclass(frozen=True)
class _AllowlistEntry:
    count: int
    reason: str
    runtime_only: bool = False


_PERMANENT: dict[tuple[str, str, str], _AllowlistEntry] = {
    (
        "execution/random_streams.py",
        "_fresh_entropy",
        "unseeded-generator",
    ): _AllowlistEntry(
        1, "a run or a standalone call without a seed draws fresh entropy here"
    ),
    (
        "operators/_deap_rng.py",
        "<module>",
        "stdlib-random",
    ): _AllowlistEntry(
        1, "bridge saves and restores Python's process-global random state"
    ),
    (
        "operators/_deap_rng.py",
        "seeded_global_numpy_random",
        "global-numpy-random",
    ): _AllowlistEntry(
        3,
        "bridge seeds and restores NumPy's process-global RNG from the run's generator",
    ),
    (
        "operators/_deap_rng.py",
        "seeded_global_random",
        "stdlib-random",
    ): _AllowlistEntry(
        3,
        "bridge saves, seeds, and restores Python's process-global random state",
        runtime_only=True,
    ),
    (
        "algorithms/pymoo_algorithm.py",
        "PymooAlgorithm._ensure_initialized",
        "runtime-creation",
    ): _AllowlistEntry(
        1,
        "pymoo builds generators from an integer seed drawn from the run's stream",
        runtime_only=True,
    ),
    (
        "algorithms/pymoo_algorithm.py",
        "PymooAlgorithm._simulated_population_size",
        "runtime-creation",
    ): _AllowlistEntry(
        1,
        "pymoo builds generators from an integer seed drawn from the run's stream",
        runtime_only=True,
    ),
}

_PENDING: dict[tuple[str, str, str], _AllowlistEntry] = {
    (
        "acquisition/batch.py",
        "_normal_draws",
        "literal-seed",
    ): _AllowlistEntry(
        1,
        "fallback fixes the generator seed when no execution context is passed",
    ),
    (
        "acquisition/ehvi.py",
        "EHVIAcquisition.__init__",
        "unseeded-generator",
    ): _AllowlistEntry(
        1, "fallback creates an unseeded generator when no generator is passed"
    ),
    (
        "acquisition/parego.py",
        "ParEGOAcquisition.__init__",
        "unseeded-generator",
    ): _AllowlistEntry(
        1, "fallback creates an unseeded generator when no generator is passed"
    ),
    (
        "comparators/comparators.py",
        "NSGA3Comparator.__init__",
        "runtime-creation",
    ): _AllowlistEntry(
        1,
        "comparator seeds its private tie-breaking generator from the configured seed",
        runtime_only=True,
    ),
    (
        "comparators/comparators.py",
        "NSGA3Comparator.rng",
        "unseeded-generator",
    ): _AllowlistEntry(
        1, "lazy property creates an unseeded generator when no seed was supplied"
    ),
    (
        "context.py",
        "OptimizationState.__init__",
        "unseeded-generator",
    ): _AllowlistEntry(
        1, "fallback creates an unseeded generator when the caller passes none"
    ),
    (
        "context.py",
        "_load_checkpoint",
        "unseeded-generator",
    ): _AllowlistEntry(1, "generator state is overwritten right after creation"),
    (
        "execution/initializer.py",
        "GenomeInitializer.initialize",
        "unseeded-generator",
    ): _AllowlistEntry(
        1,
        "fallback creates an unseeded generator when neither seed source is set",
        runtime_only=True,
    ),
    (
        "execution/initializer.py",
        "GenomeInitializer.initialize",
        "runtime-creation",
    ): _AllowlistEntry(
        1,
        "initializer builds the run's generator from the provider or its seed",
        runtime_only=True,
    ),
    (
        "execution/initializer.py",
        "LHSInitializer.initialize",
        "unseeded-generator",
    ): _AllowlistEntry(
        1,
        "fallback creates an unseeded generator when neither seed source is set",
        runtime_only=True,
    ),
    (
        "execution/initializer.py",
        "LHSInitializer.initialize",
        "runtime-creation",
    ): _AllowlistEntry(
        1,
        "initializer builds the run's generator from the provider or its seed, "
        "falling back to an unseeded one",
        runtime_only=True,
    ),
    (
        "execution/initializer.py",
        "RandomInitializer.initialize",
        "runtime-creation",
    ): _AllowlistEntry(
        1,
        "initializer builds the run's generator from the provider or its seed",
        runtime_only=True,
    ),
    (
        "execution/initializer.py",
        "SobolInitializer.initialize",
        "runtime-creation",
    ): _AllowlistEntry(
        1,
        "initializer builds the run's generator from the provider or its seed",
        runtime_only=True,
    ),
    (
        "operators/crossover.py",
        "Crossover.crossover",
        "default-argument-generator",
    ): _AllowlistEntry(
        1, "operator signature creates a generator as a default argument"
    ),
    (
        "operators/crossover.py",
        "Crossover.crossover",
        "unseeded-generator",
    ): _AllowlistEntry(1, "signature default creates an unseeded generator"),
    (
        "operators/crossover.py",
        "Crossover.crossover_batch",
        "default-argument-generator",
    ): _AllowlistEntry(
        1, "operator signature creates a generator as a default argument"
    ),
    (
        "operators/crossover.py",
        "Crossover.crossover_batch",
        "unseeded-generator",
    ): _AllowlistEntry(1, "signature default creates an unseeded generator"),
    (
        "operators/crossover.py",
        "CrossoverBLXAlpha.crossover_batch",
        "default-argument-generator",
    ): _AllowlistEntry(
        1, "operator signature creates a generator as a default argument"
    ),
    (
        "operators/crossover.py",
        "CrossoverBLXAlpha.crossover_batch",
        "unseeded-generator",
    ): _AllowlistEntry(1, "signature default creates an unseeded generator"),
    (
        "operators/crossover.py",
        "CrossoverCategorical.crossover_batch",
        "default-argument-generator",
    ): _AllowlistEntry(
        1, "operator signature creates a generator as a default argument"
    ),
    (
        "operators/crossover.py",
        "CrossoverCategorical.crossover_batch",
        "unseeded-generator",
    ): _AllowlistEntry(1, "signature default creates an unseeded generator"),
    (
        "operators/crossover.py",
        "CrossoverIntegerSBX.crossover_batch",
        "default-argument-generator",
    ): _AllowlistEntry(
        1, "operator signature creates a generator as a default argument"
    ),
    (
        "operators/crossover.py",
        "CrossoverIntegerSBX.crossover_batch",
        "unseeded-generator",
    ): _AllowlistEntry(1, "signature default creates an unseeded generator"),
    (
        "operators/crossover.py",
        "CrossoverOnePoint.crossover_batch",
        "default-argument-generator",
    ): _AllowlistEntry(
        1, "operator signature creates a generator as a default argument"
    ),
    (
        "operators/crossover.py",
        "CrossoverOnePoint.crossover_batch",
        "unseeded-generator",
    ): _AllowlistEntry(1, "signature default creates an unseeded generator"),
    (
        "operators/crossover.py",
        "CrossoverSBX.crossover_batch",
        "default-argument-generator",
    ): _AllowlistEntry(
        1, "operator signature creates a generator as a default argument"
    ),
    (
        "operators/crossover.py",
        "CrossoverSBX.crossover_batch",
        "unseeded-generator",
    ): _AllowlistEntry(1, "signature default creates an unseeded generator"),
    (
        "operators/crossover.py",
        "CrossoverTwoPoint.crossover_batch",
        "default-argument-generator",
    ): _AllowlistEntry(
        1, "operator signature creates a generator as a default argument"
    ),
    (
        "operators/crossover.py",
        "CrossoverTwoPoint.crossover_batch",
        "unseeded-generator",
    ): _AllowlistEntry(1, "signature default creates an unseeded generator"),
    (
        "operators/crossover.py",
        "CrossoverUniform.crossover_batch",
        "default-argument-generator",
    ): _AllowlistEntry(
        1, "operator signature creates a generator as a default argument"
    ),
    (
        "operators/crossover.py",
        "CrossoverUniform.crossover_batch",
        "unseeded-generator",
    ): _AllowlistEntry(1, "signature default creates an unseeded generator"),
    (
        "operators/deap_crossover.py",
        "DeapCrossover.crossover_batch",
        "default-argument-generator",
    ): _AllowlistEntry(
        1, "operator signature creates a generator as a default argument"
    ),
    (
        "operators/deap_crossover.py",
        "DeapCrossover.crossover_batch",
        "unseeded-generator",
    ): _AllowlistEntry(1, "signature default creates an unseeded generator"),
    (
        "operators/deap_mutation.py",
        "DeapMutation.mutate_batch",
        "default-argument-generator",
    ): _AllowlistEntry(
        1, "operator signature creates a generator as a default argument"
    ),
    (
        "operators/deap_mutation.py",
        "DeapMutation.mutate_batch",
        "unseeded-generator",
    ): _AllowlistEntry(1, "signature default creates an unseeded generator"),
    (
        "operators/mutation.py",
        "Mutation.mutate",
        "default-argument-generator",
    ): _AllowlistEntry(
        1, "operator signature creates a generator as a default argument"
    ),
    (
        "operators/mutation.py",
        "Mutation.mutate",
        "unseeded-generator",
    ): _AllowlistEntry(1, "signature default creates an unseeded generator"),
    (
        "operators/mutation.py",
        "Mutation.mutate_batch",
        "default-argument-generator",
    ): _AllowlistEntry(
        1, "operator signature creates a generator as a default argument"
    ),
    (
        "operators/mutation.py",
        "Mutation.mutate_batch",
        "unseeded-generator",
    ): _AllowlistEntry(1, "signature default creates an unseeded generator"),
    (
        "operators/mutation.py",
        "MutationGaussian.mutate_batch",
        "default-argument-generator",
    ): _AllowlistEntry(
        1, "operator signature creates a generator as a default argument"
    ),
    (
        "operators/mutation.py",
        "MutationGaussian.mutate_batch",
        "unseeded-generator",
    ): _AllowlistEntry(1, "signature default creates an unseeded generator"),
    (
        "operators/mutation.py",
        "MutationPolynomial.mutate_batch",
        "default-argument-generator",
    ): _AllowlistEntry(
        1, "operator signature creates a generator as a default argument"
    ),
    (
        "operators/mutation.py",
        "MutationPolynomial.mutate_batch",
        "unseeded-generator",
    ): _AllowlistEntry(1, "signature default creates an unseeded generator"),
    (
        "operators/mutation.py",
        "MutationUniform.mutate_batch",
        "default-argument-generator",
    ): _AllowlistEntry(
        1, "operator signature creates a generator as a default argument"
    ),
    (
        "operators/mutation.py",
        "MutationUniform.mutate_batch",
        "unseeded-generator",
    ): _AllowlistEntry(1, "signature default creates an unseeded generator"),
    (
        "operators/mutation.py",
        "_MutationDiscreteUniform.mutate_batch",
        "default-argument-generator",
    ): _AllowlistEntry(
        1, "operator signature creates a generator as a default argument"
    ),
    (
        "operators/mutation.py",
        "_MutationDiscreteUniform.mutate_batch",
        "unseeded-generator",
    ): _AllowlistEntry(1, "signature default creates an unseeded generator"),
    (
        "operators/pymoo_crossover.py",
        "PymooCrossover.crossover_batch",
        "default-argument-generator",
    ): _AllowlistEntry(
        1, "operator signature creates a generator as a default argument"
    ),
    (
        "operators/pymoo_crossover.py",
        "PymooCrossover.crossover_batch",
        "unseeded-generator",
    ): _AllowlistEntry(1, "signature default creates an unseeded generator"),
    (
        "operators/pymoo_mutation.py",
        "PymooMutation.mutate_batch",
        "default-argument-generator",
    ): _AllowlistEntry(
        1, "operator signature creates a generator as a default argument"
    ),
    (
        "operators/pymoo_mutation.py",
        "PymooMutation.mutate_batch",
        "unseeded-generator",
    ): _AllowlistEntry(1, "signature default creates an unseeded generator"),
    (
        "operators/representation.py",
        "OrderCrossover.apply",
        "default-argument-generator",
    ): _AllowlistEntry(
        1, "operator signature creates a generator as a default argument"
    ),
    (
        "operators/representation.py",
        "OrderCrossover.apply",
        "unseeded-generator",
    ): _AllowlistEntry(1, "signature default creates an unseeded generator"),
    (
        "operators/representation.py",
        "OrderCrossover.crossover_batch",
        "default-argument-generator",
    ): _AllowlistEntry(
        1, "operator signature creates a generator as a default argument"
    ),
    (
        "operators/representation.py",
        "OrderCrossover.crossover_batch",
        "unseeded-generator",
    ): _AllowlistEntry(1, "signature default creates an unseeded generator"),
    (
        "operators/representation.py",
        "SequenceMutation.apply",
        "default-argument-generator",
    ): _AllowlistEntry(
        1, "operator signature creates a generator as a default argument"
    ),
    (
        "operators/representation.py",
        "SequenceMutation.apply",
        "unseeded-generator",
    ): _AllowlistEntry(1, "signature default creates an unseeded generator"),
    (
        "operators/representation.py",
        "SequenceMutation.mutate_batch",
        "default-argument-generator",
    ): _AllowlistEntry(
        1, "operator signature creates a generator as a default argument"
    ),
    (
        "operators/representation.py",
        "SequenceMutation.mutate_batch",
        "unseeded-generator",
    ): _AllowlistEntry(1, "signature default creates an unseeded generator"),
    (
        "operators/representation.py",
        "SwapMutation.apply",
        "default-argument-generator",
    ): _AllowlistEntry(
        1, "operator signature creates a generator as a default argument"
    ),
    (
        "operators/representation.py",
        "SwapMutation.apply",
        "unseeded-generator",
    ): _AllowlistEntry(1, "signature default creates an unseeded generator"),
    (
        "operators/representation.py",
        "SwapMutation.mutate_batch",
        "default-argument-generator",
    ): _AllowlistEntry(
        1, "operator signature creates a generator as a default argument"
    ),
    (
        "operators/representation.py",
        "SwapMutation.mutate_batch",
        "unseeded-generator",
    ): _AllowlistEntry(1, "signature default creates an unseeded generator"),
    (
        "operators/selection.py",
        "LinearRankSelection.select",
        "default-argument-generator",
    ): _AllowlistEntry(
        1, "operator signature creates a generator as a default argument"
    ),
    (
        "operators/selection.py",
        "LinearRankSelection.select",
        "unseeded-generator",
    ): _AllowlistEntry(1, "signature default creates an unseeded generator"),
    (
        "operators/selection.py",
        "ParentSelection.select",
        "default-argument-generator",
    ): _AllowlistEntry(
        1, "operator signature creates a generator as a default argument"
    ),
    (
        "operators/selection.py",
        "ParentSelection.select",
        "unseeded-generator",
    ): _AllowlistEntry(1, "signature default creates an unseeded generator"),
    (
        "operators/selection.py",
        "SequentialSelection.select",
        "default-argument-generator",
    ): _AllowlistEntry(
        1, "operator signature creates a generator as a default argument"
    ),
    (
        "operators/selection.py",
        "SequentialSelection.select",
        "unseeded-generator",
    ): _AllowlistEntry(1, "signature default creates an unseeded generator"),
    (
        "operators/selection.py",
        "TournamentSelection.select",
        "default-argument-generator",
    ): _AllowlistEntry(
        1, "operator signature creates a generator as a default argument"
    ),
    (
        "operators/selection.py",
        "TournamentSelection.select",
        "unseeded-generator",
    ): _AllowlistEntry(1, "signature default creates an unseeded generator"),
    (
        "space/permutation.py",
        "PermutationSpace.sample",
        "unseeded-generator",
    ): _AllowlistEntry(
        1, "fallback creates an unseeded generator when sample is called without one"
    ),
    (
        "space/sequence.py",
        "SequenceSpace.sample",
        "unseeded-generator",
    ): _AllowlistEntry(
        1, "fallback creates an unseeded generator when sample is called without one"
    ),
    (
        "space/vector.py",
        "VectorSpace.sample",
        "unseeded-generator",
    ): _AllowlistEntry(
        1, "fallback creates an unseeded generator when sample is called without one"
    ),
    (
        "surrogate/manager.py",
        "PairwiseSurrogateManager.predict",
        "unseeded-generator",
    ): _AllowlistEntry(
        1, "fallback creates an unseeded generator when no execution context is passed"
    ),
}


def _allowed() -> dict[tuple[str, str, str], _AllowlistEntry]:
    return {**_PERMANENT, **_PENDING}


def test_source_has_no_hidden_randomness() -> None:
    findings = _scan_tree()
    observed = Counter(
        (finding.path, finding.qualname, finding.rule) for finding in findings
    )
    allowed = {
        key: entry for key, entry in _allowed().items() if not entry.runtime_only
    }
    unexpected = [
        finding
        for finding in findings
        if (finding.path, finding.qualname, finding.rule) not in allowed
    ]
    messages: list[str] = []
    if unexpected:
        listed = "\n".join(
            f"  {finding.path}:{finding.line}: {finding.rule} in {finding.qualname}"
            for finding in unexpected
        )
        messages.append("Unexpected randomness sources:\n" + listed)
    stale = [
        f"  {path}::{qualname} {rule}: allowlisted {entry.count}, "
        f"observed {observed.get((path, qualname, rule), 0)}"
        for (path, qualname, rule), entry in allowed.items()
        if observed.get((path, qualname, rule), 0) != entry.count
    ]
    if stale:
        messages.append("Stale allowlist entries:\n" + "\n".join(stale))
    assert not messages, "\n\n".join(messages)


def test_allowlists_do_not_overlap() -> None:
    assert not set(_PERMANENT) & set(_PENDING)


def test_pending_allowlist_paths_exist() -> None:
    missing = sorted(
        {path for path, _, _ in _PENDING if not (SOURCE_ROOT / path).is_file()}
    )
    assert not missing, "PENDING allowlist refers to missing files: " + ", ".join(
        missing
    )


def _scan_rules(source: str) -> list[tuple[int, str, str]]:
    return [
        (finding.line, finding.rule, finding.qualname)
        for finding in _scan_source(source, "sample.py")
    ]


def test_scanner_resolves_generator_names_through_import_aliases() -> None:
    sources = [
        "import numpy as np\nvalue = np.random.default_rng()\n",
        "from numpy.random import default_rng\nvalue = default_rng()\n",
        "from numpy.random import default_rng as make\nvalue = make()\n",
        "from numpy import random as npr\nvalue = npr.default_rng()\n",
        "import numpy.random as npr\nvalue = npr.default_rng()\n",
        "import numpy\nvalue = numpy.random.default_rng()\n",
    ]
    for source in sources:
        assert _scan_rules(source) == [(2, "unseeded-generator", "<module>")]


def test_scanner_scopes_function_imports_and_parameters() -> None:
    prefix = (
        "def a():\n"
        "    from numpy.random import default_rng as make\n"
        "    return make()\n"
    )
    assert _scan_rules(
        prefix
        + "def b():\n"
        + "    from functools import partial as make\n"
        + "    return make(print)\n"
    ) == [(3, "unseeded-generator", "a")]
    assert _scan_rules(prefix + "def b(make):\n    return make()\n") == [
        (3, "unseeded-generator", "a")
    ]
    assert _scan_rules("from .numpy.random import default_rng\ndefault_rng()\n") == []


def test_scanner_ignores_comprehension_bindings() -> None:
    source = (
        "import numpy as np\n"
        "def f(items):\n"
        "    [np for np in items]\n"
        "    return np.random.default_rng()\n"
    )
    assert _scan_rules(source) == [(4, "unseeded-generator", "f")]


def test_scanner_prefers_a_numpy_import_for_a_duplicate_name() -> None:
    for source in (
        "import pathlib as np\nimport numpy as np\nnp.random.default_rng()\n",
        "import numpy as np\nimport pathlib as np\nnp.random.default_rng()\n",
    ):
        assert _scan_rules(source) == [(3, "unseeded-generator", "<module>")]


def test_scanner_shadowing_assignment_hides_an_import() -> None:
    source = (
        "from numpy.random import default_rng\n"
        "def f():\n"
        "    default_rng = object\n"
        "    return default_rng()\n"
    )
    assert _scan_rules(source) == []


def test_scanner_resolves_outer_function_imports_in_nested_functions() -> None:
    source = (
        "def outer():\n"
        "    from numpy.random import default_rng\n"
        "    def inner():\n"
        "        return default_rng()\n"
        "    return inner\n"
    )
    assert _scan_rules(source) == [(4, "unseeded-generator", "outer.inner")]


def test_scanner_flags_unseeded_generator_constructions() -> None:
    source = (
        "import numpy as np\n"
        "a = np.random.default_rng()\n"
        "b = np.random.default_rng(None)\n"
        "c = np.random.default_rng(seed=None)\n"
        "d = np.random.Generator()\n"
        "e = np.random.PCG64()\n"
        "f = np.random.SeedSequence()\n"
    )
    assert _scan_rules(source) == [
        (line, "unseeded-generator", "<module>") for line in range(2, 8)
    ]


def test_scanner_flags_literal_seeds() -> None:
    source = (
        "import numpy as np\n"
        "a = np.random.default_rng(0)\n"
        "b = np.random.default_rng(seed=42)\n"
        "c = np.random.PCG64(7)\n"
        "d = np.random.SeedSequence(42)\n"
        "e = np.random.default_rng(-1)\n"
    )
    assert _scan_rules(source) == [
        (line, "literal-seed", "<module>") for line in range(2, 7)
    ]


def test_scanner_flags_generators_in_function_and_lambda_defaults() -> None:
    source = (
        "import numpy as np\n"
        "def plain(rng=np.random.default_rng()):\n"
        "    return rng\n"
        "def keyword_only(*, rng=np.random.default_rng(0)):\n"
        "    return rng\n"
        "class Holder:\n"
        "    def method(self, rng=np.random.default_rng()):\n"
        "        return rng\n"
        "factory = lambda rng=np.random.default_rng(): rng\n"
    )
    assert _scan_rules(source) == [
        (2, "default-argument-generator", "plain"),
        (2, "unseeded-generator", "plain"),
        (4, "default-argument-generator", "keyword_only"),
        (4, "literal-seed", "keyword_only"),
        (7, "default-argument-generator", "Holder.method"),
        (7, "unseeded-generator", "Holder.method"),
        (9, "default-argument-generator", "<module>"),
        (9, "unseeded-generator", "<module>"),
    ]


def test_scanner_qualifies_nested_functions_by_dotted_name() -> None:
    source = (
        "import numpy as np\n"
        "def outer():\n"
        "    def inner():\n"
        "        return np.random.default_rng()\n"
        "    return inner\n"
    )
    assert _scan_rules(source) == [(4, "unseeded-generator", "outer.inner")]


def test_scanner_flags_process_global_numpy_random() -> None:
    source = (
        "import numpy as np\n"
        "from numpy import random as npr\n"
        "np.random.seed(0)\n"
        "np.random.shuffle(values)\n"
        "npr.standard_normal()\n"
        "state = np.random.get_state()\n"
        "np.random.set_state(state)\n"
    )
    assert _scan_rules(source) == [
        (line, "global-numpy-random", "<module>") for line in range(3, 8)
    ]


def test_scanner_flags_stdlib_random_imports() -> None:
    source = "import random\nfrom random import randrange\nimport random as rnd\n"
    assert _scan_rules(source) == [
        (1, "stdlib-random", "<module>"),
        (2, "stdlib-random", "<module>"),
        (3, "stdlib-random", "<module>"),
    ]


def test_scanner_flags_entropy_sources() -> None:
    source = (
        "import os\n"
        "import secrets\n"
        "import uuid\n"
        "from uuid import uuid4\n"
        "token = secrets.token_hex(8)\n"
        "raw = os.urandom(4)\n"
        "run_id = uuid.uuid4()\n"
        "other = uuid4()\n"
        "identifier = uuid.uuid1()\n"
    )
    assert _scan_rules(source) == [
        (line, "os-entropy", "<module>") for line in range(5, 10)
    ]


def test_scanner_accepts_seeded_generators_and_type_annotations() -> None:
    source = (
        "import numpy as np\n"
        "def make(seed: int) -> np.random.Generator:\n"
        "    return np.random.default_rng(seed)\n"
        "def pick(rng: np.random.Generator, values: list[int]) -> int:\n"
        "    return int(rng.integers(0, len(values)))\n"
        "def wrap(seed: int) -> np.random.Generator:\n"
        "    return np.random.Generator(np.random.PCG64(seed))\n"
    )
    assert _scan_rules(source) == []


def test_scanner_accepts_generators_outside_default_arguments() -> None:
    source = (
        "import numpy as np\n"
        "rng = np.random.default_rng(seed)\n"
        "def make(seed):\n"
        "    return np.random.default_rng(seed)\n"
        "def use(value, rng=None):\n"
        "    return value\n"
    )
    assert _scan_rules(source) == []


def test_scanner_accepts_entropy_modules_without_entropy_use() -> None:
    source = (
        "import os\n"
        "import secrets\n"
        "import uuid\n"
        "joined = os.path.join('a', 'b')\n"
        "identifier = uuid.UUID(int=0)\n"
    )
    assert _scan_rules(source) == []
