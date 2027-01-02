---
primary_layer: cross
related_layers: []
page_type: entry
---

# saealib

saealib is a Python optimization library for objective functions whose evaluations take substantial time or cost.
It combines a model that approximates the objective from past evaluations with direct evaluation to reduce the number of expensive evaluations.

```{button-ref} getting_started/quickstart
:ref-type: doc
:color: primary
:shadow:
:class: sd-mr-2
```
```{button-ref} getting_started/what_is_saealib
:ref-type: doc
:color: secondary
:outline:
```

## Beta release

This `0.2.0b1` beta is installed as a pre-release. In a fresh environment, pin this beta first; an exact version installs without `--pre`:

```bash
pip install "saealib==0.2.0b1"
```

`pip install --pre saealib` installs the latest pre-release, but `--pre` also allows pre-releases of dependencies such as `scipy 2.0.0rc1`.

If 0.1.0 is already installed, upgrade it with:

```bash
pip install --upgrade "saealib==0.2.0b1"
# or follow the latest eligible pre-release (this also allows dependency pre-releases)
pip install --upgrade --pre saealib
```

The Fidelity planners (`sl.evaluation_planner.Fidelity` and `sl.evaluation_planner.FidelityPromotion`)
are refused before a run, and saving or resuming a run is not supported; `saealib --help`
lists only `run`, while `saealib resume --run ...` is still accepted and refused with the
same message. Public names and APIs
may change across beta releases. `max_fe` is a soft limit that a started step can exceed, while
`Problem.hard_max_fe` is a strict limit that is never exceeded. See the [migration guide](migration.md)
for changes from 0.1.0.

## Documentation

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} {fa}`flag;sd-mr-1` Getting started
:link: getting_started/index
:link-type: doc
Learn the common ways to get started.
:::
:::{grid-item-card} {fa}`book-open;sd-mr-1` Tutorials
:link: tutorials/index
:link-type: doc
Follow task-oriented procedures.
:::
:::{grid-item-card} {fa}`cubes;sd-mr-1` Optimization components
:link: concepts/index
:link-type: doc
Explore the pieces that make up an optimization.
:::
:::{grid-item-card} {fa}`sitemap;sd-mr-1` Framework
:link: framework/index
:link-type: doc
Explore components, the Runtime, controllers, and extension points.
:::
:::{grid-item-card} {fa}`diagram-project;sd-mr-1` Algorithms
:link: algorithms/index
:link-type: doc
Review algorithm configurations and sources.
:::
:::{grid-item-card} {fa}`code;sd-mr-1` API reference
:link: api/index
:link-type: doc
Browse the public API.
:::
:::{grid-item-card} {fa}`arrow-right-arrow-left;sd-mr-1` Migration guide
:link: migration
:link-type: doc
Map earlier names, arguments, and settings to the current API.
:::
:::{grid-item-card} {fa}`book;sd-mr-1` Glossary
:link: glossary
:link-type: doc
Look up words specific to saealib and its development.
:::
::::

## Minimal example

```python
import saealib as sl

result = sl.minimize(sl.benchmarks.rastrigin(n_var=10), max_fe=300, seed=0)
print(result.x, result.f)
```

Configure which components to use and how to combine them.
Configuration conflicts are validated before optimization starts.
See [What is saealib?](getting_started/what_is_saealib.md) and [Optimization components](concepts/index.md) for details.

Installation instructions are in [Installation](getting_started/installation.md), and implementation sources are listed in [References](references.md).

```{toctree}
:hidden:

getting_started/index
tutorials/index
concepts/index
framework/index
algorithms/index
migration
glossary
references
api/index
```
