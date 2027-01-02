---
primary_layer: cross
related_layers: [layer2, layer3]
page_type: entry
---

# Execution and evaluation

The Initializer {term}`proposes <propose>` the candidates of step 0, and the OptimizationStrategy describes each step's {term}`flow <flow>`.
The Algorithm generates candidates, the SurrogateManager and AcquisitionFunction predict and score them when a surrogate is used, and the Evaluator performs the expensive true evaluation.
The results update the working Population and Archive, and the run repeats until Termination asks it to stop.

## Runtime flow

The diagram shows the data flow from initialization through the termination check.
A configuration without a Surrogate can omit prediction and scoring.

```{mermaid}
flowchart TD
    INIT["Initializer<br/>Propose initial candidates"] --> STEP
    subgraph STEP["OptimizationStrategy.propose() / apply_results()<br/>One step"]
        direction TB
        ASK["Algorithm.ask()<br/>Generate candidates"] --> PREDICT["SurrogateManager.predict()<br/>Predict"]
        PREDICT --> SCORE["AcquisitionFunction<br/>Score candidates"]
        SCORE --> SEL["EvaluationPlanner<br/>Select candidates for true evaluation"]
        SEL --> EVAL["Evaluator → Problem<br/>Expensive evaluation"]
        EVAL --> TELL["Algorithm.tell()<br/>Update population"]
    end
    STEP --> TERM{"Termination?"}
    TERM -- "No" --> STEP
    TERM -- "Yes" --> RESULT([Result])
    EVAL -- "Evaluated points" --> ARC[("Archive")]
    ARC -. "Training data" .-> PREDICT
```

Each component's {term}`role <role>` calls and lifecycle events are observable through the runtime's `CallbackManager`.
Configuration changes requested with `runtime.request`, controllers, or `pending` are applied at the next {term}`commit point <commit point>`.

## Component roles

| Component | Role |
|---|---|
| [Problem](problem_and_ranking/problem.md) | Defines the objective function, design variables, search bounds, constraints, and optimization direction. |
| [sl.initializer.Initializer](execution_and_evaluation/initialization.md) | Proposes the candidates of step 0. |
| [sl.algorithm.Algorithm](search_algorithms/algorithm.md) | Generates candidates with `ask()` and applies evaluation results to the population with `tell()`. |
| [sl.strategy.OptimizationStrategy](execution_and_evaluation/strategies.md) | Builds each step's proposal and applies evaluation results. |
| [sl.surrogate.manager.SurrogateManager](surrogate_modeling/surrogate_manager.md) | Coordinates Surrogate training and prediction. |
| [sl.surrogate.Surrogate](surrogate_modeling/surrogate.md) | Predicts from training data; it does not define scoring. |
| [sl.acquisition.AcquisitionFunction](surrogate_modeling/acquisition_functions.md) | Converts predictions into scores for candidate selection. |
| [sl.evaluator.Evaluator](execution_and_evaluation/evaluation.md) | Evaluates the objective function sequentially or in parallel. |
| [Population](observation_and_state/population.md) | Holds evaluated individuals and population data. |
| [sl.termination.Termination](execution_and_evaluation/termination.md) | Determines when generation processing ends. |
| [CallbackManager](observation_and_state/callbacks.md) | Observes and records events from the run. |

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} {fa}`play;sd-mr-1` Initialization (Initializer)
:link: execution_and_evaluation/initialization
:link-type: doc
Choose how to propose the initial candidates.
:::

:::{grid-item-card} {fa}`microchip;sd-mr-1` Evaluator
:link: execution_and_evaluation/evaluation
:link-type: doc
Run sequential and parallel objective evaluations.
:::

:::{grid-item-card} {fa}`chess-knight;sd-mr-1` OptimizationStrategy
:link: execution_and_evaluation/strategies
:link-type: doc
Assemble candidate generation, prediction, evaluation planning, and population updates.
:::

:::{grid-item-card} {fa}`stop;sd-mr-1` Termination
:link: execution_and_evaluation/termination
:link-type: doc
Combine stopping conditions such as evaluation and generation limits.
:::

::::

```{toctree}
:hidden:

execution_and_evaluation/initialization
execution_and_evaluation/evaluation
execution_and_evaluation/strategies
execution_and_evaluation/termination
```
