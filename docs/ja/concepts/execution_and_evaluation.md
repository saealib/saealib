---
primary_layer: cross
related_layers: [layer2, layer3]
page_type: entry
---

# 実行と評価

Initializerがステップ0の候補を{term}`提案 <propose>`し、OptimizationStrategyが各ステップの流れを記述します。
Algorithmが候補を生成し、サロゲートを使う場合はSurrogateManagerとAcquisitionFunctionが予測とスコア計算を行い、Evaluatorが高コストな真の評価を実行します。
結果は作業中のPopulationとArchiveを更新し、Terminationが停止を求めるまで実行を繰り返します。

## Runtimeの流れ

次の図は、初期化から終了判定までのデータの流れを示します。
Surrogateを使わない構成では、予測とスコア計算の部分を省略できます。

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

各コンポーネントの{term}`ロール <role>`呼び出しとライフサイクルイベントは、ランタイムの`CallbackManager`で観測できます。
`runtime.request`、コントローラー、`pending`による構成変更は、次の{term}`コミットポイント <commit point>`で適用されます。

## コンポーネントの役割

| コンポーネント | 役割 |
|---|---|
| [Problem](problem_and_ranking/problem.md) | 目的関数、設計変数、探索範囲、制約、最適化方向を定義します。 |
| [sl.initializer.Initializer](execution_and_evaluation/initialization.md) | ステップ0の候補を提案します。 |
| [sl.algorithm.Algorithm](search_algorithms/algorithm.md) | `ask()`で候補を生成し、`tell()`で評価結果を集団へ反映します。 |
| [sl.strategy.OptimizationStrategy](execution_and_evaluation/strategies.md) | 各ステップの提案を作り、評価結果を適用します。 |
| [sl.surrogate.manager.SurrogateManager](surrogate_modeling/surrogate_manager.md) | Surrogateの学習と予測を調整します。 |
| [sl.surrogate.Surrogate](surrogate_modeling/surrogate.md) | 学習データから予測します。スコア計算の方法は持ちません。 |
| [sl.acquisition.AcquisitionFunction](surrogate_modeling/acquisition_functions.md) | 予測結果を候補選択用のスコアへ変換します。 |
| [sl.evaluator.Evaluator](execution_and_evaluation/evaluation.md) | 目的関数を逐次または並列に評価します。 |
| [Population](observation_and_state/population.md) | 評価済みの個体と集団のデータを保持します。 |
| [sl.termination.Termination](execution_and_evaluation/termination.md) | 世代処理を終了する条件を判定します。 |
| [CallbackManager](observation_and_state/callbacks.md) | 実行全体のイベントを観測し、記録します。 |

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} {fa}`play;sd-mr-1` 初期化（Initializer）
:link: execution_and_evaluation/initialization
:link-type: doc
初期候補を提案する方法を選びます。
:::

:::{grid-item-card} {fa}`microchip;sd-mr-1` Evaluator
:link: execution_and_evaluation/evaluation
:link-type: doc
目的関数の逐次評価と並列評価を実行します。
:::

:::{grid-item-card} {fa}`chess-knight;sd-mr-1` OptimizationStrategy
:link: execution_and_evaluation/strategies
:link-type: doc
候補生成、予測、評価計画、集団更新の流れを組み立てます。
:::

:::{grid-item-card} {fa}`stop;sd-mr-1` Termination
:link: execution_and_evaluation/termination
:link-type: doc
評価回数や世代数などの終了条件を組み合わせます。
:::

::::

```{toctree}
:hidden:

execution_and_evaluation/initialization
execution_and_evaluation/evaluation
execution_and_evaluation/strategies
execution_and_evaluation/termination
```
