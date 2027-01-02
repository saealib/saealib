---
primary_layer: layer4
related_layers: [layer3]
page_type: entry
---

# Framework

saealibのフレームワークは、`Optimizer`のコンポーネントツリーから実行を作り、`Runtime`で進めます。
コンポーネントは子を通常の属性として保持し、ランタイムが各コンポーネントに乱数ストリームと問題を結び付け、構成を準備し、ステップ間の{term}`コミットポイント <commit point>`で要求された変更を適用します。

## 概念ページ

コンポーネントは`Component`を継承し、基底クラスの{term}`ロール <role>`メソッドを実装します。
`rng`、`problem`、`pending`、`progress`、`shared`、`archives`は予約済み属性で、実行が供給します。
ランタイムは1ステップずつ実行し、`OptimizationState`の{term}`観測 <observation>`を公開し、次のコミットポイント向けに登録されたコマンド、コントローラー、遷移を評価します。

次のページで、拡張時に必要な概念を責務ごとに説明します。

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} {fa}`puzzle-piece;sd-mr-1` Component
:link: component
:link-type: doc
コンポーネント基底クラス、ロール、実行時パラメータ、{term}`保留中の変更 <pending>`。
:::

:::{grid-item-card} {fa}`microchip;sd-mr-1` Runtime
:link: runtime
:link-type: doc
Runtimeのステップ、観測、コールバック、コントローラー、コミットコマンド。
:::

:::{grid-item-card} {fa}`gear;sd-mr-1` 拡張
:link: extensions
:link-type: doc
独自コンポーネント、コマンド、遷移の実装方法。
:::

:::{grid-item-card} {fa}`square-root-variable;sd-mr-1` SearchSpace
:link: ../concepts/problem_and_ranking/search_space
:link-type: doc
候補{term}`表現 <representation>`、サービス、FeatureEncoderの境界。
:::

:::{grid-item-card} {fa}`comment-dots;sd-mr-1` Feedback
:link: ../concepts/observation_and_state/feedback
:link-type: doc
候補ID、観測、真値と予測の対応。
:::

:::{grid-item-card} {fa}`database;sd-mr-1` OptimizationState
:link: ../concepts/observation_and_state/optimization_state
:link-type: doc
各ステップで{term}`公開 <publication>`される観測と確認に必要な値。
:::

::::

## 実行フロー

`Optimizer.create_runtime()`はオプティマイザーをコピーして準備し、省略されたコンポーネントを補完して`Runtime`を返します。
各`step()`は1回の{term}`提案 <propose>`と評価のサイクルを進めます。`iterate()`は前進する各観測を返し、`run()`は終了まで進め、`result()`は`Result`を返します。
ステップ間のコミットポイントは、パラメータ書き込み、コンポーネント置換、コントローラー、置換時の遷移を適用し、構成が変われば{term}`バインディング <binding>`バージョンを公開します。

状態境界は[OptimizationState](../concepts/observation_and_state/optimization_state.md)と[Runtime](runtime.md)で、候補表現と観測の境界は[SearchSpace](../concepts/problem_and_ranking/search_space.md)と[Feedback](../concepts/observation_and_state/feedback.md)で説明します。

## 拡張経路

既存の組み込みコンポーネントの振る舞いだけを差し替える場合は、対応する概念ページを選びます。
新しいロールの振る舞い、コンポーネント、探索空間、コントローラー、遷移が必要な場合は[フレームワーク拡張](extensions.md)を参照してください。
公開型のimport経路は[APIリファレンス](../api/index.md)で確認します。

```{toctree}
:hidden:

component
runtime
extensions
```
