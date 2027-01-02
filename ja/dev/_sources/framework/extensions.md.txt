---
primary_layer: layer4
related_layers: [layer3]
page_type: guide
---

# フレームワークを拡張する

実行は、ランタイムを変更するのではなく、コンポーネントの{term}`ロール <role>`、コントローラー、遷移を実装することで拡張します。
このページでは拡張対象と、それぞれに必要な確認をまとめます。

## 拡張対象

| 対象 | 役割 | 公開API |
|---|---|---|
| 探索アルゴリズム | 候補を生成し、作業中のPopulationを更新する | `sl.algorithm.Algorithm.ask()` / `sl.algorithm.Algorithm.tell()` |
| 最適化戦略 | 候補、評価計画、{term}`フィードバック <feedback>`処理を{term}`提案 <propose>`する | `sl.strategy.OptimizationStrategy.propose()` / `apply_results()` |
| 初期化器 | ステップ0の候補行を作る | `sl.initializer.Initializer.initial_candidates()` |
| サロゲート / マネージャー / 獲得関数 | 予測とスコア計算を行う | `sl.surrogate.Surrogate`、`sl.surrogate.manager.SurrogateManager`、`sl.acquisition.AcquisitionFunction` |
| 演算子 | 交叉、変異、選択、修復、重複除去 | `sl.crossover.Crossover`、`sl.mutation.Mutation`、`sl.parent_selection.ParentSelection`、`sl.survivor_selection.SurvivorSelection` |
| 評価器 | 候補バッチを評価する | `sl.evaluator.Evaluator.evaluate_batch()` |
| 比較器 | Populationを順位付けし、2点を比較する | `sl.comparator.Comparator` |
| コントローラー | コミットステップごとにパラメータやコンポーネントの変更を決める | `sl.controller.Controller.decide()` |
| 遷移 | 置換の{term}`コミットポイント <commit point>`で処理を実行し、列を準備する | `Transition.apply()` |
| SearchSpace | genome{term}`表現 <representation>`とサービスを提供する | `SearchSpace` |

各対象については、対応する概念ページと[APIリファレンス](../api/index.md)の該当ページから始めてください。
具体的なコンポーネント例は[既存の契約に独自コンポーネントを追加する](../tutorials/custom_components.md)を参照してください。

## コンポーネントの規則

コンポーネントは`Component`を継承し、設定を通常の属性に保持します。
`rng`と`problem`は結び付けられた実行が供給し、代入や宣言はできません。
実行中に変更できる設定は`@runtime_parameters(...)`で宣言します。複数の値をまとめて更新するメソッドは`@updates(...)`で宣言します。
`sl.strategy.OptimizationStrategy.propose()`は新しい`Proposal`を返し、`sl.strategy.OptimizationStrategy.apply_results()`または`sl.algorithm.Algorithm.tell()`は渡された集団と配列を変更せずに次の`Population`を返します。
{term}`公開 <publication>`済み{term}`コレクション <collection>`への参照をステップをまたいで保持せず、ロールメソッドに渡された作業用コレクションを使います。

## コントローラーと遷移

`sl.controller.Controller.decide(state)`はコミット済みステップごとに1回実行され、`SetParameter(position, name, value)`や`ReplaceComponent(position, component, transition)`のようなコマンドを返します。
{term}`位置 <position>`には`Optimizer.describe()`が示す`"strategy.algorithm.crossover"`のようなパスを使います。

`Transition.apply(tctx)`は`tctx.population`、`tctx.archive`、`tctx.pareto_archive`に対して`add_columns()` / `drop_columns()`で列の追加や削除を準備でき、`EvaluateRows(candidate_ids)`をyieldしてコミットポイントでPopulationの行を真に評価させられます。
ランタイムはジェネレーターに`EvaluatedRows`を返します。
単純な関数には`Transition.from_function(fn)`、複数の遷移の合成には`Chain(*parts)`または`chain(*parts)`を使います。

## 確認チェックリスト

すべての拡張について、少なくとも次を確認します。

- 適切な基底クラスを継承し、必須キーワード引数を含むロールメソッドのシグネチャを保つ。
- 実行中の変更は`pending`、`runtime.request`、コントローラーを使う。結び付け済みコンポーネントへの外からの直接書き込みは拒否される。
- 文書化された形状を返し、公開済みコレクションを変更しない。
- 置換遷移は必要な列を準備し、拒否された変更が公開済みの状態をそのまま残す。
- 反復、非同期評価、`Runtime`コンテキストの終了が未解放リソースを残さない。
- 公開importはルートパッケージまたは公開名前空間から行い、非公開の`_`モジュールを使わない。
