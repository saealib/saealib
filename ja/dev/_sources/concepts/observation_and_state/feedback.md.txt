---
primary_layer: layer4
related_layers: [layer2, layer3]
page_type: concept
---

# フィードバック

{term}`フィードバック <feedback>`は、候補に対応する{term}`観測 <observation>`をアルゴリズムが利用できる形で渡す値です。
行位置を前提にせず、候補IDでレコードを対応付け、各行の出所と評価済みマスクを保持します。

## Feedbackの役割

`sl.feedback.FeedbackBuilder`は、{term}`提案 <propose>`の候補、サロゲート予測（存在する場合）、真の評価結果（存在する場合）から`FeedbackResult`を構築します。
候補の{term}`表現 <representation>`を生成したり目的関数を再評価したりせず、アルゴリズムの`tell()`呼び出しが消費する値を選択して実体化します。

構築の境界は次のとおりです。

```python
build(
    candidates,
    prediction,
    evaluation,
    evaluated_indices,
    problem=None,
    *,
    population,
    comparator,
) -> FeedbackResult
```

`candidates`は候補IDを持ち、`evaluation`は独自の候補IDと真の値を持ち、`evaluated_indices`は真の結果を持つ行を指定します。`population`と`comparator`は、フォールバックが必要なときにビルダーが作業{term}`コレクション <collection>`と有効な比較器へアクセスするために渡されます。

## FeedbackResult

`FeedbackResult`は`sl.algorithm.Algorithm.tell()`に渡される密な値です。
各行は`candidate_ids`で識別され、IDは一意で、`f`、`g`、`cv`、`evaluated_mask`、`source`、`artifacts`は同じ行数と形状の規則に従います。
`evaluated_mask`は評価が完了した行を示し、`source`は各行の目的値の出所コードを記録するため、後続のアルゴリズムや学習データが真値、予測値、補完値を区別できます。

| フィールド | 保持する情報 |
|---|---|
| `candidate_ids` | 各行の一意な候補ID |
| `f` | 目的値。形状`(n, n_obj)` |
| `g` | 生の制約値。任意 |
| `cv` | 集約制約違反。任意 |
| `evaluated_mask` | 真の評価を持つ行のboolマスク |
| `source` | 行に対応する目的値の出所コード |
| `artifacts` | フィードバックとともに運ぶ任意の行配列 |

## 真値、予測値、混合、空のフィードバック

`sl.feedback.TrueOnly`は真の評価で完了した行だけを返します。
`+inf`または`-inf`を返す真の評価も値として扱われます。`sl.feedback.TrueOnly`と`sl.feedback.Mixed`はその行を`evaluated_mask`がtrue、出所が真の値として保持し、真の値を利用できなくするのはNaNだけです。
`sl.feedback.Predicted`は候補全体に目的の{term}`予測量 <predicted quantity>`を返し、各行の`evaluated_mask`はfalseです。予測に`"objective"`予測量が必要です。サロゲートがラベル、順位、制約値を予測する構成では、実行の開始時に拒否されます。
`sl.feedback.Mixed`は真の評価を優先し、残りの行を目的予測で補います。無限大の予測は利用できない値のままなので`sl.feedback.Mixed`は使いません。`sl.feedback.Predicted`は予測値をそのまま返します。
サロゲートが目的値以外を予測する場合、ビルダーが受け取る予測に`"objective"`予測量はありません。このとき`sl.strategy.IndividualBased`は、値を持つ行だけを`sl.algorithm.Algorithm.tell()`へ渡し、評価した行がなければ呼び出しません。
`sl.algorithm.PSO`には、どの戦略とビルダーでも、すべての粒子の行を渡します。ビルダーが値を返さなかった粒子の行は、`f`と`g`がNaN、`cv`が無限大です（[sl.algorithm.Algorithm](../search_algorithms/algorithm.md)を参照）。
このようなサロゲートでは、`sl.algorithm.Pymoo`と`sl.algorithm.DeapGenerateUpdate`は、`allow_partial_tell=True`でない限り全候補の評価を必要とするため、評価しない候補が残る計画は拒否されます。DEAPの`cma.Strategy`と`cma.StrategyOnePlusLambda`は候補数が固定されています。組み込みの評価plannerとサロゲートマネージャを使う場合、`create_runtime()`が評価の前に構成を拒否し、実行中の変更は適用時に拒否します。それ以外では、候補が決まった時点で`ConfigurationError`を送出します。このとき初期点の評価は済んでいますが、その世代の候補はまだ評価していません。
`evaluation_planner`を明示すると`evaluation_ratio`より優先されるため、`evaluation_ratio=1.0`にしても全候補の評価にはなりません。その場合は`sl.evaluation_planner.EvaluateAll()`を使います。アルゴリズムの`allow_partial_tell=True`や`sl.feedback.ComparatorWorstFallback()`でも拒否を避けられます。
`sl.feedback.NoFeedback`は空のフィードバック結果を返します。
`sl.feedback.ComparatorWorstFallback`は別のビルダーを包み、不足する行を比較器から見たPopulationの有限な最悪目的値で埋めます。目的値が有限でないPopulationの行は使いません。埋めた行をフィードバックのartifactsの非公開の真偽値マスクに記録し、制約を予測しない場合も、その記録行だけが1回だけ違反量の下限を受けます。マスクは後へ渡さず、補完行の制約値の出所は未記録のままです。詳しくは[制約](../problem_and_ranking/constraints.md)を参照してください。

これらは利用可能な観測を選択して1つの`FeedbackResult`へ配置する方針であり、どの値が正しいかを判定する機能ではありません。
`true`、`surrogate`、`human`、`simulator`などの出所は観測側に残るため、後続の契約や学習データが利用条件を検証できます。

## 方針

`SelectionPolicy`は同じ量に対する競合レコードを、出所の優先度、{term}`忠実度 <fidelity>`、順序、状態、バッチ位置で順序付けます。
`FallbackPolicy`は利用できる観測がない候補の値、出所ラベル、評価済みマスクを決めます。

## 不変条件

`FeedbackResult`の候補IDは一意で、すべての配列にわたって整合しています。行がずれた結果を返すビルダーは`ValidationError`を送出します。
観測側で同じ候補IDの繰り返し観測を禁止せず、要求された量と提供された量を区別し、値の出所を失わないようにします。
Runtimeは、実行が進む間に同じ評価結果が二度適用されるのを防ぎます。

## Feedbackの拡張

Feedback方針を追加する場合は、`sl.feedback.FeedbackBuilder`を継承して`build()`を実装するか、`sl.feedback.ComparatorWorstFallback`で既存ビルダーを合成します。
値を選択するときは観測の出所と評価済みマスクを保持します。
非同期の適用境界については[Runtime](../../framework/runtime.md)を参照してください。
公開インポートパスは[APIリファレンス](../../api/feedback.md)を参照してください。

## 関連コンポーネント

- [sl.algorithm.Algorithm](../search_algorithms/algorithm.md)：フィードバックを`tell()`で消費します。
- [sl.evaluator.Evaluator](../execution_and_evaluation/evaluation.md)：評価結果を生成します。
- [OptimizationState](optimization_state.md)：実行状態を保持します。
- [strategies](../execution_and_evaluation/strategies.md)：ステップが使うフィードバックビルダーを選択します。

## 参照

- {py:class}`saealib.FeedbackResult`
- {py:class}`sl.feedback.FeedbackBuilder`
- {py:class}`saealib.feedback.TrueOnly`
- {py:class}`saealib.feedback.Predicted`
- {py:class}`saealib.feedback.Mixed`
- {py:class}`sl.feedback.NoFeedback`
- {py:class}`sl.feedback.ComparatorWorstFallback`
- {py:class}`saealib.feedback.SelectionPolicy`
- {py:class}`saealib.feedback.FallbackPolicy`
