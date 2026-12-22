---
primary_layer: layer4
related_layers: [layer3]
page_type: concept
---

# Runtime

`Optimizer.create_runtime()`は実行を準備し、`Runtime`を返します。
ランタイムは最適化を1ステップずつ進め、公開された観測、コールバック、結果を提供します。

## Runtimeの役割

`Runtime`は、オプティマイザーの実行用コピー、評価台帳、公開中の`OptimizationState`、コールバックマネージャーを所有します。
コンポーネントツリーを駆動します。ルートのOptimizerは戦略、初期化器、終了条件、比較器、子コンポーネントを持ち、ランタイムはロールメソッドを呼び出し、選択されたEvaluatorで提案を評価し、境界ごとに観測を公開します。

`Runtime`は、`step()`、`iterate()`、`run()`が前進を求めるまで何も評価しません。
リソースと結び付けを閉じるためにコンテキストマネージャーとして使います。

```python
import numpy as np
from saealib import GenerationEndEvent, LHSInitializer, Optimizer, Problem, max_fe

problem = Problem(
    lambda x: float(np.sum(np.asarray(x) ** 2)),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
)
optimizer = Optimizer(
    problem,
    initializer=LHSInitializer(8, 4),
    termination=max_fe(20),
)
seen = []
with optimizer.create_runtime(seed=0) as runtime:
    runtime.callbacks.register(GenerationEndEvent, lambda event: seen.append(event.ctx.gen))
    runtime.run()
    result = runtime.result()
print(result.fe, len(seen) > 0)
```

## ステップ、反復、実行、結果

| 呼び出し | 動作 |
|---|---|
| `runtime.step()` | 1ステップ進め、`StepStatus`（`ADVANCED`、`WAITING`、`FINISHED`）を返します。 |
| `runtime.iterate()` | 前進する各公開の`OptimizationState`観測を、実行終了まで返します。 |
| `runtime.run()` | 実行を終了まで進め、最後の観測を返します。 |
| `runtime.result()` | 最も外側の最適化、または引数で渡した長時間存続する最適化の現在の`Result`を返します。 |
| `runtime.close()` | 実行のリソースと結び付けを解放します。コンテキストマネージャーが呼びます。 |

`runtime.optimizer`は実行用に準備されたオプティマイザーのコピーです。`runtime.callbacks`は実行の`CallbackManager`です。`runtime.histories`は実行の記録済み履歴を返します。

## 構築時と利用時

`Optimizer.create_runtime(seed=..., evaluator=..., history_channels=..., on_rejection=...)`はオプティマイザーをコピーし、省略されたコンポーネントを組み込み構成と戦略の既定値から補い、`rng`と`problem`を結び付け、構成を検証します。
元のオプティマイザーは実行によって変更されません。シードは実行に属します。環境、コンポーネント構成、同じ入力と乱数ストリームに対する決定的な戦略が同じであり、評価結果と、その適用順序および適用のまとまりが同じ場合、同じシードを`create_runtime`（または`minimize`/`maximize`）に渡すと実行を再現できます。決定的な目的関数、直列評価、時間依存でない終了条件はこの条件を満たします。非同期評価の完了順、外部の非決定性、タイムアウトはシードで固定できず、現在のランタイムは非同期結果の適用順序とまとまりを記録・再生しません。コンポーネントに明示した`seed`は導出ストリームを置き換えるため、実行シードやbranchキーが変わっても同じ値を引きます。branchごとに独立したストリームが必要なら`seed`を省略してください。

`Optimizer.validate()`は準備されたコピーのERROR診断を整形して返し、`Optimizer.diagnose()`はすべての重大度の診断を返し、`Optimizer.describe()`は準備済みコンポーネントツリーを位置、クラス、親とともに列挙します。

## 実行中の構成変更

実行中の変更は、現在のステップが完了して次の提案が始まるまでのコミットポイントで適用されます。

- `runtime.request(SetParameter(position, name, value))`はパラメータ書き込みを予約します。
- `runtime.request(ReplaceComponent(position, component, transition=None))`は構造置換を予約します。`Transition`はPopulation、Archive、ParetoArchiveの列変更を準備し、`EvaluateRequest`でPopulationの行の真の評価を要求できます。
- `runtime.add_controller(controller)`は`Controller`を登録し、その`decide(state)`がコミット済みステップごとに`SetParameter`と`ReplaceComponent`コマンドを返します。組み込みコントローラーには`FixedSchedule`、`ThresholdController`、`SmoothedController`、`StagnationController`、`EpsilonSchedule`があります。
- `component.pending.name = value`と`del component.pending.name`は、結び付け済みコンポーネントの変更を保留または取消します。ルートでは`runtime.optimizer.pending.name`を使います。子では、対象パスを明示する位置付きコマンドを使います。

`on_rejection`は、コミットポイントで変更が拒否されたときの挙動を選びます。パラメータ値の適用中に送出された`ValidationError`は公開前の拒否として扱われ、対象コンポーネントのセッターとハンドラーが変更した属性とスロット（派生属性、差し替えられたインスタンス辞書、構築記録を含む）が復元されます。`"continue"`では警告を出し、公開済みの構成のまま次の試行を実行します。`"stop"`では`ReplacementRejectedError`を送出し、実行は引き続き利用できます。値の適用中に送出されたその他の例外や割込みは復元されず、実行を停止します。コンテナ内部の直接変更や実行外の状態は復元されません。

どの契約にも宣言されていないパラメータ書き込みは、コンポーネントのロールがその値を直接読む場合、バインディングバージョンを再公開せずに値を変えます。構造置換は新しいバインディングバージョンを公開し、構成が変わったときに`ConfigurationCommittedEvent`を発火します。
必要なPopulation列を欠く置換は拒否されることがあります。列を準備する遷移を使うか、`Population.add_columns()`で追加します。
ロールメソッドの外からコンポーネント属性へ直接代入すると、結び付け済みの間は拒否されます。`pending`またはコマンドを使ってください。

## コールバックと観測

`runtime.callbacks.register(EventType, handler)`は、`RunStartEvent`、`RunEndEvent`、`GenerationStartEvent`、`GenerationEndEvent`、`PostEvaluationEvent`、`PostEvaluationRequestEvent`、`ConfigurationCommittedEvent`などのライフサイクルイベントを受け取ります。
ハンドラーは`event.ctx`を持つイベントを受け取ります。`event.ctx`は`archive`、`comparator`、`n_obj`、`gen`、`fe`、`problem`、`population`を公開する読み取り専用の観測プロトコルです。
`state.population`、`state.archive`、`state.pareto_archive`のような観測フィールドは読み取り専用ビューです。配列は`get_array()`で読みます。
公開後は、ハンドラーの例外や`KeyboardInterrupt`がその公開の残りのハンドラーとイベントを実行した後に再送出され、公開済みの状態と実行の利用可能性は保たれます。後続の失敗は配信後にその例外へ付加され、ノートを付加できない場合は警告で報告されます。公開から配信完了まで最初のSIGINTは保留され、失敗は到着順に合流し、2回目のSIGINTは即座に中断します。クローズを要求したハンドラーは残りのハンドラーとイベントを停止し、公開前のイベントとロールメソッドの例外はフェイルファストのままです。詳細は[CallbackManager](../concepts/observation_and_state/callbacks.md)を参照してください。

## 関連ページ

観測フィールドは[OptimizationState](../concepts/observation_and_state/optimization_state.md)、戦略の提案は[OptimizationStrategy](../concepts/execution_and_evaluation/strategies.md)、拡張手順は[フレームワーク拡張](extensions.md)を参照してください。
公開型のimport経路は[APIリファレンス](../api/index.md)で確認します。

## 参照

- {py:class}`saealib.Runtime`
- {py:class}`saealib.Optimizer`
- {py:class}`saealib.SetParameter`
- {py:class}`saealib.ReplaceComponent`
- {py:class}`saealib.Controller`
- {py:class}`saealib.Transition`
