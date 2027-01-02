---
primary_layer: layer2
related_layers: [layer3]
page_type: concept
---

# CallbackManager

`Runtime`は、実行の進捗を外部へ通知する`CallbackManager`を公開します。
CallbackManagerは、ログ記録、収束履歴の収集、条件付きの判断などの観測をサポートします。
イベントは実行境界を観測するものであり、イベントのフィールドを変更しても実行の入力は変わりません。

## CallbackManagerの役割

`CallbackManager`は、イベント型ごとにハンドラーのリストを保持します。

| メソッド | 説明 |
|---|---|
| `register(event_type, func)` | イベント型`event_type`のイベントが発生するたびに呼び出す`func(event)`を登録します |
| `dispatch(event)` | 登録順に、登録されたすべてのハンドラーを呼び出します |
| `unregister(event_type, func)` | 登録されたハンドラーを削除します |
| `replace(event_type, old, new)` | 登録されたハンドラーを別のハンドラーに置き換えます |

イベントの`ctx`は、`archive`、`comparator`、`n_obj`、`gen`、`fe`、`problem`、`population`などを公開する読み取り専用の{term}`観測 <observation>`プロトコルです。
ランタイムイベントでは実体が`OptimizationState`です。
{term}`公開 <publication>`された{term}`コレクション <collection>`は読み取り専用ビューです。`ctx.population`、`ctx.archive`、`ctx.pareto_archive`は要素代入と反復を拒否し、`get_array()`が返す配列も読み取り専用です。
`ctx`は読み取り専用として扱い、振る舞いを変えるには`with_post`、コントローラー、`pending`、`runtime.request`を使います。

## 利用可能なイベント一覧

| イベント | 発火する時点 | 主なフィールド |
|---|---|---|
| `RunStartEvent` | 実行開始時に1回 | — |
| `RunEndEvent` | 実行終了時に1回 | — |
| `GenerationStartEvent` | 各世代の開始時 | — |
| `GenerationEndEvent` | 各世代の終了時 | — |
| `SurrogateStartEvent` / `SurrogateEndEvent` | サロゲートによるスコアリングの前後 | `offspring` |
| `AcquisitionStartEvent` / `AcquisitionEndEvent` | 獲得関数のスコアリングの前後 | 開始時は`offspring`、終了時は`offspring`と`result` |
| `PostCrossoverEvent` | 交叉の後、修復の前 | `candidates` |
| `PostMutationEvent` | 変異の後、修復の前 | `candidates` |
| `PostAskEvent` | `ask()`全体（交叉と変異）の後 | `candidates` |
| `PostSurrogateFitEvent` | サロゲートのfit後 | `surrogate`、任意で`train_x`と`train_f` |
| `PostEvaluationEvent` | 評価計画ごとに1回、選択された候補の真の評価後。{term}`コミットポイント <commit point>`で遷移が要求した評価では代わりに`PostEvaluationRequestEvent`が発火します | `offspring`、任意で`request_id`、`candidate_ids`、`status` |
| `PostEvaluationRequestEvent` | 結果が計上される各評価リクエストごとに1回。初期評価や遷移のリクエストも含みます | `request_id`、`candidate_ids`、`size`、`status`、`origin_kind` |
| `InitialEvaluationStartEvent` | 初期サンプリングと修復の後、初期評価前 | `candidates_x` |
| `InitialEvaluationEndEvent` | 初期評価後、archiveのソート前 | `archive` |
| `ConfigurationCommittedEvent` | {term}`バインディング <binding>`バージョンを上げる公開の後 | `version`、`changes` |
| `RoleCallEvent` | 結び付け済みコンポーネントの{term}`ロール <role>`メソッド呼び出しの前後 | `position`、`role`、`method`、`phase`、`inputs`、`output`、`component`、`progress` |

`PostEvaluationRequestEvent`は確認された各評価リクエストを、リクエストID、候補ID、件数、状態、`origin_kind`（{term}`フロー <flow>`のリクエストは`0`、遷移のリクエストは`1`）とともに報告します。
`ConfigurationCommittedEvent.changes`は置き換えられた{term}`位置 <position>`ごとの`ConfigurationChange(slot, previous, current, source, position)`を保持します。
構成が変わらないコミットポイントは何も公開せず、構成イベントも発火しません。

`RunStartEvent`と`RunEndEvent`は実行ごとに1回発火します。
`InitialEvaluationStartEvent`と`InitialEvaluationEndEvent`は、初期候補の評価が必要なとき、その前後に1回ずつ発火します。
戦略を回す各ステップでは、{term}`提案 <propose>`前に`GenerationStartEvent`、公開後に`GenerationEndEvent`が1回ずつ発火します。`sl.strategy.Direct`、`sl.strategy.SteadyState`、`sl.strategy.IndividualBased`、`sl.strategy.PreSelection`は1ステップで数える世代を1つ進め、`sl.strategy.GenerationBased(gen_ctrl)`は1ステップで`gen_ctrl + 1`世代を進めますが、どちらのイベントも1ステップに1回だけ発火します。
`sl.strategy.Direct`と`sl.strategy.SteadyState`はサロゲートと獲得関数のイベントを発火しません。
`sl.strategy.IndividualBased`と`sl.strategy.PreSelection`は`PostSurrogateFitEvent`をステップごとに1回、`SurrogateStartEvent`と`SurrogateEndEvent`をサロゲート予測ごとに1回、`AcquisitionStartEvent`と`AcquisitionEndEvent`を獲得関数の評価ごとに1回発火します。
`sl.strategy.GenerationBased(gen_ctrl)`は`gen_ctrl > 0`のときステップごとに1回フィットし、内側の`gen_ctrl`世代それぞれで予測と獲得関数の評価を1回行い、最後の世代を予測または採点する場合はもう1回行います。`gen_ctrl = 0`のときは、Planner、{term}`フィードバック <feedback>`ビルダー、または精度計測が必要とする場合だけフィット・予測・採点します。予測の中で再フィットする場合も`PostSurrogateFitEvent`が発火します。
`PostAskEvent`は密な`x`候補を返す`sl.algorithm.Algorithm.ask()`呼び出しごとに1回発火するため、`sl.strategy.GenerationBased(gen_ctrl)`では1ステップに`gen_ctrl + 1`回発火します。`PostCrossoverEvent`と`PostMutationEvent`は交叉または変異の呼び出しごとに1回発火するため、`sl.algorithm.GA`では`PostAskEvent`とともに発火し、`sl.algorithm.PSO`では`PostAskEvent`だけが発火します。
`PostEvaluationEvent`は公開された評価計画ごとに1回発火し、遷移が要求する評価では発火しません。`PostEvaluationRequestEvent`は、初期リクエストと遷移リクエストを含む計上対象の評価リクエストごとに1回発火します。
`ConfigurationCommittedEvent`は構成を変える公開のときだけ発火し、`RoleCallEvent`は観測対象のロールメソッド呼び出しの前後に1回ずつ発火します。
`RoleCallEvent`通知は最外側のステップがコミットするまでキューに置かれるため、失敗して再試行されたステップでは、失敗前に評価された行に対する`violation_aggregator`の呼び出し自体は行われますが、その`RoleCallEvent`通知は{term}`配信 <delivery>`されません。
`RoleCallEvent.progress`はイベントを作った時点のコンポーネントの最適化の`Progress`を保持するため、キューに入った通知や`solve()`または`branch()`の写しも呼び出し時のカウンターを持ちます。まだ始まっていない最適化の呼び出しでは`None`です。

## ハンドラーの失敗とクローズ

公開後に配信されるイベントは、ハンドラーが失敗しても順序を保ちます。
対象は、世代の公開、初期公開、親より先の子の公開イベント、コミットポイントの評価リクエストイベントと`ConfigurationCommittedEvent`、キューに入った`RoleCallEvent`通知、実行の終了です。
ハンドラーが例外または`KeyboardInterrupt`を送出しても、同じイベントの後続ハンドラーとその一連の残りのイベントはすべて実行され、その後に最初の例外がそのまま再送出されます。
後続の失敗は配信中に集めておき、配信後に最初の例外へノートとして付加されます（Python 3.10では`__notes__`）。最初の例外がノートを保持できない場合は`RuntimeWarning`で後続の失敗を報告します。その警告も、警告が例外化された場合も、最初の例外を置き換えず配信を止めません。`SystemExit`と`GeneratorExit`は即座に伝播します。
公開済みの状態は保持され、実行は引き続き利用でき、次の`step()`が先へ進みます。
配信中の登録変更は`CallbackManager.dispatch(event)`の直接呼び出しと同じように後続ハンドラーへ反映され、順番が来る前に登録解除されたハンドラーは呼ばれません。

公開とそのイベントの配信中（構成の公開と単独の実行終了を含む）は、既定のSIGINTハンドラーが保留されます。最初のSIGINTは配信順に失敗列へ加わり、2回目のSIGINTは即座に中断し、ハンドラーは失敗を送出する前に復元されます。独自のSIGINTハンドラーは変更されません。

ハンドラーが`runtime.close()`を呼ぶと、そのイベントの後続ハンドラーと残りのイベントは実行されません。通常の最初の失敗がある場合、呼び出し元はその失敗を原因とする`runtime_closed`を受け取ります。最初の失敗が`KeyboardInterrupt`（保留されたSIGINTを含む）の場合は実行を閉じますが、`runtime_closed`ではなく割込みがそのまま伝播します。
公開前に送られるイベント（{term}`試行 <trial>`中の翻訳済みロールイベント、試行前の世代開始、初期公開前の初期評価リクエストなど）とロールメソッドが送出した例外は、従来どおりフェイルファストです。試行はロールバックされ、初期リクエストのハンドラー失敗は致命的のままです。
遷移が評価の後に失敗した場合、呼び出し元は遷移の例外を受け取り、その評価に対する`PostEvaluationRequestEvent`ハンドラーの失敗は`RuntimeWarning`で報告されます。
`CallbackManager.dispatch(event)`の直接呼び出しも最初のハンドラー例外で停止します。

## 既定のログ出力

`Optimizer.create_runtime()`は実行のコールバックマネージャーに`logging_generation`を`GenerationStartEvent`へ登録します。
標準ライブラリの`logging`モジュールを設定すると、世代ごとの進捗（評価回数、最良目的値、または多目的の場合は第一フロントのサイズと範囲）がログに出力されます。

## カスタムハンドラーの登録と収束履歴の記録

任意のハンドラーは`runtime.callbacks.register(EventType, handler)`で登録します。
収束履歴を記録するには、クロージャでリストを蓄積するハンドラーを登録します。

```python
import saealib as sl
import numpy as np

problem = sl.Problem(
    lambda x: np.array([x[0], 1.0 - x[0]]),
    dim=2,
    n_obj=2,
    direction=np.array([-1.0, -1.0]),
    lb=[0.0, 0.0],
    ub=[1.0, 1.0],
)
optimizer = sl.Optimizer(problem, termination=sl.max_fe(20))

history = []


def record_best(event):
    f = event.ctx.archive.get_array("f")
    history.append(float(f[:, 0].min()))


with optimizer.create_runtime(seed=0) as runtime:
    runtime.callbacks.register(sl.GenerationEndEvent, record_best)
    runtime.run()
print(len(history) > 0)
```

## ハイパーボリュームの追跡

`logging_generation_hv(reference_point)`は、指定したreference pointに対する第一フロントのhypervolumeを世代ごとにログへ出力するハンドラーを返します。INFOログが無効なときは何もしません。有効なときは参照点の形状が`(n_obj,)`である必要があり（1目的ではスカラーまたは0次元配列も受理します）、別の形状は両方の形状を示す`ValidationError`になります。

```python
import saealib as sl
import numpy as np

problem = sl.Problem(
    lambda x: np.array([x[0], 1.0 - x[0]]),
    dim=1,
    n_obj=2,
    direction=np.array([-1.0, -1.0]),
    lb=[0.0],
    ub=[1.0],
)
optimizer = sl.Optimizer(problem, termination=sl.max_fe(20))

with optimizer.create_runtime(seed=0) as runtime:
    runtime.callbacks.register(
        sl.GenerationStartEvent,
        sl.logging_generation_hv(reference_point=np.array([1.1, 1.1])),
    )
    runtime.run()
```

## 既定ハンドラーの差し替え

自動登録された`logging_generation`は`unregister(event_type, func)`で削除でき、`replace(event_type, old, new)`で別のハンドラーに置き換えられます。

```python
import saealib as sl
import numpy as np

problem = sl.Problem(
    lambda x: np.array([x[0], 1.0 - x[0]]),
    dim=1,
    n_obj=2,
    direction=np.array([-1.0, -1.0]),
    lb=[0.0],
    ub=[1.0],
)
optimizer = sl.Optimizer(problem, termination=sl.max_fe(20))

with optimizer.create_runtime(seed=0) as runtime:
    runtime.callbacks.unregister(sl.GenerationStartEvent, sl.logging_generation)
    runtime.run()
```

## candidatesフィールドは観測専用

`PostCrossoverEvent`/`PostMutationEvent`/`PostAskEvent`の`candidates`フィールドは、その境界時点の候補を表す読み取り専用の配列ビューです。
ハンドラー内で再代入しても（`event.candidates = new_array`）アルゴリズムの出力には影響せず、インプレースの変更（`event.candidates[:] = ...`）は配列が読み取り専用のため`ValueError`になります。

候補配列そのものを差し替えたい場合は、`CallbackManager`ではなく[sl.crossover.Crossover](../search_algorithms/crossover.md)/[sl.mutation.Mutation](../search_algorithms/mutation.md)の`with_post(fn)`を使ってください。
`CallbackManager`は設計上、観測（ログ、記録、条件付きの分岐判断）のための仕組みであり、アルゴリズムのデータを書き換える手段ではありません。

## 実行時の構成切り替え

`Event`は観測用であり、コールバックのクロージャから`Optimizer`の内部を直接変更するのは標準的な手順ではありません。
データフローを変えるには`with_post()`または`with_post_fit()`を使い、実行構成は`runtime.request(SetParameter(...))`、`runtime.request(ReplaceComponent(...))`、または`runtime.add_controller()`で変更します。
変更は次のコミットポイントで適用され、新しいバインディングバージョンを公開するときに`ConfigurationCommittedEvent`を発火します。
コールバックハンドラーはランタイムコマンドを返せません。条件付きの構成変更には別のコントローラーを登録します。

## CallbackManagerとコントローラーの使い分け

| 観点 | CallbackManager | コントローラー / `iterate()` |
|---|---|---|
| 呼び出しの粒度 | 特定のイベントが発生したとき | コミット済みステップごとに1回（ホスト側の`for`ループまたは`sl.controller.Controller.decide`） |
| 主な用途 | ログ、観測、条件付きの副作用 | 構成への介入（例：サロゲート精度に基づくコンポーネントの切り替え） |
| `run()`との関係 | `run()`と`iterate()`のどちらでも動作 | 実行が進む間にコミットポイントで適用 |

[Surrogate accuracy evaluation and dynamic switching](../surrogate_modeling/surrogate_switching.md)のコントローラークラスはランタイムに登録して使います。

## チェックポイントコールバック

`CheckpointCallback`は互換性のために公開されていますが、現在のランタイムは実行の保存と再開に対応しておらず、構築すると`ConfigurationError`を送出します。
再現性と現在のチェックポイント対応は[チェックポイント](../../tutorials/checkpoint.md)を参照してください。

## 関連コンポーネント

- [Extension guidelines](../extension_guidelines.md)：`with_post`形式のフックやコントローラーを使う場面
- [sl.crossover.Crossover](../search_algorithms/crossover.md) / [sl.mutation.Mutation](../search_algorithms/mutation.md)：候補配列を差し替える実際の手段
- [strategies](../execution_and_evaluation/strategies.md)：提案と結果適用のロール
- [Surrogate accuracy evaluation and dynamic switching](../surrogate_modeling/surrogate_switching.md)：コントローラーによる動的な切り替え
- [Checkpointing](../../tutorials/checkpoint.md)：チェックポイントの対応状況と再現性

## 参照

- {py:class}`saealib.CallbackManager`
- {py:class}`saealib.RunStartEvent`
- {py:class}`saealib.RunEndEvent`
- {py:class}`saealib.GenerationStartEvent`
- {py:class}`saealib.GenerationEndEvent`
- {py:class}`saealib.AcquisitionStartEvent`
- {py:class}`saealib.AcquisitionEndEvent`
- {py:class}`saealib.PostSurrogateFitEvent`
- {py:class}`saealib.PostEvaluationEvent`
- {py:class}`saealib.PostEvaluationRequestEvent`
- {py:class}`saealib.ConfigurationCommittedEvent`
- {py:class}`saealib.InitialEvaluationStartEvent`
- {py:class}`saealib.InitialEvaluationEndEvent`
- {py:func}`saealib.logging_generation`
- {py:func}`saealib.logging_generation_hv`
- {py:class}`saealib.CheckpointCallback`
