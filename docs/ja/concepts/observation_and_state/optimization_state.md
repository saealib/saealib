---
primary_layer: layer4
related_layers: [layer3]
page_type: concept
---

# OptimizationState

`OptimizationState`は、`Runtime`がステップ後に公開する読み取り専用の{term}`観測 <observation>`です。
実行のカウンター、作業{term}`コレクション <collection>`、問題のビュー、比較器、診断用のメタデータを保持し、コールバック、終了条件、コントローラーが利用します。

## OptimizationStateの役割

`OptimizationState`は、`Runtime.iterate()`や`Runtime.run()`を通じて得られるスナップショットです。
すべての属性は読み取り専用で、フィールドへの代入や削除は`AttributeError`になります。`population`、`archive`、`pareto_archive`、`archives`の値のようなコレクションも読み取り専用ビューであり、配列は`get_array()`で読みます。`archives`はライブラリの`main`、`pareto`、`evaluations`とその最適化が宣言した手法のアーカイブを公開し、スナップショットは凍結した行と配列を保持します。
コンポーネントは状態全体を変更可能なストアとして受け取りません。戦略は作業用PopulationとArchiveを引数として受け取り、コントローラーはコマンドを決めるためだけに観測を受け取ります。

Runtimeは各{term}`公開 <publication>`境界で新しい観測を作ります。現在の観測を`x`、`f`、`fe`、`gen`、`history`、`ctx`を持つ`Result`に変換するには`runtime.result()`を使います。

## OptimizationStateが保持する値

| 値 | 内容 |
|---|---|
| `step` | 最後に公開されたステップ番号 |
| `gen` | 実行が数えた世代数 |
| `fe` | 公開時に問題へ計上された行数 |
| `remaining_fe` | 問題チェーンの残り予算の最小値、なければ`None` |
| `decision_count` | これまでに公開された評価計画数 |
| `population` | 現在の`Population`の読み取り専用ビュー |
| `archive` | 評価済み解の`Archive`の読み取り専用ビュー |
| `pareto_archive` | ParetoArchiveの読み取り専用ビュー |
| `archives` | 名前付きアーカイブ（`main`、`pareto`、`evaluations`と宣言された手法のアーカイブ）の読み取り専用マップ |
| `problem` | 読み取り専用の`ProblemView`。目的評価の直接入口は拒否され、制約は読み取り専用参照です |
| `direction` | 読み取り専用の目的方向配列 |
| `n_obj` | 目的数 |
| `comparator` | 最適化向けに解決された`sl.comparator.Comparator` |
| `tree` | 最適化の読み取り専用コンポーネントツリー |
| `surrogate_accuracy` | コンポーネント{term}`位置 <position>`から報告精度への読み取り専用マップ |
| `key` | 最適化のbranch/solveキー、なければ`None` |
| `position` | 実行内での最適化の型付き位置 |
| `seed` | 不変のシードビュー |
| `entropy` | 実行のストリーム表のルートエントロピー |
| `derivation_version` | 乱数ストリームの導出の版 |
| `explicit_seeds` | コンポーネント位置から明示 seed への読み取り専用マップ |
| `data` | 実行に付随するユーザーデータのマップ |
| `resumed` | 保存状態から再開した実行か |
| `finish_reason` | 最適化が終了した理由、実行中は`None` |

`finish_reason`は次の値を取ります。

| 値 | 意味 |
|---|---|
| `"termination"` | 終了条件が成り立った |
| `"hard_max_fe"` | 評価回数の上限`Problem.hard_max_fe`により、次のステップの評価が残っていない |
| `"empty_proposal"` | 戦略が何も{term}`提案 <propose>`せず、内側の最適化も進まなかった |
| `"children_finished"` | 自身の戦略を持たない最適化で、内側の最適化がすべて終了した |
| `"enclosing_finished"` | この最適化を囲む最適化が先に終了した |

評価を1回も行わず、アーカイブまたはPopulationが空のまま`"empty_proposal"`で終了する実行は、代わりに`ConfigurationError`を送出します。Initializerを使うか、空のPopulationから候補を提案する戦略を使ってください。

既定では、各コンポーネント位置が実行エントロピー、位置、置換番号、branchキーから独自のストリームを導出します。コンポーネントに明示した`seed`はその導出ストリームを置き換えるため、実行シードやbranchキーが変わっても同じ値を引きます。1つの最適化が同じステップの中で同じ`common`を渡して作ったbranchは、キーが異なっても同じ乱数を引きます。branchごとに独立したストリームが必要なら、`seed`と`common`をどちらも省略し、異なるキーを使ってください。

mainアーカイブに範囲内の真の答えがない場合、`Result.x`と`Result.f`は`None`、`Result.feasible`は`False`、`Result.best()`は`None`、`Result.front()`は`(None, None)`で、`Result.pareto_archive`は空です。その結果を作るときは`RuntimeWarning`を1回出し、スキップした失敗があればその最初の失敗を示します。停止理由と評価履歴は観測と`Result.history`から読めます。

記録された実行の`History`は、観測とは別に`runtime.histories`から参照できます。

`record`が受け付ける名前は次のとおりです。`"summary"`（進んだ公開ごとに1行のカウンターと要約統計）、`"front"`（Paretoアーカイブの目的値）、`"population"`（公開された個体群の目的値、可能なら密な`x`）、`"surrogate_accuracy"`（予測を伴う戦略ステップの確定した評価リクエストごとの予測値と真値）、`"decision_candidates"`（評価計画ごとの候補、選択マスク、獲得スコア、予測、可能なら密な候補行）、`"evaluation"`（確定した評価リクエストごとの候補ID、生の`f`と`g`、`cv`、`cost`、`noise`、状態、カウンター）。`None`は`("summary",)`を記録し、`()`は何も記録しません。未知の名前は受け付ける名前の一覧を示す`ValidationError`になります。

`History.table()`、`History.blocks()`、`History.get()`、`History.records()`が返す配列は読み取り専用です。Pythonのバッファ形式を持つdtypeでは記録メモリを共有し、`setflags(write=True)`は例外になります。datetimeとtimedeltaのブロックは独立した読み取り専用コピーです。

## 実行を読む

```python
import numpy as np
import saealib as sl

problem = sl.Problem(
    lambda x: float(np.sum(np.asarray(x) ** 2)),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
)
optimizer = sl.Optimizer(
    problem,
    initializer=sl.initializer.LHS(8, 4),
    termination=sl.max_fe(20),
)
counts = []
with optimizer.create_runtime(seed=0) as runtime:
    runtime.callbacks.register(
        sl.GenerationEndEvent,
        lambda event: counts.append((event.ctx.step, event.ctx.fe, event.ctx.gen)),
    )
    final = runtime.run()
    result = runtime.result()
print(final.fe, result.x.shape, len(counts) > 0)
```

## 状態の境界

| 境界 | 渡す値 | 利用者 |
|---|---|---|
| コールバックと終了条件への観測 | 読み取り専用の`OptimizationState` | `CallbackManager`ハンドラー、終了条件、コントローラー |
| 戦略の{term}`ロール <role>` | 作業用の`Population`と`Archive`引数 | `sl.strategy.OptimizationStrategy.propose()` / `apply_results()` |
| アルゴリズムのロール | 作業コレクションと`FeedbackResult` | `sl.algorithm.Algorithm.ask()` / `tell()` |
| 公開コレクション | `get_array()`、`get()`、`extract()`を持つ読み取り専用ビュー | 利用者の確認と結果選択 |

実行時の変更は`runtime.request(SetParameter(...))`、`runtime.request(ReplaceComponent(...))`、`sl.controller.Controller`、`component.pending.name = value`で行い、公開状態を変更するのではなく次の{term}`コミットポイント <commit point>`で適用します。

## 関連コンポーネント

- [CallbackManager](callbacks.md)：`event.ctx`として観測を持つイベントを観測します
- [Population](population.md)：`Population`、`Archive`、`ParetoArchive`のデータ構造
- [Runtime](../../framework/runtime.md)：ステップ、コミットポイント、コントローラー、コマンド
- [Result](../../tutorials/highlevel_api.md)：観測から作る最終結果の値
- [Checkpointing](../../tutorials/checkpoint.md)：再現性と現在のチェックポイント対応

## 参照

- {py:class}`saealib.core.OptimizationState`
- {py:class}`saealib.Runtime`
- {py:class}`saealib.Result`
- {py:class}`saealib.execution.History`
