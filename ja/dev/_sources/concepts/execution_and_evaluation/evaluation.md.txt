---
primary_layer: layer2
related_layers: [layer3, layer4]
page_type: concept
---

# Evaluator

`sl.strategy.OptimizationStrategy`が`EvaluationPlan`を作り、Runtimeが選択されたEvaluatorへ評価を委譲します。

## Evaluatorの役割

Evaluatorは`EvaluationRequest`を受け取り、`EvaluationResult`を返します。
リクエストはリクエストID、候補ID、payload（`GenomeBatch`または密な配列）、要求する出力、メタデータを持ちます。返す行は`request.candidate_ids`と同じ順序でなければならず、`EvaluationResult.f`と`g`の行`i`が`request.candidate_ids[i]`に対応します。`EvaluationResult`の`f`と`g`は行数が一致する必要があり、`candidate_ids`を指定する場合は一意で結果の行数と一致し、`request.candidate_ids`とその順序どおりに等しくなければなりません。Runtimeが候補IDで行を並べ替えることはありません。

`Problem.evaluation_adapter`が設定されている場合、`sl.evaluator.Serial`と`sl.evaluator.Joblib`は呼び出し元プロセスでリクエストごとに1回`EvaluationAdapter.transform(genomes, request)`を呼びます。`sl.evaluator.Serial`はその戻り値を`Problem.evaluate_batch()`に渡し、`sl.evaluator.Joblib`はワーカー内でその行を評価します。未設定でpayloadが`DenseVectorBatch`の場合は`DenseVectorBatch.array`をpayloadとして渡します。

`EvaluationResult`は次の値を保持するデータクラスです。

- **`f`**：生の目的値。形状は`(n, n_obj)`。
- **`g`**：生の制約値。形状は`(n, n_constraints)`。制約がない場合は`(n, 0)`。
- **`candidate_ids`**：指定した場合の結果各行の候補ID。
- **`cost`**、**`noise`**、**`outputs`**：任意の評価コスト、ノイズ、追加出力配列。指定した`cost`は有限の非負値である必要があり、NaN、無限大、負の値は`ValidationError`になります。

`EvaluationResult`に`cv`フィールドはなく、実行側がすべての評価経路で最適化の`violation_aggregator`を使って生の`g`から`cv`を導出します。

## 組み込みEvaluator

| クラス | パラメータ | 特徴 |
|---|---|---|
| `sl.evaluator.Serial` | `retry_limit=0, on_failure="raise"` | 候補を逐次評価する。既定値 |
| `sl.evaluator.Joblib` | `n_jobs=-1, backend="loky", retry_limit=0, on_failure="raise", **joblib_kwargs` | `joblib.Parallel`経由で候補を並列評価する |
| `sl.evaluator.Async` | `evaluator=None, *, max_workers=1, max_pending=None, timeout=None, max_reserved_fe=None, max_reserved_cost=None, retry_limit=0, on_failure="raise"` | リクエストを送信し、ノンブロッキングなライフサイクル操作を公開する |

`sl.evaluator.Joblib`を使うには`parallel`追加機能（`pip install saealib[parallel]`）が必要で、未インストールなら構築時に`ImportError`が発生します。`backend`の既定値`"loky"`はcloudpickleでシリアライズするプロセスプールですが、`"threading"`、`"multiprocessing"`と、`"dask"`や`"ray"`のようにjoblibに登録したサードパーティ製バックエンドの名前も指定できます。saealibのテストの対象は最初の3つだけです。ワーカーが2つ以上の`"multiprocessing"`には`pickle`でシリアライズできる問題が必要なので、関数をモジュール直下に定義してください。それ以外の問題は`ValidationError`で拒否されます。LinuxのPython 3.14以降では、複数プロセスを使うスクリプトに`if __name__ == "__main__":`ガードが必要で、独自コンポーネントはモジュールレベルで登録する必要があります。ワーカープロセスから送り返せない例外は、型名とメッセージを持つ`EvaluationError`としてその行の失敗になります。`"loky"`でワーカープロセスが異常終了した場合は、原因の行が分からないためリクエストの全行が失敗になり、再試行は新しいワーカーで実行されます。`"multiprocessing"`はワーカーの異常終了を検出せず、リクエストが終わらなくなるため、評価が異常終了しうる場合は`"loky"`を使ってください。複数の`sl.evaluator.Joblib`を同時に使う構成（アイランドモデルなど）ではCPUコアを過剰予約することがあります。`n_jobs`の合計が使えるコア数に収まるように、各Evaluatorの`n_jobs`を決めてください。Evaluatorは自身の`n_jobs`を渡すため、外側の`joblib.parallel_backend`ではワーカー数は変わりません。

非同期評価では、バッチEvaluatorを包んだ`sl.evaluator.Async`を`Optimizer.create_runtime(evaluator=...)`に渡し、`sl.strategy.SteadyState`のような補充対応の戦略と組み合わせます。補充対応の戦略は、保留中のaskが1つしかないアルゴリズムや作業中の個体群の全行を更新するアルゴリズム（`PSO`など）を拒否します。そのようなアルゴリズムには`sl.strategy.Direct()`と`sl.evaluator.Async`を使います。
各候補は保留中のリクエストとして管理され、結果は届いた順にPopulationとArchiveへ反映されます。
結果は到着順に反映されるため、同じシードでも完了順が変わるとPopulationの更新とその後の{term}`提案 <propose>`が変わることがあります。再現が必要な実行には直列評価と決定的な目的関数を使ってください。条件の全体は[Runtime](../../framework/runtime.md)を参照してください。
Evaluatorは独自の非同期統合のために`submit`、`collect`、`acknowledge`、`cancel`、`detach`、`evaluation_limits`を公開します。
`max_pending`を守るのはランタイムです。ランタイムは`evaluation_limits`から上限を読み、上限を超えるリクエストを送りません。`submit`自体はリクエストを数えないので、直接呼ぶコードでは呼び出し側が上限を守ります。
`detach`は、実行中のリクエストを待つのをやめます。完了済みのリクエストは状態を保ち、`collect`で結果を取得できます。
`runtime.close()`は、渡されたEvaluatorを閉じません。使う実行がすべて終わったら`sl.evaluator.Async.close()`を呼んでください。

Evaluatorは`Optimizer.create_runtime(evaluator=...)`で選択します。

```python
import saealib as sl

problem = sl.Problem(
    lambda x: float((x[0] - 1.0) ** 2),
    dim=1,
    n_obj=1,
    direction=[-1.0],
    lb=[-2.0],
    ub=[2.0],
)
optimizer = sl.Optimizer(problem, termination=sl.max_fe(12))
with optimizer.create_runtime(
    seed=0,
    evaluator=sl.evaluator.Async(sl.evaluator.Serial(), max_workers=2, max_pending=2),
) as runtime:
    runtime.run()
    result = runtime.result()
print(result.fe)
```

`sl.evaluation_planner.Repeated`は各複製について安定した候補IDを持つリクエストを1つずつ含む`EvaluationPlan`を返します。初期候補も同じ複製数で評価します。
`max_pending`や`max_reserved_fe`によってリクエストを分割するときは候補を分け、どの部分もすべての複製を評価します。`on_failure="skip"`では、どの複製が失敗またはタイムアウトしても、どの順に届いても、候補の値は成功した複製の平均になります。候補が失われるのは、すべての複製が失敗した場合だけです。
ハード評価予算が複製数より小さい場合は、実行を始める前に`ConfigurationError`になります。
リクエストの容量、予算、ライフサイクルはRuntimeが所有し、`EvaluationLimits`はEvaluatorがRuntimeに適用を求める上限を表します。
失敗はその行に留まります。リクエストが計算済みの行は候補ID付きで保持され、残りの行だけが再試行・再課金されます。`on_failure="skip"`または再試行では提出内の後続行も実行され、`on_failure="raise"`かつ`retry_limit=0`では、`sl.evaluator.Serial`は最初の失敗行で停止し、`sl.evaluator.Joblib`はリクエストの全行を評価して計算済みの行を保持したうえで、行の順で最初の失敗を送出します。`sl.evaluator.Serial`と`sl.evaluator.Joblib`では、目的値または制約値の個数が合わない行は失敗になり、1個の目的値が複数の目的に複写されることはありません。値そのもので失敗になるのはNaNだけで、目的値または生の制約値のNaNがその行の失敗となり、正負の無限大は評価器の値としては有効なままで、既定の違反集約は`+inf`の違反を`+inf`のまま保持します。独自の集約も`+inf`は返せますが、NaNや負の値を返してはいけません。自作評価器が成功行を残すには、成功行を候補ID付きで`PARTIAL`更新、またはエラーを伴う終端`FAILED`更新として返します。リクエスト全体の例外は全行の失敗になります。無限大の目的値や生の制約値は{term}`フィードバック <feedback>`、アーカイブ、`Result`に値として保持され、最良側の無限大の目的値は最良として並び、制約を満たすときに答えとなり、実行ごとに1回`RuntimeWarning`を送出します。数値の学習データ集合は無限大の目的値を学習から除き、目的値からアーカイブの参照値を求める組み込み獲得関数は境界内にあり目的値が有限の行だけを使います。失敗した評価は無限大を返すのではなく、例外を送出するか、NaNを返して`on_failure="skip"`を使ってください。

`on_failure="raise"`の失敗は`step()`または`run()`から送出されます。もう一度`step()`または`run()`を呼ぶと、最後に{term}`公開 <publication>`された{term}`観測 <observation>`から続行します。リクエストがすでに計算済みの行は候補IDと値を保ち、失敗した行と未評価の行だけが再試行されて再課金されます。後の呼び出しが成功するまで、`runtime.result()`は最後の公開状態を表します。

### 失敗したステップ、再評価、評価の履歴

適用に失敗したステップで成功した評価は失われません。次の{term}`試行 <trial>`が異なる計画を使うとき、値が届いた行は、mainアーカイブに新しい候補IDで回収され、`tell`には渡されず、課金もされません。同じ点を再評価した場合、mainアーカイブには先に届いた値を残し、`tell`にはその回に届いた値を渡します。再補充する実行では、失敗したステップの次の試行が異なる計画を提案すると、計算中の評価を取り消します。取り消した評価は課金されたままアーカイブに入らず、再補充しない実行は計算中の評価を待ちます。同じ引数での再評価が異なる値を返した場合は、実行ごとに1回`RuntimeWarning`を出します。評価のたびに値が変わる目的関数では、`tell`にはその回に届いた値が渡り、mainアーカイブと`result()`には先に届いた値が残るため、アーカイブの最良は今の最良と違うことがあります。失敗した評価はmainアーカイブに入らず、`evaluation`履歴の表にだけ残ります。失敗した回を含むすべての試行が評価履歴に残り、依頼IDは戻されず再利用されません。同じ依頼の結果が2回届いても1回だけ数えます。

### 評価計画

`EvaluationPlan`は順序付きの`PlannedEvaluation`リクエストのタプルと`completion_rule`を持ちます。
`EvaluationPlan.of(candidate_ids, *, completion_rule="all_requests_completed", **request)`は`candidate_ids`に対する1つのリクエストを持つ計画を返します。候補IDは一意でなければならず、`request`は`PlannedEvaluation`の項目である`replicates`（正の整数、既定1）、`metadata`（pickle可能なマップ）を受け取ります。`EvaluationPlan.of`は`fidelity=`キーワードを拒否します。`sl.evaluation_planner.Fidelity`または`sl.evaluation_planner.FidelityPromotion`を含む設定は、このベータでは段の渡し方によらず実行前に拒否されます。低い{term}`忠実度 <fidelity>`の段の値が答えとして返る可能性があり、評価関数を指定する新しい方法がこれらを置き換える予定です。それらのプランナを含むプリセットを読み込む場合も同じエラーになります。段の値を持つ評価の依頼も、続きの依頼を含めて評価の前に拒否されます。
同じ候補IDを1つの計画の2つのリクエストに含めることはできません。

```python
import saealib as sl

plan = sl.evaluation_planner.EvaluationPlan.of(
    [3, 5], replicates=2, metadata={"source": "docs"}
)
print(plan.requests[0].candidate_ids.tolist(), plan.requests[0].replicates)
```

## 独自Evaluatorの実装方法

次の例は、`evaluate_batch()`を実装する同期Evaluatorです。
ベクトルでない{term}`Genome <genome>`では、評価関数に渡すpayloadを`EvaluationAdapter`で定義します。

```python
import numpy as np
import saealib as sl


class ReversedOrderEvaluator(sl.evaluator.Evaluator):
    """An Evaluator that evaluates candidates in reverse order, from the end."""

    def evaluate_batch(self, x, problem):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        n = len(x)
        f = np.empty((n, problem.n_obj), dtype=float)
        g = np.empty((n, problem.n_constraints), dtype=float)
        for i in reversed(range(n)):
            f[i] = problem.evaluate(x[i])
            g[i] = problem.evaluate_constraints(x[i])
        return sl.evaluator.EvaluationResult(f=f, g=g)
```

生の値だけを返します。`problem.evaluate()`は生の目的値、`problem.evaluate_constraints()`は生の制約値です。`cv`は実行側が後で最適化の[違反集約](../problem_and_ranking/constraints.md)を使って導出します。

### どちらのメソッドを上書きするか

Runtimeは常に`evaluate_request(request, problem)`を呼び、その既定の実装が`evaluate_batch(x, problem)`を呼びます。

- バッチの値を計算する場合は`evaluate_batch`を上書きします。
- リクエストの候補IDやmetadataが必要な場合は`evaluate_request`を上書きします。

`sl.evaluator.Serial`と`sl.evaluator.Joblib`は、失敗したリクエストの成功した行を`evaluate_request`の中で残します。子クラスまたはインスタンスで`evaluate_batch`を上書きすると、これらの`evaluate_request`は代わりにその上書きを呼びます。`super().evaluate_request(request, problem)`や`sl.evaluator.Async`を経由した場合も同じです。このとき上書きが送出した例外は、リクエストの全行の失敗になります。`super().evaluate_batch(x, problem)`が返す値を上書きが変えている可能性があるためです。成功した行を残すには、`evaluate_request`だけを上書きしてください。`evaluate_batch`の上書きから`super().evaluate_request()`を呼ぶと、上書きが際限なく呼び返されるため、呼ばないでください。

`evaluate_batch`の上書きが、受け取った`x`をそのまま同じスレッドで`super().evaluate_batch(x, problem)`に渡すと、問題の評価アダプターは実行中のリクエストを受け取ります。別の配列を渡すと、アダプターはリクエスト0と、候補IDとしての行番号を受け取ります。

## 関連コンポーネント

- [Problem](../problem_and_ranking/problem.md)：`evaluate_batch`が評価する目的関数と制約関数の定義
- [制約と違反の集約](../problem_and_ranking/constraints.md)：制約を定義し、実行側で生の`g`から`cv`へ変換します
- [sl.initializer.Initializer](initialization.md)：Runtimeが評価する初期候補を提案します
- [strategies](strategies.md)：各ステップで評価計画と選択されたEvaluatorを使います
- [Feedback](../observation_and_state/feedback.md)：評価結果をAlgorithmへ渡すFeedbackの構成

## 参照

- {py:class}`sl.evaluator.Evaluator`
- {py:class}`saealib.evaluator.Serial`
- {py:class}`saealib.evaluator.Joblib`
- {py:class}`saealib.evaluator.Async`
- {py:class}`saealib.evaluator.EvaluationRequest`
- {py:class}`saealib.evaluator.EvaluationResult`
- {py:class}`saealib.evaluator.EvaluationLimits`
