---
primary_layer: layer2
related_layers: [layer3, layer4]
page_type: concept
---

# Evaluator

`OptimizationStrategy`が`EvaluationPlan`を作り、Runtimeが選択されたEvaluatorへ評価を委譲します。

## Evaluatorの役割

Evaluatorは`EvaluationRequest`を受け取り、`EvaluationResult`を返します。
リクエストはリクエストID、候補ID、payload（`GenomeBatch`または密な配列）、要求する出力、メタデータを持ちます。Runtimeは返された行を候補IDで対応付けます。`EvaluationResult`の`f`、`g`、`cv`は行数が一致する必要があり、`candidate_ids`を指定する場合は一意で結果の行数と一致しなければなりません。

`Problem.evaluation_adapter`が設定されている場合、`SerialEvaluator`は`EvaluationAdapter.transform(genomes, request)`を呼び、その戻り値を`Problem.evaluate_batch()`に渡します。未設定でpayloadが`DenseVectorBatch`の場合は`DenseVectorBatch.array`をpayloadとして渡します。

`EvaluationResult`は次の値を保持するデータクラスです。

- **`f`**：目的値。形状は`(n, n_obj)`。
- **`g`**：生の制約値。形状は`(n, n_constraints)`。制約がない場合は`(n, 0)`。
- **`cv`**：候補ごとの集約制約違反。形状は`(n,)`。制約がない場合はすべて`0`。
- **`candidate_ids`**：指定した場合の結果各行の候補ID。
- **`cost`**、**`noise`**、**`outputs`**：任意の評価コスト、ノイズ、追加出力配列。

## 組み込みEvaluator

| クラス | パラメータ | 特徴 |
|---|---|---|
| `SerialEvaluator` | `retry_limit=0, on_failure="raise"` | 候補を逐次評価する。既定値 |
| `JoblibEvaluator` | `n_jobs=-1, backend="loky", retry_limit=0, on_failure="raise", **joblib_kwargs` | `joblib.Parallel`経由で候補を並列評価する |
| `AsyncEvaluator` | `evaluator=None, *, max_workers=1, max_pending=None, timeout=None, max_reserved_fe=None, max_reserved_cost=None, retry_limit=0, on_failure="raise"` | リクエストを送信し、ノンブロッキングなライフサイクル操作を公開する |

`JoblibEvaluator`を使うには`parallel`追加機能（`pip install saealib[parallel]`）が必要で、未インストールなら構築時に`ImportError`が発生します。`backend`の既定値`"loky"`はcloudpickleでシリアライズするプロセスプールですが、1つのパラメータ変更で`"dask"`/`"ray"`などのサードパーティ製バックエンドに切り替えられます（対応パッケージとクラスタは別途必要です）。複数の`JoblibEvaluator`を同時に使う構成（アイランドモデルなど）ではCPUコアを過剰予約することがあります。各アイランドの`n_jobs`を`1`に制限してアイランド間の並列性で全体を制御するか、`joblib.parallel_backend`をコンテキストマネージャとして使って内部ワーカー数を制限してください。

非同期評価では、バッチEvaluatorを包んだ`AsyncEvaluator`を`Optimizer.create_runtime(evaluator=...)`に渡し、`SteadyStateStrategy`のような補充対応の戦略と組み合わせます。
各候補は保留中のリクエストとして管理され、結果は届いた順にPopulationとArchiveへ反映されます。
結果は到着順に反映されるため、同じシードでも完了順が変わるとPopulationの更新とその後の提案が変わります。非同期実行をシードで再現できるのは、同じ結果が同じ順序とまとまりで適用される場合だけです。現在のランタイムはその順序とまとまりを記録・再生しません。順序に依存しない実行には直列評価と決定的な目的関数を使ってください。
Evaluatorは独自の非同期統合のために`submit`、`collect`、`acknowledge`、`cancel`、`detach`、`evaluation_limits`を公開します。

Evaluatorは`Optimizer.create_runtime(evaluator=...)`で選択します。

```python
from saealib import Optimizer, Problem, max_fe
from saealib.evaluators import AsyncEvaluator, SerialEvaluator

problem = Problem(
    lambda x: float((x[0] - 1.0) ** 2),
    dim=1,
    n_obj=1,
    direction=[-1.0],
    lb=[-2.0],
    ub=[2.0],
)
optimizer = Optimizer(problem, termination=max_fe(12))
with optimizer.create_runtime(
    seed=0,
    evaluator=AsyncEvaluator(SerialEvaluator(), max_workers=2, max_pending=2),
) as runtime:
    runtime.run()
    result = runtime.result()
print(result.fe)
```

`RepeatedEvaluation`は各複製について安定した候補IDを持つリクエストを1つずつ含む`EvaluationPlan`を返します。
リクエストの容量、予算、ライフサイクルはRuntimeが所有し、`EvaluationLimits`はEvaluatorがRuntimeに適用を求める上限を表します。
失敗はその行に留まります。リクエストが計算済みの行は候補ID付きで保持され、残りの行だけが再試行・再課金されます。`on_failure="skip"`または再試行では提出内の後続行も実行され、`on_failure="raise"`かつ`retry_limit=0`では最初の失敗行で停止します。失敗になるのはNaNだけで、目的値、生の制約値、制約違反のいずれかのNaNがその行の失敗となり、正負の無限大は有効な値のままです。自作評価器が成功行を残すには、成功行を候補ID付きで`PARTIAL`更新、またはエラーを伴う終端`FAILED`更新として返します。リクエスト全体の例外は全行の失敗になります。

## 独自Evaluatorの実装方法

次の例は、`evaluate_batch()`を実装する同期Evaluatorです。
ベクトルでないGenomeでは、評価関数に渡すpayloadを`EvaluationAdapter`で定義します。

```python
import numpy as np
from saealib import EvaluationResult, Evaluator


class ReversedOrderEvaluator(Evaluator):
    """An Evaluator that evaluates candidates in reverse order, from the end."""

    def evaluate_batch(self, x, problem):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        n = len(x)
        f = np.empty((n, problem.n_obj), dtype=float)
        g = np.empty((n, problem.n_constraints), dtype=float)
        cv = np.zeros(n, dtype=float)
        for i in reversed(range(n)):
            g_i, cv_i = problem.evaluate_constraints(x[i])
            f[i] = problem.evaluate(x[i], g_i)
            g[i] = g_i
            cv[i] = cv_i
        return EvaluationResult(f=f, g=g, cv=cv)
```

`problem.evaluate_constraints(xi)`を`problem.evaluate(xi, g_i)`より先に呼び出す順序を維持します。
[ConstraintHandler](../problem_and_ranking/constraints.md)は制約値を使って目的値を補正するため、この順序を逆にすると補正が正しく適用されません。

## 関連コンポーネント

- [Problem](../problem_and_ranking/problem.md)：`evaluate_batch`が評価する目的関数と制約関数の定義
- [ConstraintHandler](../problem_and_ranking/constraints.md)：`problem.evaluate`内で制約違反を集約し、目的値を補正します
- [Initializer](initialization.md)：Runtimeが評価する初期候補を提案します
- [strategies](strategies.md)：各ステップで評価計画と選択されたEvaluatorを使います
- [Feedback](../observation_and_state/feedback.md)：評価結果をAlgorithmへ渡すFeedbackの構成

## 参照

- {py:class}`saealib.Evaluator`
- {py:class}`saealib.SerialEvaluator`
- {py:class}`saealib.JoblibEvaluator`
- {py:class}`saealib.AsyncEvaluator`
- {py:class}`saealib.EvaluationRequest`
- {py:class}`saealib.EvaluationResult`
- {py:class}`saealib.EvaluationLimits`
