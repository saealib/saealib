---
primary_layer: cross
page_type: reference
---

# 標準インポート

`saealib`はまだ1.0未満であるため、最初の安定版までは公開APIが変更される可能性があります。この制約のもとで、インポートパスを選ぶ際は次の公開層を使います。

## 1. ルートパッケージ

`import saealib as sl`で、一般的な入口、イベント、コマンド、共有データ型を利用できます。コンポーネント、その基底クラス、コントローラーは種類のモジュールから参照します（例：`sl.crossover.SBX`）。

```python
import saealib as sl

result = sl.minimize(sl.benchmarks.sphere(n_var=2), max_fe=50, seed=0)
optimizer = sl.Optimizer(
    sl.benchmarks.zdt1(n_var=6),
    surrogate=sl.surrogate.RBF(kernel=sl.surrogate.rbf_kernel.Gaussian()),
    termination=sl.max_fe(100),
)
```

ベンチマーク関数は、別途importせずに`sl.benchmarks`サブパッケージの属性として利用できます。

## 2. ドメイン名前空間

各公開ドメイン名前空間は`saealib`のサブパッケージとしても利用できます。例として次があります。

```python
import saealib as sl

surrogate = sl.surrogate.RBF(kernel=sl.surrogate.rbf_kernel.Gaussian())
acquisition = sl.acquisition.MeanPrediction()
mutation = sl.mutation.Polynomial()
crossover = sl.crossover.SBX()
parent_selection = sl.parent_selection.Tournament()
controller = sl.controller.Threshold
evaluator = sl.evaluator.Async(sl.evaluator.Serial())
strategy = sl.strategy.IndividualBased(0.1)
```

公開名前空間には、`saealib.acquisition`、`saealib.algorithm`、`saealib.benchmarks`、`saealib.callback`、`saealib.comparator`、`saealib.component`、`saealib.controller`、`saealib.core`、`saealib.crossover`、`saealib.evaluator`、`saealib.execution`、`saealib.feedback`、`saealib.indicators`、`saealib.initializer`、`saealib.mutation`、`saealib.evaluation_planner`、`saealib.population`、`saealib.problem`、`saealib.repair`、`saealib.parent_selection`、`saealib.space`、`saealib.strategy`、`saealib.surrogate`、`saealib.termination`、`saealib.transition`、`saealib.variables`があります。

コンポーネントには種類のモジュールを、入口・イベント・コマンド・データ型にはルートまたは実行名前空間を使ってください。

## 3. フレームワークとランタイムの拡張API

コンポーネント基底クラス、ロール、パラメータ、`standalone`には`saealib.component`を使います。

```python
from saealib.component import (
    Component,
    Role,
    RoleMethod,
    runtime_parameters,
    standalone,
)
```

位置、構成値、コンポーネントツリー、観測状態、問題ビュー、アーカイブのミックスイン、ID割り当て、空間のサービスプロトコルなどの共有フレームワーク型には`saealib.core`を使います。

```python
from saealib.core import (
    OptimizationState,
    Position,
    ProblemView,
    RoleCallEvent,
)
```

ランタイムハンドルとコミットポイントのコマンドには`saealib.execution`を使います。

```python
from saealib.execution import (
    History,
    Islands,
    ReplaceComponent,
    Runtime,
    SetParameter,
)
```

置換時の遷移に使う基底クラスと補助関数には`saealib.transition`を使います。

```python
from saealib.transition import (
    Chain,
    EvaluateRows,
    EvaluatedRows,
    StagedColumns,
    Transition,
    TransitionContext,
    chain,
)
```

`Runtime`は`Optimizer.create_runtime()`が返すもので、直接構築しません。

## 4. 深い実装パス

`saealib.execution._step_execution`のような公開ファサードより下のパスは実装パスです。アンダースコアで始まるモジュールは非公開であり、互換性の保証はありません。アプリケーションのimportや拡張ドキュメントの基盤として使わないでください。
