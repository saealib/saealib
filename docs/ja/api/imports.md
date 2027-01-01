---
primary_layer: cross
page_type: reference
---

# 標準インポート

`saealib`はまだ1.0未満であるため、最初の安定版までは公開APIが変更される可能性があります。この制約のもとで、インポートパスを選ぶ際は次の公開層を使います。

## 1. ルートパッケージ

`import saealib as sl`で、一般的な入口、コンポーネントクラス、イベント、コマンド、コントローラーを利用できます。同じ名前は`from saealib import ...`でも取得できます。

```python
import saealib as sl

result = sl.minimize(sl.benchmarks.sphere(n_var=2), max_fe=50, seed=0)
optimizer = sl.Optimizer(
    sl.benchmarks.zdt1(n_var=6),
    surrogate=sl.RBFSurrogate(kernel=sl.GaussianKernel()),
    termination=sl.max_fe(100),
)
```

ベンチマーク関数は、別途importせずに`sl.benchmarks`サブパッケージの属性として利用できます。

## 2. ドメイン名前空間

各公開ドメイン名前空間は`saealib`のサブパッケージとしても利用できます。例として次があります。

```python
from saealib.surrogate import RBFSurrogate
from saealib.acquisition import MeanPrediction
from saealib.mutation import MutationPolynomial
from saealib.crossover import CrossoverSBX
from saealib.parent_selection import TournamentSelection
from saealib.controller import ThresholdController
from saealib.evaluator import (
    AsyncEvaluator,
    SerialEvaluator,
)
from saealib.strategy import IndividualBasedStrategy
```

公開名前空間には、`saealib.acquisition`、`saealib.algorithm`、`saealib.benchmarks`、`saealib.callback`、`saealib.comparator`、`saealib.component`、`saealib.controller`、`saealib.crossover`、`saealib.evaluator`、`saealib.execution`、`saealib.feedback`、`saealib.indicators`、`saealib.initializer`、`saealib.mutation`、`saealib.evaluation_planner`、`saealib.population`、`saealib.problem`、`saealib.repair`、`saealib.parent_selection`、`saealib.space`、`saealib.strategy`、`saealib.surrogate`、`saealib.termination`、`saealib.variables`があります。

両方が利用できる場合は、より深いモジュールパスより名前空間またはルートのエクスポートを優先してください。

## 3. フレームワークとランタイムの拡張API

コンポーネント基底クラス、ロール、パラメータ、位置、構成値、`standalone`には`saealib.component`を使います。

```python
from saealib.component import (
    Component,
    Role,
    RoleMethod,
    runtime_parameters,
    standalone,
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

置換時の遷移を実装するときは、`Transition`、`TransitionContext`、`Chain`、`EvaluateRequest`、`EvaluationOutcome`、`StagedColumns`をルートパッケージまたは`saealib.execution.transition`から取得できます。`Runtime`は`Optimizer.create_runtime()`が返すもので、直接構築しません。

## 4. 深い実装パス

`saealib.execution._driver`のような公開ファサードより下のパスは実装パスです。アンダースコアで始まるモジュールは非公開であり、互換性の保証はありません。アプリケーションのimportや拡張ドキュメントの基盤として使わないでください。
