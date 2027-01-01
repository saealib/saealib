---
primary_layer: layer2
related_layers: []
page_type: guide
---

# ビルトインコンポーネントを選んで差し替える

前提は、高レベルAPIまたは`Optimizer`の実行経路を使うことです。
:::{admonition} このページでできるようになること
:class: tip

このページを終えると、変更したい責務に対応するビルトインコンポーネントを選び、適切な差し替え点へ渡せます。
:::

構成要素の索引は[最適化の構成要素](../concepts/index.md)で、独自コンポーネントが必要な場合は[独自Component](custom_components.md)を参照します。

importの方針は[Canonical Imports](../api/imports.md)にまとめています。

## 変更したい責務から選ぶ

コンポーネントは、同じ処理の別実装を選ぶための差し替え点です。`sl.acquisition.AcquisitionFunction`と`sl.surrogate.manager.SurrogateManager`は独立した差し替え点であり、一方が他方を内包することはありません。

| 変えたいもの | 差し替えるコンポーネント | 参照先 |
|---|---|---|
| 候補を生成する探索手法 | `sl.algorithm.Algorithm` | [Algorithmの概念](../concepts/search_algorithms/algorithm.md)、[Algorithmリファレンス](../api/algorithms.md) |
| 交叉、変異、選択 | 演算子 | [交叉の概念](../concepts/search_algorithms/crossover.md)、[変異の概念](../concepts/search_algorithms/mutation.md)、[演算子リファレンス](../api/operators.md) |
| 予測モデル | `sl.surrogate.Surrogate` | [サロゲートモデルの概念](../concepts/surrogate_modeling/surrogate.md)、[サロゲートモデルの参照](../api/surrogate.md) |
| 学習データと予測処理 | `sl.surrogate.manager.SurrogateManager` | [SurrogateManagerの概念](../concepts/surrogate_modeling/surrogate_manager.md)、[参照](../api/surrogate.md) |
| 予測を候補スコアへ変換する規則 | `sl.acquisition.AcquisitionFunction` | [AcquisitionFunctionの概念](../concepts/surrogate_modeling/acquisition_functions.md)、[参照](../api/acquisition.md) |
| 真の評価に送るサロゲート候補の割合または順序 | `sl.strategy.OptimizationStrategy` | [Strategyの概念](../concepts/execution_and_evaluation/strategies.md)、[参照](../api/strategies.md) |
| ステップ0の初期候補 | `sl.initializer.Initializer` | [Initializerの概念](../concepts/execution_and_evaluation/initialization.md)、[参照](../api/initialization.md) |
| 解の順位付け | `sl.comparator.Comparator` | [Comparatorの概念](../concepts/problem_and_ranking/comparators.md)、[参照](../api/comparators.md) |
| 評価バックエンド | `sl.evaluator.Evaluator` | [Evaluatorの概念](../concepts/execution_and_evaluation/evaluation.md)、[参照](../api/evaluation.md) |

## 高レベルAPIで交換する

高レベルAPIでは、`algorithm`、`surrogate`、`strategy`に文字列またはインスタンスを渡します。利用できる文字列は、アルゴリズムが`"GA"`と`"PSO"`、Surrogateが`"rbf"`、Strategyが`"ib"`、`"gb"`、`"ps"`です。

```python
import numpy as np
from saealib import minimize


def objective(x):
    return np.sum(x**2)


result = minimize(
    objective,
    dim=3,
    lb=[-5.0] * 3,
    ub=[5.0] * 3,
    algorithm="PSO",
    strategy="ib",
    max_fe=100,
    seed=0,
    verbose=False,
)
```

Surrogate単体のインスタンスは内部で既定のサロゲートマネージャーに包まれます。ManagerやAcquisitionFunctionを個別に構成する場合は`Optimizer`を使います。

## Optimizerで独立した差し替え点を構成する

`Optimizer`はコンストラクタ引数としてコンポーネントを受け取ります。たとえば`surrogate=`と`acquisition=`は別々の引数で、`surrogate`には`sl.surrogate.Surrogate`または`sl.surrogate.manager.SurrogateManager`を渡せます。

```python
import numpy as np
import saealib as sl
from saealib import (
    Optimizer,
    Problem,
    max_fe,
)


def objective(x):
    return np.sum(x**2)


problem = Problem(
    objective,
    dim=3,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-5.0] * 3,
    ub=[5.0] * 3,
)
manager = sl.surrogate.manager.Global(sl.surrogate.RBF(kernel=sl.surrogate.rbf_kernel.Gaussian()))

optimizer = Optimizer(
    problem,
    surrogate=manager,
    acquisition=sl.acquisition.MeanPrediction(),
    termination=max_fe(20),
)
```

省略されたコンポーネントは、`create_runtime()`がコピーを準備するときに組み込み構成と戦略の既定値から補われます。
`optimizer.validate()`は準備済み構成のERROR所見を整形して返し、`optimizer.diagnose()`はすべての重大度の診断を返し、`optimizer.describe()`は準備済みコンポーネントツリーを位置とともに列挙します。ビルトインコンポーネントで責務を満たせない場合に限り、[独自コンポーネントの実装](custom_components.md)へ進みます。

## 関連するConceptとReference

- [構成要素の概要](../concepts/index.md)
- [Optimizerリファレンス](../api/optimizer.md)
- [Runtime](../framework/runtime.md)
- [Registryリファレンス](../api/registry.md)
