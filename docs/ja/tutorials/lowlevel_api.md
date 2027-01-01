---
primary_layer: layer2
page_type: guide
---

# 低レベルAPIでOptimizerを組み立てる

このページは、目的関数を`Problem`として表現できることを前提にします。

:::{admonition} このページでできること
:class: tip

このページを終えると、既定値で足りないコンポーネントを`Optimizer`に渡し、`Runtime`で実行して、各ステップの観測値を読めるようになります。
:::

高レベルAPIの1回の実行では足りないときに、低レベルAPIへ移ります。
組み込みコンポーネントを個別に選ぶだけなら[組み込みコンポーネントの差し替え](component_swap.md)から始めてください。ステップごとの状態が必要なとき、または実行中にコンポーネントを変えたいときにこのページへ進みます。
import方針は[標準import](../api/imports.md)にまとめています。

## Optimizerを構築する

`Optimizer`は、問題とコンポーネントをコンストラクタ引数として受け取ります。
コンポーネントはすべて省略できます。
`Optimizer`を作った時点では何も実行されません。`create_runtime()`がそれをコピーし、足りないものを補い、設定を検証して、runtimeを進めると実行が始まります。

```python
import numpy as np
from saealib import Optimizer, Problem, max_fe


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

optimizer = Optimizer(problem, termination=max_fe(100))
```

コンストラクタは`strategy`、`initializer`、`termination`、`comparator`を受け取ります。
さらに`algorithm`、`surrogate`、`acquisition`も受け取り、これらは戦略の対応する位置に置きます。
戦略がすでにその子を持っている場合や、その位置を持たない戦略の場合、同じ引数は拒否されます。

## サロゲートを使う完全な構成を組み立てる

`minimize`は各コンポーネントを既定の組み合わせで配線しますが、個々のパラメータは調整できません。
コンポーネントを個別にインスタンス化して`Optimizer`に渡せば、この制約は外れます。

`surrogate`は`Surrogate`または`SurrogateManager`を受け取ります。
素の`Surrogate`は、問題に合わせた既定のmanagerで包まれます。学習データの作り方を選ぶには`LocalSurrogateManager`または`GlobalSurrogateManager`を渡してください。
獲得関数は別の引数です。両者を同じコンストラクタ引数として扱わないでください。

```python
import numpy as np

from saealib import (
    GA,
    IndividualBasedStrategy,
    LHSInitializer,
    Optimizer,
    Problem,
    max_fe,
)
from saealib.acquisition import MeanPrediction
from saealib.crossover import CrossoverBLXAlpha
from saealib.mutation import MutationUniform
from saealib.parent_selection import SequentialSelection
from saealib.survivor_selection import TruncationSelection
from saealib.surrogate.rbf_kernel import GaussianKernel
from saealib.surrogate.training_set import KNNObjectiveSet
from saealib.surrogate.manager import LocalSurrogateManager
from saealib.surrogate import RBFSurrogate

DIM = 10

problem = Problem(
    objective,
    dim=DIM,
    n_obj=1,
    direction=np.array([-1.0]),  # -1: minimize
    lb=[-5.0] * DIM,
    ub=[5.0] * DIM,
)

algorithm = GA(
    crossover=CrossoverBLXAlpha(0.7, 0.4),
    mutation=MutationUniform(prob_var=0.3),
    parent_selection=SequentialSelection(),
    survivor_selection=TruncationSelection(),
)

surrogate_manager = LocalSurrogateManager(
    RBFSurrogate(kernel=GaussianKernel()),
    training_set=KNNObjectiveSet(n_neighbors=50),
)

optimizer = Optimizer(
    problem,
    initializer=LHSInitializer(n_init_archive=5 * DIM, n_init_population=4 * DIM),
    algorithm=algorithm,
    surrogate=surrogate_manager,
    acquisition=MeanPrediction(),
    strategy=IndividualBasedStrategy(evaluation_ratio=0.1),
    termination=max_fe(500),
)

with optimizer.create_runtime(seed=0) as runtime:
    runtime.run()
    result = runtime.result()

x, f = result.best()
print("Best solution:", x)
print("Objective value:", f[0])
print("Evaluations:", result.fe)
```

乱数シードはoptimizerではなく実行に属します。`create_runtime(seed=...)`に渡してください。
`LHSInitializer`にも省略可能な`seed`があります。コンポーネントに明示した`seed`は導出ストリームを置き換えるため、実行シードやbranchキーが変わっても同じ値を引きます。branchごとに独立したストリームが必要なら、この`seed`と、`branch()`/`solve()`の引数`common`をどちらも省略し、異なるキーを使ってください。

## 終了条件を組み合わせる

`Termination`は複数の条件を受け取れます。

列挙した条件のうち1つでも満たされた時点で実行が終わります（論理和）。

```python
from saealib import Termination, max_fe, max_gen

termination = Termination(max_fe(500), max_gen(200))
```

lambdaで独自の条件を追加することもできます。
条件は、実行が公開した観測値を受け取ります。

```python
termination = Termination(
    max_fe(500),
    lambda state: state.archive.get_array("f")[:, 0].min() < 1e-4,
)
```

## run、step、iterateを使い分ける

`create_runtime()`は`Runtime`を返します。
実行のリソースを解放するため、context managerとして使ってください。

| 呼び出し | 動作 |
|---|---|
| `runtime.run()` | 終了まで実行し、最後の観測値を返します。 |
| `runtime.iterate()` | 実行を進めたステップごとに観測値をyieldします。 |
| `runtime.step()` | 1ステップ進め、その状態を返します。 |
| `runtime.result()` | 実行の現在および最終の`Result`を返します。 |

```{mermaid}
flowchart LR
    A["Optimizerを設定"] --> B["create_runtime"]
    B --> C["不足を補い、検証"]
    C --> D["1ステップ実行"]
    D --> E{"終了条件を満たす?"}
    E -- いいえ --> D
    E -- はい --> F["Result"]
```

```python
optimizer = Optimizer(problem, termination=max_fe(100))
with optimizer.create_runtime(seed=0) as runtime:
    history = []
    for state in runtime.iterate():
        best_f = state.archive.get_array("f")[:, 0].min()
        history.append((state.gen, state.fe, float(best_f)))
    result = runtime.result()

print("Evaluations:", result.fe)
```

`state.archive`は評価済みの解を保持し、`state.fe`と`state.gen`は評価回数と完了した世代数を返します。
観測値は読み取り専用です。行を添字で取り出さず、`get_array()`で列を読んでください。

実行中にコンポーネントやパラメータを変えるときは、直接書き込まないでください。
`SetParameter`または`ReplaceComponent`を使って`runtime.request(...)`で依頼するか、`runtime.add_controller(...)`でコントローラを登録します。実行は次のコミット点で変更を適用します。
ルートのoptimizerでは、`runtime.optimizer.pending.name = value`が同じコミット点まで変更を保持します。
コマンドは[Runtime](../framework/runtime.md)、実行中の戦略の差し替えは[OptimizationStrategy](../concepts/execution_and_evaluation/strategies.md)を参照してください。
実行の保存と再開は[チェックポイント](checkpoint.md)で扱います。

## 関連する概念とリファレンス

- [OptimizationState](../concepts/observation_and_state/optimization_state.md)
- [Runtime](../framework/runtime.md)
- [Optimizerリファレンス](../api/optimizer.md)
- [Terminationリファレンス](../api/termination.md)
- {py:class}`saealib.LocalSurrogateManager`
- {py:class}`saealib.RBFSurrogate`
- {py:class}`saealib.MeanPrediction`
- {py:class}`saealib.LHSInitializer`
- {py:class}`saealib.IndividualBasedStrategy`
- {py:class}`saealib.Termination` / {py:func}`saealib.max_fe` / {py:func}`saealib.max_gen`
