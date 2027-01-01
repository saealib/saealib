---
primary_layer: cross
related_layers: []
page_type: guide
---

# Hook、Controller、Callbackを選ぶ

前提は、既存の実行経路に観測、後処理、構成変更を追加したいことです。
:::{admonition} このページでできるようになること
:class: tip

このページを終えると、データを変更するHook、コミットポイントで構成を変更するController、イベントを観測するCallbackを区別できます。
:::

構成要素の索引は[最適化の構成要素](../concepts/index.md)で、独自のロールが必要なら[独自Component](custom_components.md)に進みます。

## 境界を比較する

| 手段 | 目的 | 実行時点 | 状態変更の可否 | 適した用途 |
|---|---|---|---|---|
| `with_post` | 既存Operatorの出力を後処理する | CrossoverまたはMutationの後 | 戻り値で候補を変更できる | 修復、丸め、範囲内への変換 |
| `with_post_fit` | Surrogateのfit後に処理する | `fit()`の後 | Hookの処理でモデルや外部状態を更新できる | fit記録、モデル後処理 |
| `sl.controller.Controller` / `runtime.request` | 観測からパラメータやコンポーネントを変更する | 次のコミットポイント | 検証済みの`SetParameter`/`ReplaceComponent`コマンドを適用する | 実行中のコンポーネントやパラメータの切り替え |
| `Transition` | 置換時に処理を追加する | 置換のコミットポイント | コレクションの列を準備し、真の評価を要求できる | 列の整合と置換時の評価 |
| `CallbackManager` | イベントを観測する | 登録したEventの発火時 | `event.ctx`は読み取り用で、実行入力の置換には使わない | ログ、履歴、条件判断 |

## Hookでデータを変更する

Operatorの候補配列を実際に変えるなら、`CallbackManager`ではなく`with_post()`を使います。`with_post()`は元のインスタンスを変更せず、Hookを追加したコピーを返します。

```python
import numpy as np
import saealib as sl


def snap_to_grid(offspring, parents, rng, ctx):
    return np.round(offspring * 10.0) / 10.0


mutation = sl.mutation.Uniform(prob_var=0.3).with_post(snap_to_grid)
```

Surrogateのfit後処理は、`fn(train_x, train_y, progress) -> None`を`with_post_fit()`に渡します。このHookを使う具体的な契約は[Surrogateの概念](../concepts/surrogate_modeling/surrogate.md)を参照してください。

選択は、借用する末尾のキーワード専用・必須引数`comparator`と、runが束縛した生成器を既定値とする`rng`を受け取ります。
獲得関数は、runが束縛した生成器を既定値とする`rng`を受け取り、その判断のカウンターを`self.progress`から読みます。
フィードバックビルダーは、runの集団と比較器をキーワード専用・必須引数として借用します。
文脈依存のコンポーネント引数（`sl.evaluation_planner.EvaluationPlanner.plan`、`sl.surrogate.training_set.TrainingSet.build`、`sl.surrogate.manager.SurrogateManager.fit`/`predict`）はそれぞれ名前付きキーワード引数を持つため、上書き前に基底クラスのシグネチャを確認します。
規則の詳細と独自実装での宣言方法は[拡張ガイドライン](../concepts/extension_guidelines.md)を参照してください。

## コミットポイントで構成を変更する

パラメータやコンポーネントを変更するには`sl.controller.Controller`または`runtime.request()`を使います。
変更は予約され、次のコミットポイントで適用されます。結び付け済みコンポーネントの属性への直接書き込みは拒否されます。

```python
import numpy as np
import saealib as sl
from saealib import (
    Optimizer,
    Problem,
    ReplaceComponent,
    max_fe,
)

problem = Problem(
    lambda x: np.sum(x**2),
    dim=3,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-5.0] * 3,
    ub=[5.0] * 3,
)
optimizer = Optimizer(
    problem,
    initializer=sl.initializer.LHS(10, 5),
    termination=max_fe(20),
)
with optimizer.create_runtime(seed=0) as runtime:
    runtime.add_controller(
        sl.controller.FixedSchedule({1: [ReplaceComponent("strategy.algorithm", sl.algorithm.PSO())]})
    )
    runtime.run()
    result = runtime.result()
print(result.fe)
```

コントローラーは`SetParameter(position, name, value)`または`ReplaceComponent(position, component, transition=None)`コマンドを返します。
コンポーネントの位置は`Optimizer.describe()`で確認します。
置換時の列変更や真の評価要求は`Transition`に置きます。[Runtime](../framework/runtime.md)と[拡張ガイドライン](../concepts/extension_guidelines.md)を参照してください。

## Callbackで観測する

`runtime.callbacks.register()`は、Event型と`event`を受け取る関数を登録します。ハンドラーから読む`event.ctx`は、世代や評価回数などの公開された読み取り境界です。

```python
import numpy as np
import saealib as sl
from saealib import (
    GenerationEndEvent,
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
optimizer = Optimizer(
    problem,
    initializer=sl.initializer.LHS(10, 5),
    termination=max_fe(20),
)

history = []


def record(event):
    history.append((event.ctx.gen, event.ctx.fe))


with optimizer.create_runtime(seed=0) as runtime:
    runtime.callbacks.register(GenerationEndEvent, record)
    runtime.run()
print(len(history) > 0)
```

候補配列を差し替える、または状態を書き換える処理はCallbackの責務ではありません。
Callbackはイベントの観測、ログ、履歴の記録に使います。

独自コンポーネントのロールを実装する必要があるときは[独自Component](custom_components.md)を使い、コントローラーや遷移を追加するときは[フレームワーク拡張](../framework/extensions.md)を参照してください。

## 関連するConceptとReference

- [Callbackの概念](../concepts/observation_and_state/callbacks.md)
- [拡張方針](../concepts/extension_guidelines.md)
- [Runtime](../framework/runtime.md)
- [Callbackリファレンス](../api/callbacks.md)
