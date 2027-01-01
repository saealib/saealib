---
primary_layer: layer2
page_type: guide
---

# サロゲート精度に応じた動的な切り替え

サロゲートモデルの予測精度は、世代が進むにつれて変化します。

学習データが少ない序盤は精度が低く、アーカイブが充実してくると精度が上がり、探索が収束して目的値の差が縮まると再び精度が落ちることもあります。

この変化に応じて、評価戦略や`sl.surrogate.manager.SurrogateManager`を実行中に切り替える方法を扱います。

:::{admonition} このページでできるようになること
:class: tip

このページを終えると、Surrogateの精度を追跡し、コントローラーで実行中に`sl.strategy.OptimizationStrategy`や`sl.surrogate.manager.SurrogateManager`を切り替えられます。
:::

評価戦略を固定する場合は[低レベルAPI](lowlevel_api.md)を、精度指標と評価器の詳細は[sl.surrogate.switcher.AccuracyBasedSurrogateSwitcher](../concepts/surrogate_modeling/surrogate_switching.md)を参照してください。
このページでは、サロゲート精度を読み取りながらコントローラーを登録する方法を示します。

## Problemを準備する

ここでは単純なSphere関数を使います。

```python
import numpy as np


def expensive_func(x):
    return np.sum(x**2)


DIM = 10
SEED = 0
```

## サロゲートの精度を追跡する

`sl.surrogate.manager.SurrogateManager`に`accuracy_evaluator`を渡すと、フィットのたびに精度が計算され、`surrogate_manager.last_accuracy`に記録されます。
コントローラーが登録されている実行では、世代末に`state.surrogate_accuracy`も公開されます。

`sl.surrogate.accuracy_evaluator.LOO`は、追加の検証用データを用意せず、現在の学習データに対する一個抜き交差検証で精度を求めます。
学習データの平均に近い値を予測するモデルでは、順位相関が実際より大幅に低く出ることがあります。[sl.surrogate.switcher.AccuracyBasedSurrogateSwitcher](../concepts/surrogate_modeling/surrogate_switching.md)の警告を参照してください。

```python
import saealib as sl
from saealib import (
    Optimizer,
    Problem,
    max_fe,
)

problem = Problem(
    func=expensive_func,
    dim=DIM,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-5.0] * DIM,
    ub=[5.0] * DIM,
)


def make_algorithm():
    return sl.algorithm.GA(
        crossover=sl.crossover.BLXAlpha(0.7, 0.4),
        mutation=sl.mutation.Uniform(prob_var=0.3),
        parent_selection=sl.parent_selection.Sequential(),
        survivor_selection=sl.survivor_selection.Truncation(),
    )


def make_manager():
    return sl.surrogate.manager.Local(
        sl.surrogate.RBF(kernel=sl.surrogate.rbf_kernel.Gaussian()),
        accuracy_evaluator=sl.surrogate.accuracy_evaluator.LOO(),
    )


ib_strategy = sl.strategy.IndividualBased(
    evaluation_ratio=0.1,
    algorithm=make_algorithm(),
    surrogate_manager=make_manager(),
    acquisition=sl.acquisition.MeanPrediction(),
)
ps_strategy = sl.strategy.PreSelection(
    n_candidates=40,
    n_select=4,
    algorithm=make_algorithm(),
    surrogate_manager=make_manager(),
    acquisition=sl.acquisition.MeanPrediction(),
)
```

`last_accuracy`は`SurrogateAccuracy`インスタンスで、`.get("spearman")`のように指標名を指定して値を取り出せます。
最初の世代では、fitがまだ行われていないため精度が存在しないことがあります。

## sl.controller.Thresholdで評価戦略を切り替える

`sl.controller.Threshold(position, levels, metric="spearman", source="strategy.surrogate_manager")`は、精度指標が昇順の`(lower_bound, component)`レベルを超えたときに`position`のコンポーネントを置き換えます。
最初のレベルは精度がないときのフォールバックで、それ以上の下限では指標がその値以上ならそのコンポーネントを選びます。

次の例はコミット済みステップごとに`sl.strategy.IndividualBased`と`sl.strategy.PreSelection`を切り替えます。
コントローラーは実行を進める前に登録します。

```python
import saealib as sl
optimizer = Optimizer(
    problem,
    strategy=ib_strategy,
    initializer=sl.initializer.LHS(
        n_init_archive=5 * DIM,
        n_init_population=4 * DIM,
        seed=SEED,
    ),
    termination=max_fe(120),
)
with optimizer.create_runtime(seed=SEED) as runtime:
    runtime.add_controller(
        sl.controller.Threshold(
            position="strategy",
            levels=[(0.0, ib_strategy), (0.56, ps_strategy)],
        )
    )
    runtime.run()
    result = runtime.result()

print(result.fe)
```

実行すると、精度がないか閾値未満の間は`sl.strategy.IndividualBased`のまま進み、精度が閾値以上になると`sl.strategy.PreSelection`へ切り替わります。
コントローラーは次のコミットポイントで置換を適用します。コンポーネントの置換はそこで検証され、新しい構成が互換でなければ拒否されます。

## サロゲートマネージャーやパラメータを切り替える

位置を変えて同じコントローラーを使うと、サロゲートマネージャーや実行時パラメータを変更できます。

| コントローラー | 変更する対象 |
|---|---|
| `sl.controller.Threshold(position="strategy.surrogate_manager", levels=[(0.0, fallback), (0.56, primary)])` | 精度が閾値を超えたときにマネージャーを置き換える |
| `sl.controller.Threshold(position="strategy", levels=[(0.0, ib_strategy), (0.56, ps_strategy)])` | 精度が閾値を超えたときに戦略を置き換える |
| `sl.controller.Smoothed(position="strategy", name="gen_ctrl", gm_max=5, gm_min=0)` | 精度を平滑化して`sl.strategy.GenerationBased.gen_ctrl`のような整数パラメータへ書き込む |
| `sl.controller.Stagnation(patience, commands, measure)` | 改善のないステップ後にコマンド列を発火する |
| `sl.controller.ParameterSchedule(position, name, schedule, max_fe=None)` | 縮小する`population_size`のような予定値をコミットポイントごとに書き込む |

`sl.controller.Smoothed`では、`sl.strategy.GenerationBased`のように対象の戦略が`gen_ctrl`をruntime parameterとして宣言している必要があります。
`sl.controller.Smoothed`は平滑化済みの誤差をコントローラーインスタンスに保持するため、1回の実行につき1つのインスタンスを使います。

`sl.surrogate.switcher.Manager`、`sl.surrogate.switcher.Strategy`、`sl.surrogate.switcher.GenCtrl`は引き続き利用できますが`DeprecationWarning`を出すため、新しい構成ではコントローラーを使います。

## 関連するConceptとReference

- {py:class}`saealib.controller.Threshold` / {py:class}`saealib.controller.Smoothed` / {py:class}`saealib.controller.Stagnation`
- [sl.surrogate.switcher.AccuracyBasedSurrogateSwitcher](../concepts/surrogate_modeling/surrogate_switching.md)
- {py:class}`saealib.surrogate.accuracy_evaluator.LOO` / {py:class}`saealib.surrogate.accuracy_evaluator.HeldOut` / {py:class}`saealib.surrogate.accuracy_evaluator.KFold`
- {py:class}`saealib.SurrogateAccuracy`
- {py:class}`saealib.Optimizer`
