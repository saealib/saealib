---
primary_layer: layer3
page_type: concept
---

# サロゲート精度に基づく動的切り替え

サロゲートの精度に応じて`sl.surrogate.manager.SurrogateManager`、`sl.strategy.OptimizationStrategy`、戦略パラメータを動的に切り替える仕組みは、3つの独立した関心事を組み合わせます。

- **精度指標**（`sl.surrogate.metric.SurrogateAccuracyMetric`）：1回のfit/predictペアからスカラー値を計算する
- **精度評価方法**（`sl.surrogate.accuracy_evaluator.AccuracyEvaluator`）：精度指標を使ってサロゲートの汎化性能をどう測るか（交差検証、held-outなど）を決める
- **切り替え判断**：`sl.controller.Threshold`や`sl.controller.Smoothed`のような`sl.controller.Controller`、または報告された精度を読む独自の`sl.controller.Controller`

精度評価方法は`sl.surrogate.manager.Global`などのマネージャーの`accuracy_evaluator`引数として注入されます。その結果は観測の`surrogate_accuracy`マップとマネージャーの`last_accuracy`から参照できます。
コントローラーが登録されている実行では、世代末に`surrogate_accuracy`が公開されるため、コントローラーは判断前に直近のfit結果を読めます。

## 精度指標：SurrogateAccuracyMetric

`sl.surrogate.metric.SurrogateAccuracyMetric`が実装を要求するのは`name`（プロパティ）と`compute(y_true, y_pred) -> float`の2つです。

| クラス | 範囲 | 意味 |
|---|---|---|
| `sl.surrogate.metric.SpearmanCorrelation` | `[-1, 1]`、高いほど良い | 目的ごとのSpearman順位相関の平均。真値または予測値がすべて等しい目的は除く。EAではランクの保存性が重要という観点{cite}`yu2019spearman`に基づく |
| `sl.surrogate.metric.RMSE` | `[0, ∞)`、低いほど良い | 二乗平均平方根誤差 |
| `sl.surrogate.metric.R2Score` | `(-∞, 1]`、高いほど良い | 決定係数。真値がすべて等しい場合は`nan` |

`sl.surrogate.accuracy_evaluator.AccuracyEvaluator`のコンストラクタで`metrics`を省略すると、この3指標全てが既定として使われます。

## 精度評価方法：AccuracyEvaluator

`sl.surrogate.accuracy_evaluator.AccuracyEvaluator`が実装を要求するのは`evaluate(surrogate, train_x, train_y) -> SurrogateAccuracy`の1つだけです。

| クラス | パラメータ | 評価方法 |
|---|---|---|
| `sl.surrogate.accuracy_evaluator.KFold` | `metrics=None, n_splits=5` | 行を混ぜ、行数の差が1以内のfoldに分割し、サロゲートをfoldごとに複製して再学習するk分割交差検証。指標はfoldごとに計算して平均する |
| `sl.surrogate.accuracy_evaluator.LOO` | `metrics=None` | 1件抜き交差検証。1行では順位が決まらないため、全行の予測をまとめて指標を1回計算する |
| `sl.surrogate.accuracy_evaluator.HeldOut` | `held_x, held_y, metrics=None` | 既にfit済みのサロゲートを再学習せず、指定したheld-outデータで評価する |

`sl.surrogate.accuracy_evaluator.KFold`は、サロゲートの乱数ストリームを進めずに行の順序を決めます。そのため、評価器を加えても実行中のほかの乱数は変わりません。
foldまたは抜いた行ごとの写しでは`self.rng`、`self.problem`、`self.progress`、`self.shared`が元の部品と同じように読め、共有値は現在の値から始まって書き込みはその写しの中だけに残ります。
抜いた行のための学習や予測で起きた例外は、そのまま送出されます。

:::{warning}
予測値が学習データの平均の近くにとどまるモデルでは、1件抜きの順位相関は実際より低く出ます。大きい値を抜くと学習データの平均が下がり、順位が逆に見えるためです。
常に平均を返すモデルでは`-1`になります。
5次元のsphere関数で学習データが30行のとき、`sl.surrogate.SklearnGPR(normalize_y=True)`の新しい点での順位相関は約0.5でした。`sl.surrogate.accuracy_evaluator.LOO`は約-0.9、5分割の`sl.surrogate.accuracy_evaluator.KFold`は約0.4を報告しました。
ガウスカーネルの`sl.surrogate.RBF`では、2〜10次元のsphere関数とRastrigin関数でこのような差は見られませんでした。
しきい値で切り替えを決めるときは、`sl.surrogate.manager.Global`で`sl.surrogate.accuracy_evaluator.KFold`を使います。
`sl.surrogate.manager.Local`は常に1行ずつ抜いて計算し、評価器からは指標だけを読みます。
:::

`sl.surrogate.accuracy_evaluator.HeldOut`は、直近の真の評価点との比較用途{cite}`hanawa2025switching`で使います。`sl.surrogate.accuracy_evaluator.KFold`は2以上の整数の`n_splits`を要求します。

`SurrogateAccuracy`（`metrics: dict[str, float]`, `n_samples: int`）は、評価結果を保持する単純なコンテナで、`get(name, default=nan)`で指標名から値を取り出します。
計算できない指標は`nan`です。k分割では、指標を計算できるfoldだけで平均します。1行だけのfoldや、真値または予測値がすべて等しいfoldでは、順位相関を計算できません。2行のfoldの順位相関は`1`か`-1`にしかならないため、各foldに数行以上残るように`n_splits`を選びます。
このとき`n_samples`は、すべての指標を計算できたfoldの行だけを数えます。学習データの行数より少なければ、除かれたfoldがあります。
学習データが2行未満の場合、`metrics`は空です。各foldの学習にも2行が必要なので、全体で2行の場合はすべての指標が`nan`、`n_samples`が`0`になります。

## コントローラーによる切り替え

`sl.controller.Threshold(position, levels, metric="spearman", source="strategy.surrogate_manager")`は、指標が昇順の`(lower_bound, component)`レベルを超えたときに`position`のコンポーネントを置き換えます。指標以下で最大の下限が勝ち、指標がないか非有限なら最初のレベルをフォールバックとして選びます。
`sl.controller.Smoothed`は指標を平滑化し、`gen_ctrl`のような整数パラメータへ書き込みます。指標がないか`nan`の間は、平滑化した値を保ちます。`gm_max`/`gm_min`は`gm_min <= gm_max`の非負整数、`update_rate`は`(0, 1]`の有限値、`initial_error`は`[0, 1]`の有限値で、NaNを含む無効な値は`ValidationError`になります。
`gen_ctrl=0`の間も、マネージャーに`accuracy_evaluator`があれば戦略はサロゲートの学習を続けるため、コントローラーは値を再び上げられます。報告に含まれない指標名を指定すると、使える名前を示す`ValidationError`が発生します。
コントローラーは`runtime.add_controller(controller)`で登録し、コミット済みステップごとに1回判断して`ReplaceComponent`または`SetParameter`コマンドを返します。

次の例は`sl.controller.Threshold`でサロゲートマネージャーを置き換えます。

```python
import numpy as np
import saealib as sl
from saealib import (
    Optimizer,
    Problem,
    max_fe,
)

problem = Problem(
    lambda x: np.sum(x**2),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-5.0, -5.0],
    ub=[5.0, 5.0],
)
evaluator = sl.surrogate.accuracy_evaluator.KFold(n_splits=3)
primary = sl.surrogate.manager.Global(
    sl.surrogate.SklearnGPR(), sl.surrogate.training_set.ArchiveObjective(), accuracy_evaluator=evaluator
)
fallback = sl.surrogate.manager.Global(sl.surrogate.SklearnGPR(), sl.surrogate.training_set.ArchiveObjective())
optimizer = Optimizer(problem, surrogate=primary, termination=max_fe(30))
with optimizer.create_runtime(seed=0) as runtime:
    runtime.add_controller(
        sl.controller.Threshold(
            position="strategy.surrogate_manager",
            levels=[(0.0, fallback), (0.5, primary)],
        )
    )
    runtime.run()
    result = runtime.result()
print(result.fe)
```

| コントローラー | パラメータ | 切り替える対象 |
|---|---|---|
| `sl.controller.Threshold` | `position, levels, metric="spearman", source="strategy.surrogate_manager"` | 指標がレベルを超えたときに`position`のコンポーネントを置き換える |
| `sl.controller.Smoothed` | `position="strategy", name="gen_ctrl", gm_max=5, gm_min=0, update_rate=0.5, metric="spearman", initial_error=0.5, source="strategy.surrogate_manager"` | 指標を平滑化した整数パラメータ |
| `sl.controller.Stagnation` | `patience, commands, measure` | 改善のないステップ後に任意のコマンド |
| `sl.controller.FixedSchedule` | `schedule, key="step"` | 指定したステップまたは世代の固定コマンド |
| `sl.controller.ParameterSchedule` | `position, name, schedule, max_fe=None` | `max_fe`があれば`schedule(ratio)`、なければ`schedule(state)`の値を1つの実行中パラメータへ書き込む |

`sl.controller.Threshold`はレベル2つで二値切り替え、3つ以上で多分岐になります。戦略の切り替えでは`position="strategy"`と、フォールバックとプライマリの戦略インスタンスをレベルとして渡します。
`sl.controller.Smoothed`は指数平滑化で`gen_ctrl`を連続的に調整します{cite}`repicky2017genctrl`。平滑化済みの誤差をコントローラーインスタンスに保持するため、1回の実行につき1つのインスタンスを使います。

Switcherクラス`sl.surrogate.switcher.Manager`、`sl.surrogate.switcher.Strategy`、`sl.surrogate.switcher.GenCtrl`は互換性のために公開されていますが`DeprecationWarning`を出すため、新しい実行では対応するコントローラーを使います。

## 独自Controllerの実装方法

独自の切り替えロジックが必要な場合は`sl.controller.Controller`を継承し、`decide(observation)`が`SetParameter`または`ReplaceComponent`コマンドを返すように実装します。

```python
import saealib as sl
from saealib import ReplaceComponent


class SpearmanIntController(sl.controller.Controller):
    """Replace a component when Spearman correlation crosses a threshold."""

    def __init__(self, position, fallback, primary, threshold=0.7):
        self.position = position
        self.fallback = fallback
        self.primary = primary
        self.threshold = threshold

    def decide(self, observation):
        accuracy = observation.surrogate_accuracy.get("strategy.surrogate_manager")
        value = float(accuracy.get("spearman", float("nan"))) if accuracy else float("nan")
        chosen = self.primary if value >= self.threshold else self.fallback
        return (ReplaceComponent(self.position, chosen),)
```

`sl.surrogate.switcher.AccuracyBasedSurrogateSwitcher`は再利用可能な`switch(accuracy)`方針の基底として引き続き利用できます。結果をコミットポイントで適用する境界はコントローラーです。

## 関連コンポーネント

- [sl.surrogate.manager.SurrogateManager](surrogate_manager.md)：`accuracy_evaluator`引数と`last_accuracy`
- [Runtime](../../framework/runtime.md)：コントローラー登録とコミットポイント
- [strategies](../execution_and_evaluation/strategies.md)：`gen_ctrl`のような戦略パラメータ

## 参照

- {py:class}`saealib.controller.Threshold`
- {py:class}`saealib.controller.Smoothed`
- {py:class}`sl.controller.Controller`
- {py:class}`sl.surrogate.switcher.AccuracyBasedSurrogateSwitcher`
- {py:class}`sl.surrogate.metric.SurrogateAccuracyMetric`
- {py:class}`sl.surrogate.metric.SpearmanCorrelation`
- {py:class}`sl.surrogate.metric.RMSE`
- {py:class}`sl.surrogate.metric.R2Score`
- {py:class}`sl.surrogate.accuracy_evaluator.AccuracyEvaluator`
- {py:class}`saealib.surrogate.accuracy_evaluator.KFold`
- {py:class}`saealib.surrogate.accuracy_evaluator.LOO`
- {py:class}`saealib.surrogate.accuracy_evaluator.HeldOut`
- {py:class}`saealib.SurrogateAccuracy`
