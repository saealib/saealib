---
primary_layer: layer1
related_layers: [layer2, layer3]
page_type: tutorial
---

# 制約付き最適化

設計変数に制約がある問題を、`saealib`で解きます。

`minimize()`では、アルゴリズム、代理モデル、評価戦略に文字列またはインスタンスを指定できます。 このページの例では問題固有の設定だけを追加し、それ以外にはデフォルトを使います。

:::{admonition} このページでできるようになること
:class: tip

このページを終えると、`Problem`に制約を定義し、実行可能性を確認しながら違反の集約や修復を設定できます。
:::

単純な目的関数の最適化には[単目的最適化](single_objective.md)を使い、独自の制約処理を実装する場合は[独自コンポーネント](custom_components.md)を参照してください。このページでは、`Problem`への制約定義、実行可能性の確認、違反の集約と修復の設定を扱います。

## Problemを準備する

目的関数に加えて、解が満たすべき不等式制約`g(x) <= 0`を持つ問題を想定します。

```python
import numpy as np


def expensive_func(x):
    return np.sum(x**2)


def g1(x):
    # require the sum of the design variables to be at least 1
    return 1.0 - np.sum(x)


DIM = 5
LB = [-5.0] * DIM
UB = [5.0] * DIM
```

`g1(x) <= 0`を満たす解だけが実行可能解です。
制約のある問題では、既定のサロゲートがmainアーカイブの行で目的とすべての制約を学習します。明示した管理部品は設定どおりに動かし、制約を省いた場合は警告を出します。制約の`targets`を明示した管理部品でモデルがその列を拒否する場合は実行前に拒否します。自分の関数を持つ制約は`computed=True`を付けると、学習せず候補ごとに直接計算できます。詳細は[制約と違反の集約](../concepts/problem_and_ranking/constraints.md)を参照してください。

## 制約を定義する

制約は`InequalityConstraint(func, threshold=0.0)`で定義し、`Problem`の`constraints`引数に渡します。

```python
import saealib as sl

constraint = sl.InequalityConstraint(g1, threshold=0.0)

problem = sl.Problem(
    func=expensive_func,
    dim=DIM,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=LB,
    ub=UB,
    constraints=[constraint],
)

result = sl.minimize(problem, max_fe=1000, seed=0)
print(result.x, result.f)
print(constraint.violation(result.x))  # 0.0 means the constraint is satisfied
```

`g(x) >= threshold`の形で制約を課したい場合は、`func`の符号を反転させて渡します。

等式制約`h(x) = 0`は、`InequalityConstraint`を符号反転で組み合わせる代わりに`EqualityConstraint(func, tolerance=1e-4)`を使います。`1e-4`は等式の既定の許容幅で、CEC 2006とpymooの既定に合わせています。

```python
import saealib as sl

def h1(x):
    # require the sum of the design variables to be exactly 1
    return np.sum(x) - 1.0


equality = sl.EqualityConstraint(h1, tolerance=1e-4)
```

`EqualityConstraint`は、`|h(x)| <= tolerance`を満たす解を実行可能解として扱います。

## 実行可能性を確認する

各制約が許容幅の内側にある解が実行可能解です。不等式は`g(x) <= threshold`、等式は`|h(x)| <= tolerance`で判定します。

```python
g = result.ctx.archive.get_array("g")
feasible = np.array(
    [
        all(
            c.violation_from_value(float(value)) == 0.0
            for c, value in zip(problem.constraints, row)
        )
        for row in g
    ]
)
print(f"feasible: {feasible.sum()} / {len(feasible)}")
```

`result.feasible`は、`result.x`/`result.f`の解がすべての制約を満たすかを示します。`False`のとき、これらは評価済みの解のうち`cv`が最小の解です。
同じ判定が`result.x`/`result.f`、履歴の`best_f`と`feasible_ratio`、学習データのラベル、Paretoアーカイブに適用されます。
そのため、`cv`の集約方法や探索中のε緩和には左右されません。
`sl.strategy.GenerationBased`で`gen_ctrl > 0`の場合、アルゴリズムの`tell()`の実装によっては、最終個体群にプレースホルダー`g=0`を持つ予測行が含まれることがあります。たとえばGAでは予測行を保持できます。
Historyの`summary`にある`feasible_ratio`と`min_cv`は、`state.population`のうち真に評価された行だけから計算するため、これらの行は数えられません。真に評価された行が1つもないときは、どちらもNaNになります。
真の評価値はアーカイブに保持されます。
`result.best()`と`result.front()`の既定の基準もこの判定を使い、実行可能解を優先したうえでPareto支配で絞り込みます。
実行可能な解が1つもない場合、既定の基準では単目的は`cv`が最小の最初の行を使い、多目的問題の`result.front()`は`cv`が最小の行のうち非劣な解を返します。
明示した基準では独自の制約規則を保ち、規則の段が最小の行をその基準で順位付けします。

0.1.0の`Problem.eps_cv`はなくなりました。報告される実行可能性は制約定義（`result.feasible`または上の制約ごとの判定）が決め、探索側の緩和は`sl.comparator.constraint_rule.FeasibilityFirst(eps_cv=...)`です。

## 違反の集約と修復をカスタマイズする

`Problem`は制約を評価し、制約定義から実行可能性を決めます。違反の集約や目的値の補正は行いません。
最適化が生の制約ごとの違反量から`cv`を作り、実行不可能な解どうしの順位付けに使います。`cv`は実行可能性を決めません。

集約関数または`sl.problem.ViolationAggregator`を`minimize(..., violation_aggregator=...)`、`maximize(..., violation_aggregator=...)`、`Optimizer(problem, violation_aggregator=...)`に渡します。
既定は制約ごとの違反量の合計です。
関数は必ず3つの引数`f(violations, x, g)`で呼び出します。

- `violations`は形状`(n_rows, n_constraints)`で、各制約のしきい値または許容幅を反映済み、すべて0以上の値です。
- `x`はそれらの行の解です。ベクトルゲノムでは個体群の`x`列、それ以外の表現ではゲノムバッチです。
- `g`は生の制約値で、形状は`(n_rows, n_constraints)`です。

行ごとに0以上の値を1つ返します。正の無限大は有効で、NaN、負の値、形状違いは拒否されます。
集約の契約は「すべての違反が0のとき、かつそのときに限り`cv == 0`」で、役割は実行不可能な解どうしの順位付けだけです。

```python
import saealib as sl
import numpy as np

DIM = 5
LB = [-5.0] * DIM
UB = [5.0] * DIM


def expensive_func(x):
    return np.sum(x**2)


constraint = sl.InequalityConstraint(lambda x: 1.0 - np.sum(x), threshold=0.0)

problem = sl.Problem(
    func=expensive_func,
    dim=DIM,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=LB,
    ub=UB,
    constraints=[constraint],
)


def squared_inequality(violations, x, g):
    del x, g
    return np.sum(violations**2, axis=1)


result = sl.minimize(
    problem,
    max_fe=1000,
    seed=0,
    violation_aggregator=squared_inequality,
)
```

再利用する部品とする場合は`sl.problem.ViolationAggregator`を継承し、`aggregate(self, violations, x, g)`を実装します。
確定点で集約を差し替えたり引数を変更したりすると、評価を実行せず保存済みの`g`から`cv`を作り直し、失敗したら元に戻します。
集約の契約と、生の`g`を読む関数として書いた以前のepsilon集約の例は[制約と違反の集約](../concepts/problem_and_ranking/constraints.md)を参照してください。

修復も同じく最適化が持ちます。`repair=`は`sl.repair.Repair`1つまたは部品の並びを受け取り、順番に適用したあと、必ず境界への切り詰めと整数・カテゴリ変数の丸めを行います。
組み込みの部品は`sl.repair.BoundReflect`、`sl.repair.BoundReinit`、`sl.repair.Gradient(max_iter=1, epsilon=1e-6)`です。

| 部品 | 動作 |
|------|------|
| `sl.repair.BoundReflect` | 範囲外の値を境界で折り返す |
| `sl.repair.BoundReinit` | 範囲外の値を`self.rng`で範囲内から一様に引き直す |
| `sl.repair.Gradient` | 制約の勾配を使って実行不可能解を実行可能側へ動かす |

```python
import saealib as sl

result = sl.minimize(
    problem,
    max_fe=1000,
    seed=0,
    repair=[sl.repair.BoundReflect(), sl.repair.Gradient(max_iter=2)],
)
```

`sl.repair.Gradient`は整数変数だけの問題を準備時と直接の修復呼び出しで拒否します。有限差分には小数の摂動が必要なためです。連続・整数の混合問題は変わりなく動作し、修復後に整数変数を丸めます。非ベクトルゲノム（順列や系列）は準備時に`repair=`を拒否し、既定の動作を保ちます。
探索側の移動する緩和には、引き続き比較器の規則の`sl.comparator.constraint_rule.FeasibilityFirst(eps_cv=...)`と`sl.controller.EpsilonSchedule`を使います。その緩和は報告される実行可能性も違反の集約も変えません。

## 関連するConceptとReference

- {py:class}`saealib.InequalityConstraint` / {py:class}`saealib.EqualityConstraint`
- {py:class}`saealib.Problem`
- {py:class}`sl.problem.ViolationAggregator` / {py:class}`sl.repair.Repair` / {py:class}`sl.repair.BoundReflect` / {py:class}`sl.repair.BoundReinit` / {py:class}`saealib.repair.Gradient`
- {py:func}`saealib.minimize`
