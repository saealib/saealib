---
primary_layer: layer1
related_layers: [layer2]
page_type: tutorial
---

# 混合変数最適化

連続変数だけでなく、整数変数やカテゴリ変数を含む問題を、`saealib`で解きます。

`minimize()`では、アルゴリズム、サロゲートモデル、評価戦略に文字列またはインスタンスを指定できます。このページの例では問題固有の設定だけを追加し、それ以外はすべて既定値を使います。

:::{admonition} このページでできるようになること
:class: tip

このページを終えると、連続・整数・カテゴリ変数を`Problem`に定義し、型に対応した探索を実行できます。
:::

通常の連続変数だけなら[高レベルAPI](highlevel_api.md)を使い、独自の変数や演算子を追加する場合は[独自コンポーネント](custom_components.md)を参照してください。このページでは`Problem`に変数型を定義し、型に対応した組み込み演算子で探索を実行します。

## 問題を設定する

設計変数ごとに、連続値、整数値、カテゴリの3種類が混在する目的関数を想定します。

```python
def func(x):
    # x[0]: continuous, x[1]: integer, x[2]: categorical index
    return x[0] ** 2 + (int(x[1]) - 3) ** 2 + (0.0 if int(x[2]) == 1 else 5.0)
```

`x[2]`は3つのカテゴリ(`0`, `1`, `2`)のいずれかを表す値で、`1`を選んだときだけペナルティが付きません。
連続変数と整数変数だけを含む問題では`x`は浮動小数点配列なので、整数が必要な箇所では`int(x[i])`で整数にします。すべての変数が`IntegerVariable`の問題では、目的関数と制約関数に渡される`x`は整数配列です。`f`を持つ初期行、保存済みの行、`Problem.evaluate`/`Problem.evaluate_constraints`に直接渡す値は整数値である必要があり、小数は丸めずに拒否します。`ask()`が返した候補と`f`を持たない初期行は、評価の前に整数へ丸めます。`EvaluationAdapter`が返した行は変換も丸めもせずそのまま渡します。`GradientRepair`は浮動小数点配列を摂動できるため連続変数だけの問題と連続・整数の混合問題で動作し、整数変数だけの問題は実行前と直接の修復呼び出しで拒否します。

## 変数の定義

各次元の型は`Variable`のサブクラスで指定し、`Problem`の`variables`引数に渡します。

| クラス | 意味 |
|--------|------|
| `ContinuousVariable(lb, ub)` | 連続値。`lb`/`ub`を省略した通常の`Problem`はこの型として扱われる |
| `IntegerVariable(lb, ub)` | 整数値 |
| `CategoricalVariable(categories)` | カテゴリのリストから1つを選ぶ |

```python
import numpy as np
from saealib import Problem, ContinuousVariable, IntegerVariable, CategoricalVariable

variables = [
    ContinuousVariable(-5.0, 5.0),
    IntegerVariable(0, 10),
    CategoricalVariable([0, 1, 2]),
]

problem = Problem(
    func=func,
    dim=3,
    n_obj=1,
    direction=np.array([-1.0]),
    variables=variables,
)
```

`variables`を渡すと、各要素の`lb`/`ub`から`Problem.lb`/`Problem.ub`が自動的に導出されるため、`lb`/`ub`引数は指定しません。

## minimizeを実行する

```python
from saealib import minimize

result = minimize(problem, max_fe=500, seed=0)
print(result.x, result.f)
```

`GA`は、変数の型ごとに専用の交叉と突然変異の演算子（整数用の`CrossoverIntegerSBX`/`MutationIntegerUniform`、カテゴリ変数用の`CrossoverCategorical`/`MutationCategorical`）を既定で備えており、`variables`を渡すだけで型に応じた探索が行われます。
`GA`は構築時に、整数・カテゴリ用の既定の交叉演算子に`crossover.prob`を、突然変異演算子に`mutation.prob_var`をコピーします。ただし同梱の演算子が値を受け付けない場合、それらの既定値は`prob=1.0`と`prob_var=None`になります。`mutation.prob`はコピーしません。構築後に基準値を直接または`SetParameter`で変更しても、コピー済みの属性は変わりません。

交叉を行うかどうかは、親の組ごとに、全型に共通の現在の`crossover.prob`で決まります。組み込みの整数・カテゴリ用交叉演算子に別の`prob`を指定しても、この判定は変わりません。型ごとの突然変異確率を設定するには、`integer_mutation`や`categorical_mutation`を明示的に渡してください。整数交叉の変数ごとの確率は、`integer_crossover`に渡す演算子の`prob_var`で設定します。

`PSO`は速度に基づく更新方式のため、整数変数とカテゴリ変数を正しく扱えません。

混合変数問題では`algorithm='GA'`（既定）のまま使ってください。

## 演算子のカスタマイズ

整数変数用とカテゴリ変数用の演算子も、`GA`のキーワード引数で個別に指定できます。

```python
from saealib import (
    GA,
    CrossoverBLXAlpha,
    MutationUniform,
    SequentialSelection,
    TruncationSelection,
    CrossoverIntegerSBX,
    CrossoverCategorical,
    MutationIntegerUniform,
    MutationCategorical,
)

ga = GA(
    crossover=CrossoverBLXAlpha(0.7, 0.4),
    mutation=MutationUniform(prob_var=0.3),
    parent_selection=SequentialSelection(),
    survivor_selection=TruncationSelection(),
    integer_crossover=CrossoverIntegerSBX(0.7, eta=15.0),
    integer_mutation=MutationIntegerUniform(prob_var=0.3),
    categorical_crossover=CrossoverCategorical(0.7),
    categorical_mutation=MutationCategorical(prob_var=0.3),
)

result = minimize(problem, algorithm=ga, max_fe=500, seed=0)
```

各演算子の詳細は[Algorithm](../concepts/search_algorithms/algorithm.md)を参照してください。

## 関連するConceptとReference

- {py:class}`saealib.Problem`
- {py:class}`saealib.ContinuousVariable` / {py:class}`saealib.IntegerVariable` / {py:class}`saealib.CategoricalVariable`
- {py:class}`saealib.GA`
- {py:func}`saealib.minimize`

