---
primary_layer: layer1
related_layers: [layer2]
page_type: tutorial
---

# 多目的最適化

目的間にトレードオフがある多目的最適化問題を`saealib`で解きます。

`minimize()`は目的数に応じた既定コンポーネントを使います。
アルゴリズム、サロゲートモデル、比較器、評価戦略を個別に構成する場合は`Optimizer(problem, ...)`を使います。

このページでは、目的が2つ以上の問題に固有の内容として、比較器の選び方とParetoフロントの取り出し方を扱います。

:::{admonition} このページでできるようになること
:class: tip

このページを終えると、多目的問題用のComparatorを選び、得られたParetoフロントを取り出せます。
:::

基本的な単目的の手順は[単目的最適化](single_objective.md)を、独自Comparatorが必要な場合は[独自コンポーネント](custom_components.md)を参照してください。
このページでは多目的の`Problem`を実行し、Comparatorを選び、Paretoフロントを取り出します。

## Problemを設定する

複数の目的関数がトレードオフの関係にあるとき、一方を改善すると他方が悪化する解が存在します。

その関係のもとで、どの目的でも他の解に支配されない解の集合を**Paretoフロント**と呼びます。

ここでは例として、`saealib`に組み込まれているZDT1関数を最小化します。

```python
from saealib.benchmarks import zdt1

problem = zdt1(n_var=10)
```

`zdt1`は、凸のParetoフロントを持つ2目的ベンチマーク問題を返す`Problem`インスタンスです。

## minimizeで実行する

`Problem`インスタンスを直接渡すと、その目的数がそのまま使われます。

```python
from saealib import minimize

result = minimize(problem, max_fe=200, seed=0)

print(result.x.shape)  # (n_pareto, dim)
print(result.f.shape)  # (n_pareto, n_obj)
```

単目的の場合に`result.x`/`result.f`が1点だったのに対し、多目的の場合はParetoフロントを構成する複数の解になります。
`x`と`f`は、実際に真の評価を受けた主アーカイブの行から既定の基準で再計算した非劣解を保持します。
`result.best()`は1つの解を返し、`result.front()`は非劣解集合を返します。
どちらも`criterion`として`Comparator`を受け取り、省略時は既定の基準を使います。まず実行可能性で、制約ごとの違反量（不等式は`0.0`、等式はその`tolerance`で満たす）で判定し、次にPareto支配で選びます。
実行可能な解がない場合は、最小`cv`の行のうち非劣な解を使います。

## Optimizerを構成する

`Optimizer(problem, ...)`では、コンストラクタ引数で各コンポーネントを構成します。
省略されたコンポーネントは、`create_runtime()`がコピーを準備するときに既定値へ解決されます。

```python
from saealib import Optimizer, max_fe

optimizer = Optimizer(problem, termination=max_fe(200))
with optimizer.create_runtime(seed=0) as runtime:
    state = runtime.run()
    result = runtime.result()
pareto_f = state.pareto_archive.get_array("f")
print(result.fe, pareto_f.shape)
```

未設定のコンポーネントは既定値に解決されます。
多目的の順位付けは、次のComparatorから選んで設定します。

## Comparatorを選ぶ

多目的最適化では、候補解同士の相対的な優劣を`Comparator`が決めます。

Comparatorを設定しない場合は、目的数に応じて自動選択されます（`n_obj == 1`なら`SingleObjectiveComparator`、`n_obj > 1`なら`NSGA2Comparator`）。

| クラス | 振る舞い |
|---|---|
| `NSGA2Comparator` | 非劣ソートと混雑度距離による多様性維持（既定） |
| `SPEA2Comparator` | 支配の強さと近傍密度に基づく適応度 |
| `HypervolumeComparator` | ハイパーボリューム寄与度による優劣判定 |
| `EpsilonDominanceComparator` | ε支配による優劣判定 |
| `NSGA3Comparator` | 参照点による多様性維持。`reference_points`が必要 |
| `RNSGA2Comparator` | 指定参照点の近くに解を集中させる。`reference_points`が必要 |

Comparatorは`Optimizer(problem, comparator=...)`で渡します。
明示的に渡したComparatorは既定より優先され、実行状態の`state.comparator`から参照できます。

```python
from saealib import Optimizer, max_fe
from saealib.comparators import HypervolumeComparator

optimizer = Optimizer(
    problem,
    comparator=HypervolumeComparator(),
    termination=max_fe(200),
)
with optimizer.create_runtime(seed=0) as runtime:
    state = runtime.run()
    result = runtime.result()
print(state.comparator is not None, result.fe)
```

`Problem(comparator=...)`も動作しますが非推奨です。`DeprecationWarning`を出し、値をOptimizerの明示的なcomparatorとして採用します。

## Paretoフロントを取り出す

実行後、`result.x`と`result.f`は既定の基準による非劣解を保持します。

```python
front_x = result.x
front_f = result.f
```

探索側の`result.ctx.pareto_archive`は別のアーカイブで、行の追加時に設定された支配関係で刈り込まれます。
`result.front()`は主アーカイブから選択した基準で非劣解集合を再計算するため、ParetoArchiveが`EpsilonDominator`のような別の支配規則を使う場合は集合が異なることがあります。
最終結果にはParetoArchiveを直接読むのではなく`result.x`/`result.f`または`result.front()`を使います。

```python
from saealib.comparators import FeasibilityFirst, ParetoComparator

front_x, front_f = result.front()
relaxed_x, relaxed_f = result.front(
    ParetoComparator(
        direction=problem.direction,
        constraint_rule=FeasibilityFirst(eps_cv=1e-3),
    )
)
```

任意の目的値配列からParetoフロントを計算するには、`non_dominated_sort`を直接使えます。

```python
from saealib.comparators import non_dominated_sort

archive_f = result.ctx.archive.get_array("f")
ranks, fronts = non_dominated_sort(archive_f, direction=problem.direction)
front0_f = archive_f[fronts[0]]  # first non-dominated front
```

## 関連するConceptとReference

- {py:func}`saealib.minimize`
- {py:class}`saealib.Problem`
- {py:class}`saealib.NSGA2Comparator` / {py:class}`saealib.SPEA2Comparator` / {py:class}`saealib.HypervolumeComparator` / {py:class}`saealib.EpsilonDominanceComparator` / {py:class}`saealib.NSGA3Comparator` / {py:class}`saealib.RNSGA2Comparator`
- {py:func}`saealib.non_dominated_sort`
