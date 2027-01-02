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
import saealib as sl

problem = sl.benchmarks.zdt1(n_var=10)
```

`zdt1`は、凸のParetoフロントを持つ2目的ベンチマーク問題を返す`Problem`インスタンスです。

## minimizeで実行する

`Problem`インスタンスを直接渡すと、その目的数がそのまま使われます。

```python
import saealib as sl

result = sl.minimize(problem, max_fe=200, seed=0)

print(result.x.shape)  # (n_pareto, dim)
print(result.f.shape)  # (n_pareto, n_obj)
```

単目的の場合に`result.x`/`result.f`が1点だったのに対し、多目的の場合はParetoフロントを構成する複数の解になります。
`x`と`f`は、実際に真の評価を受けた主アーカイブの行から既定の基準で再計算した非劣解を保持します。
`result.best()`は1つの解を返し、`result.front()`は非劣解集合を返します。
どちらも`criterion`として`sl.comparator.Comparator`を受け取り、省略時は既定の基準を使います。まず実行可能性で、制約ごとの違反量（不等式は`0.0`、等式はその`tolerance`で満たす）で判定し、次にPareto支配で選びます。
実行可能な解がない場合は、最小`cv`の行のうち非劣な解を使います。

## Optimizerを構成する

`Optimizer(problem, ...)`では、コンストラクタ引数で各コンポーネントを構成します。
省略されたコンポーネントは、`create_runtime()`がコピーを準備するときに既定値へ解決されます。

```python
import saealib as sl

optimizer = sl.Optimizer(problem, termination=sl.max_fe(200))
with optimizer.create_runtime(seed=0) as runtime:
    state = runtime.run()
    result = runtime.result()
pareto_f = state.pareto_archive.get_array("f")
print(result.fe, pareto_f.shape)
```

未設定のコンポーネントは既定値に解決されます。
多目的の順位付けは、次のComparatorから選んで設定します。

## Comparatorを選ぶ

多目的最適化では、候補解同士の相対的な優劣を`sl.comparator.Comparator`が決めます。

Comparatorを設定しない場合は、目的数に応じて自動選択されます（`n_obj == 1`なら`sl.comparator.SingleObjective`、`n_obj > 1`なら`sl.comparator.NSGA2`）。

| クラス | 振る舞い |
|---|---|
| `sl.comparator.NSGA2` | 非劣ソートと混雑度距離による多様性維持（既定） |
| `sl.comparator.SPEA2` | 支配の強さと近傍密度に基づく適応度 |
| `sl.comparator.Hypervolume` | ハイパーボリューム寄与度による優劣判定 |
| `sl.comparator.EpsilonDominance` | ε支配による優劣判定 |
| `sl.comparator.NSGA3` | 参照点による多様性維持。`reference_points`が必要 |
| `sl.comparator.RNSGA2` | 指定参照点の近くに解を集中させる。`reference_points`が必要 |

Comparatorは`Optimizer(problem, comparator=...)`で渡します。
明示的に渡したComparatorは既定より優先され、実行状態の`state.comparator`から参照できます。

```python
import saealib as sl

optimizer = sl.Optimizer(
    problem,
    comparator=sl.comparator.Hypervolume(),
    termination=sl.max_fe(200),
)
with optimizer.create_runtime(seed=0) as runtime:
    state = runtime.run()
    result = runtime.result()
print(state.comparator is not None, result.fe)
```

`Problem(comparator=...)`は削除されました。渡すか構築後に`problem.comparator = ...`と代入すると、`Optimizer(problem, comparator=...)`または`minimize(comparator=...)`/`maximize(comparator=...)`を案内する`ValidationError`になります。代わりにいずれかの引数へコンパレーターを渡します。

## Paretoフロントを取り出す

実行後、`result.x`と`result.f`は既定の基準による非劣解を保持します。

```python
front_x = result.x
front_f = result.f
```

探索側の`result.ctx.pareto_archive`は別のアーカイブで、行の追加時に設定された支配関係で刈り込まれます。
`result.front()`は主アーカイブから選択した基準で非劣解集合を再計算するため、ParetoArchiveが`sl.comparator.dominator.Epsilon`のような別の支配規則を使う場合は集合が異なることがあります。
最終結果にはParetoArchiveを直接読むのではなく`result.x`/`result.f`または`result.front()`を使います。

```python
import saealib as sl

front_x, front_f = result.front()
relaxed_x, relaxed_f = result.front(
    sl.comparator.Pareto(constraint_rule=sl.comparator.constraint_rule.FeasibilityFirst(eps_cv=1e-3))
)
```

任意の目的値配列からParetoフロントを計算するには、`non_dominated_sort`を直接使えます。

```python
import saealib as sl

archive_f = result.ctx.archive.get_array("f")
ranks, fronts = sl.comparator.non_dominated_sort(archive_f, direction=problem.direction)
front0_f = archive_f[fronts[0]]  # first non-dominated front
```

## 関連するConceptとReference

- {py:func}`saealib.minimize`
- {py:class}`saealib.Problem`
- {py:class}`saealib.comparator.NSGA2` / {py:class}`saealib.comparator.SPEA2` / {py:class}`saealib.comparator.Hypervolume` / {py:class}`saealib.comparator.EpsilonDominance` / {py:class}`saealib.comparator.NSGA3` / {py:class}`saealib.comparator.RNSGA2`
- {py:func}`saealib.non_dominated_sort`
