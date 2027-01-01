---
primary_layer: layer2
related_layers: [layer3]
page_type: concept
---

# Comparator

`Optimizer`は、解の相対的な優劣を判断する処理を、差し替え可能なトップレベルコンポーネントである`sl.comparator.Comparator`に委ねています。
`Optimizer(problem, comparator=...)`で渡すか、実行時に`ReplaceComponent("comparator", comparator)`で置き換えます。

```python
import numpy as np
from saealib import Optimizer, Problem, max_fe
import saealib as sl

problem = Problem(
    lambda x: np.array([x[0], 1.0 - x[0]]),
    dim=1,
    n_obj=2,
    direction=np.array([-1.0, -1.0]),
    lb=[0.0],
    ub=[1.0],
)
optimizer = Optimizer(
    problem,
    comparator=sl.comparator.Hypervolume(),
    termination=max_fe(5),
)
with optimizer.create_runtime(seed=0) as runtime:
    state = runtime.run()
print(state.comparator is not None)
```

comparatorはProblemの一部ではなく、Optimizerの結びつけ枠です。
comparatorを設定しない場合、`Optimizer`は目的数から既定（`n_obj == 1`なら`sl.comparator.SingleObjective`、`n_obj > 1`なら`sl.comparator.NSGA2`）を選び、その出どころをframework defaultとして記録します。明示的に設定したcomparatorは常に優先されます。
comparatorはProblemの`direction`に従って順位を付けます。詳しくは[最適化方向](#comparator-direction)を参照してください。
目的ごとの重みや参照点がProblemの目的数と一致しないcomparatorは、`Optimizer.validate()`や`Optimizer.diagnose()`によって診断コード `objective_count_mismatch`、`reference_points_dimension_mismatch` として報告されます。
実行中、各コンポーネントは有効なcomparatorを`state.comparator`から読みます。comparatorはfeasibilityの段を決める`constraint_rule`子コンポーネントを持ち、探索は同じcomparatorと規則で解を順序付けます。

`Problem(comparator=...)`、`Problem(eps_obj=...)`、`Problem(eps_cv=...)`引数は削除されました。渡すと`Optimizer(problem, comparator=...)`を案内する`ValidationError`になります。comparatorとその規則はOptimizerまたは`minimize`/`maximize`で設定します。

アイランドでは、既定のcomparatorは`Optimizer`ごとに作られるため、2つの島が1つを共有することはありません。複数のOptimizerの`comparator`引数に同じインスタンスを渡した場合は制約規則も含めて意図どおり共有されるため、制約規則の異なる島で1つを共有することは勧めません。

## Comparatorの役割

`sl.comparator.Comparator`の基底クラスが`sort_population`と`compare_population`を実装します。集団ごとに`constraint_rule`子コンポーネントを1回適用し、段、比較値、各段の行・group・順序を持つ1つのランキングオブジェクトをキャッシュしてから、段ごとに`order`で並べ、同じ段の行を`compare`で比較します。並べ替えと2点比較は同じキャッシュ済みランキングを読むため、`order`が乱数を引く場合も一致します。

- **`__init__(weights, eps_obj, *, constraint_rule=None)`**: `weights`/`eps_obj`と規則を保持します。`constraint_rule`を省くと`sl.comparator.constraint_rule.FeasibilityFirst()`を作ります
- **`sort_population(population, *, direction=None) -> np.ndarray`**: 個体群全体を最良から最悪へ並べます
- **`compare_population(population, idx_a, idx_b, *, direction=None) -> int`**: 個体群内の2行を比較します（`-1`: aがより良い、`1`: bがより良い、`0`: 同等）
- **`order(group) -> np.ndarray`**: 1つの段の`group`を最良から最悪へ並べます。`group.f`に規則が返した比較値が入ります
- **`compare(group, idx_a, idx_b) -> int`**: 同じ段の2行を比較します。既定は`order`での位置です

1行だけの段では`order`を呼びません。`order`だけを実装した自作comparatorはどの規則でも動きます。自作規則は`apply(population)`で`(tier, values)`を返すだけで、先頭`n_obj`列より右の列は小さいほど良い値です。基底のキャッシュ鍵はcomparator自身の属性と制約規則を含むため、`self.k`のような属性を変えると`_criterion_key`を上書きせずに新しい順位になります。目的列より右の追加の比較列は既定では拒否され、`order`や`compare`で使う自作comparatorはクラス属性`accepts_extra_values = True`を設定します。`f`にNaNがある行は、値のあるすべての行より後ろに並びます。規則には値のある行だけを渡し、残りの行を最後の段に置きます。値のある行が1つもないときは、すべての行を規則に渡します。

`__init__`が抽象メソッドである点は、他のコンポーネントと異なります。
独自の`sl.comparator.Comparator`を実装するサブクラスは、必ず`super().__init__(weights, eps_obj, constraint_rule=...)`を呼び出さなければなりません。重みを使わない場合は、`weights`に空の配列を渡します。

また、選択をまたいで永続化すべきpopulation相対的なランキング状態のために、3つの具象メソッドを提供します。
`get_required_attrs`と`prepare_population`は既定で空/no-opですが、`rank_population`はこの2つを組み合わせるものであり、それ自体はno-opではありません。

- **`get_required_attrs(problem) -> list[PopulationAttribute]`**: Comparatorが`Population`/`Archive`に保持させる必要がある`PopulationAttribute`を宣言します。既定では空です
- **`prepare_population(population) -> None`**: 指定された個体群についてそれらの属性を新たに再計算し、書き込みます。既定ではno-opです
- **`rank_population(population, *, direction=None) -> np.ndarray`**: `prepare_population`に続けて`sort_population`を実行します。新しくマージしたプールでの環境選択では、ランク付け前に永続化状態を新しい集合に対して再計算するため、`sort_population`を直接呼ばずにこれを呼び出します

現在ランク付け対象になっている個体群だけから完全なランキングを導出でき、population extractionをまたいで状態を持ち越す必要がない`sl.comparator.Comparator`は、この3つのいずれも必要としません。
`sl.comparator.SPEA2`は、環境選択を生き延びる必要がある状態の組み込み例です。段のgroupで計算した適応度を元の集団へ書き戻し、その後の小さい個体群の比較で再利用します。

(comparator-direction)=
## 最適化方向

実行の中でどの目的を最大化するかは、`Problem.direction`だけが決めます。comparatorのコンストラクタは`direction`を取らず、渡すと`ValidationError`になります。

どのcomparatorでも`self.direction`を読めますが、代入はできません。値は、現在の呼び出しに渡された`direction`があればその値、なければ解いているProblemの方向です。実行が使ったcomparatorは、実行が終わった後もそのProblemの方向を保ちます。自分で作って直接呼び出すcomparatorにはProblemがないため、`self.direction`は`None`になり、全目的を最小化します。

`sort_population`、`rank_population`、`compare_population`は`direction`を受け取ります。実行の外で呼び出すときや、別の方向で順位を付けるときに、目的ごとに`+1`または`-1`を渡します。効果はその呼び出しに限られます。`order`、`compare`、またはこの3つのメソッドを上書きするサブクラスが、`direction`を宣言する必要はありません。静的型検査に指摘される場合は、`direction=None`を宣言します。

```python
import numpy as np
from saealib import Population, PopulationAttribute
import saealib as sl

population = Population(
    [PopulationAttribute("f", float, (1,)), PopulationAttribute("cv", float, ())], 3
)
population.extend({"f": np.array([[2.0], [1.0], [3.0]]), "cv": np.zeros(3)})
comparator = sl.comparator.SingleObjective()
print(comparator.sort_population(population))  # [1 0 2]
print(comparator.sort_population(population, direction=[+1]))  # [2 0 1]
```

`sl.comparator.SPEA2`は、`spea2_fitness`を計算したときの方向を`spea2_direction`列に保存します。保存した適応度を使うのは、全行の方向が今の方向と一致する場合だけです。それ以外では、渡された行から適応度を計算します。`direction`を渡した呼び出しは、別の方向で保存された適応度を上書きしません。

別のcomparatorを内部に持つcomparatorは、`direction=self.direction`を渡します。渡された方向はほかのスレッドからは見えないため、処理を渡す前に`self.direction`を読みます。

## 組み込みComparator

| Class | When to use |
|---|---|
| `sl.comparator.SingleObjective` | 単一目的問題 |
| `sl.comparator.WeightedSum` | 重み付き線形結合によるスカラー化。単一目的と多目的の両方に対応 |
| `sl.comparator.ParetoComparator` | 支配関係だけでランク付け（混雑度などの副次的指標なし） |
| `sl.comparator.NSGA2` | Paretoランク + 混雑度距離 {cite}`deb2002nsga2` |
| `sl.comparator.SPEA2` | 個体群全体に依存するSPEA2適応度 {cite}`zitzler2001spea2` |
| `sl.comparator.Hypervolume` | フロントランク + 排他的HV寄与度（SMS-EMOA方式） {cite}`beume2007smsemoa` |
| `sl.comparator.EpsilonDominance` | ε-dominanceによるランキング {cite}`laumanns2002epsilon` |
| `sl.comparator.NSGA3` | 参照点によるニッチの維持 {cite}`deb2014nsga3` |
| `sl.comparator.RNSGA2` | ユーザー指定の参照点による選好誘導 {cite}`deb2006rnsga2` |

`sl.comparator.SingleObjective(*, eps_obj=1e-6, constraint_rule=None)`は、ただ1つの目的の値で順位を付けます。
`sl.comparator.WeightedSum(weights=None, *, eps_obj=1e-6, constraint_rule=None)`は、方向×重み×値を全目的について足した値で順位を付けます。大きいほど上位です。
`weights`は各目的の重要度で、[獲得関数](../surrogate_modeling/acquisition_functions.md)の`weights`と同じ規則に従います。目的ごとに1つの、有限で負でない値を渡し、少なくとも1つは正の値にします。重みが`0`の目的は無視し、`weights`を省略すると全目的を等しく扱います。
緩和の許容幅`eps_cv`は制約規則が持ちます。`sl.comparator.constraint_rule.FeasibilityFirst(eps_cv=0.0)`の既定は`0.0`なので、`cv == 0`が実行可能を表します。`sl.controller.EpsilonSchedule`は毎世代`comparator.constraint_rule.eps_cv`を書き込み、その規則は`eps_cv`を宣言している必要があります。`eps_cv`は比較器を作るときに規則へ渡します。規則が段と比較値を決めるため、規則の引数を変えると比較器のキャッシュの鍵も変わります。

`sl.comparator.ParetoComparator(*, eps_obj=1e-6, sorter=non_dominated_sort, dominator=None, constraint_rule=None)`は、各段の中で支配関係のみにより個体群をランク付けします。
`sl.comparator.NSGA2`/`sl.comparator.Hypervolume`/`sl.comparator.NSGA3`/`sl.comparator.RNSGA2`/`sl.comparator.EpsilonDominance`の共通基底であり、具象クラスとして単独でも使えます。
`dominator`引数は[sl.comparator.dominator.Dominator](dominance.md)、`sorter`引数は[NonDominatedSorter](nondominated_sorting.md)を注入する差し替え点で、互いに独立した軸です。
`sl.comparator.NSGA2`は、`sl.comparator.ParetoComparator`に混雑度距離による副次的な順位付けを加えます。
ランキングは1つのオブジェクトとして`Population`のキャッシュ（`get_cache`/`set_cache`）に比較器の順序基準全体を鍵として保存され、個体群または基準が変更されるまで世代内で使い回されます。

### 個体群相対的なComparator

`sl.comparator.SPEA2`と`sl.comparator.Hypervolume`は段のgroup全体から順序を計算するため、`order(group)`と`compare(group, idx_a, idx_b)`は渡されたgroupを使います。
2つの孤立した目的値/CVタプルだけを比べる関数はAPIにありません。2点比較が必要な利用者は行を1つの集団に入れて`compare_population()`を呼びます。PSOは新しい粒子の行に続けて各粒子のpbestを並べ、`sl.surrogate.training_set.PairwiseComparison`は元の行に規則を1回適用して同じ段の組を2行だけの集団で比較し、`sl.surrogate.training_set.ReferencePointComparison`は`sort_population(ref_source)[0]`を参照行に選び、アーカイブの行とその参照行に規則を1回適用してラベル付けします。

`sl.comparator.SPEA2`は前述の`get_required_attrs`/`prepare_population`の組を使います。`get_required_attrs`が永続的な`spea2_fitness`属性と`spea2_direction`属性を宣言し、`prepare_population`が各段の比較値から$S(i)$/$R(i)$/$D(i)$/$F(i)$を計算し、計算時の方向と一緒に書き込み、ランキングを有効なまま保ちます。
環境選択（`rank_population`を呼ぶ`sl.survivor_selection.Truncation`）は、統合したプール全体に対して適応度を新しく再計算します。打ち切りを生き残った行はその適応度を保持するため、次世代の交配選択における`compare_population()`呼び出しは永続化された値を再利用します。
`sl.comparator.Hypervolume`のHV計算は、フロントごとにO(N)回のleave-one-out評価を行います。
目的数が多い問題では、この計算コストが大きくなります。

```{note}
`sl.comparator.Hypervolume`の内部実装とは別に、公開関数`saealib.hypervolume(f, reference_point)`があります。
これは最適化後の結果を評価する性能指標として単独で使え、`sl.comparator.Hypervolume`とは関係ありません。
詳細は[Utils](../../api/utils.md)を参照してください。
```

### 参照点を使うComparator

`sl.comparator.NSGA3(reference_points, *, ...)`は、`reference_points`（`shape (n_ref, n_obj)`、単体シンプレックス上の点）が必須引数です。
通常は`saealib.uniform_weight_vectors(n_obj, n_divisions)`で一様に生成したものを渡します。
ニッチの同点選択に使う乱数ストリームは`seed=`で制御でき、省略時は実行がストリームを供給します。
`sl.comparator.NSGA3`とは異なり、`sl.comparator.RNSGA2(reference_points, epsilon=0.001, *, ...)`は参照点が単体シンプレックス上にある必要はなく、ユーザーが望む目的関数値（aspiration point）をそのまま指定できます。
`epsilon`は、同じ参照点に近い解同士を間引くε-clearingの半径です。
`sl.comparator.EpsilonDominance(eps, mode="additive", *, ...)`は、`sl.comparator.ParetoComparator`の`dominator`を[sl.comparator.dominator.Epsilon](dominance.md)に差し替えるだけの薄いラッパーです。
[sl.decomposition.DecompositionComparator](decomposition.md)は、MOEA/D風のスカラー化によるランク付けを行うComparatorです。
詳細はそちらのページで扱います。

## 独自Comparatorの実装方法

`sl.comparator.Comparator`をサブクラス化し、`super().__init__(...)`を呼び、`order(group)`を実装します。
基底クラスが比較器の制約規則を適用し、個体群を段に分け、段ごとに`order`で並べ、その順位から`compare_population`と既定の2点比較`compare`を導きます。順位の位置から2点比較を導けない場合だけ`compare(group, idx_a, idx_b)`を上書きします。

```python
import numpy as np
import saealib as sl
from saealib import (
    InequalityConstraint,
    Optimizer,
    Problem,
    max_fe,
)


class FirstObjectiveComparator(sl.comparator.Comparator):
    """Order rows by the first objective in the problem's direction."""

    def __init__(self, *, eps_obj=1e-6, constraint_rule=None):
        super().__init__(np.empty(0), eps_obj, constraint_rule=constraint_rule)

    def order(self, group):
        values = np.asarray(group.get_array("f"), dtype=float)
        direction = -1.0 if self.direction is None else self.direction[0]
        return np.argsort(-(values[:, 0] * direction), kind="stable")


problem = Problem(
    func=lambda x: float(np.sum(np.asarray(x) ** 2)),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
    constraints=[InequalityConstraint(lambda x: 1.0 - float(np.sum(x)))],
)
optimizer = Optimizer(
    problem,
    strategy=sl.strategy.Direct(),
    comparator=FirstObjectiveComparator(),
    initializer=sl.initializer.LHS(12, 8),
    termination=max_fe(20),
)
with optimizer.create_runtime(seed=0) as runtime:
    state = runtime.run()
print(len(state.archive))
```

## 関連コンポーネント

- [sl.comparator.dominator.Dominator](dominance.md): `sl.comparator.ParetoComparator`系の`dominator`引数
- [NonDominatedSorter](nondominated_sorting.md): `sl.comparator.ParetoComparator`系の`sorter`引数
- [sl.decomposition.Decomposition](decomposition.md): `sl.decomposition.DecompositionComparator`が使うスカラー化関数
- [Problem](problem.md): 生の目的値・制約値の評価と、comparatorを`Optimizer`が持つ理由
- [sl.parent_selection.ParentSelection](../search_algorithms/parent_selection.md) / [sl.survivor_selection.SurvivorSelection](../search_algorithms/survivor_selection.md): `sl.comparator.Comparator`を使って個体を選択するオペレーター
- [Population](../observation_and_state/population.md): `get_required_attrs`が拡張する`PopulationAttribute`スキーマ

## 参照

- {py:class}`sl.comparator.Comparator`
- {py:class}`saealib.comparator.SingleObjective`
- {py:class}`saealib.comparator.WeightedSum`
- {py:class}`sl.comparator.ParetoComparator`
- {py:class}`saealib.comparator.NSGA2`
- {py:class}`saealib.comparator.SPEA2`
- {py:class}`saealib.comparator.Hypervolume`
- {py:class}`saealib.comparator.EpsilonDominance`
- {py:class}`saealib.comparator.NSGA3`
- {py:class}`saealib.comparator.RNSGA2`
- {py:func}`saealib.hypervolume`
- {py:class}`sl.comparator.constraint_rule.ConstraintRule`
- {py:class}`sl.comparator.constraint_rule.FeasibilityFirst`
- {py:func}`saealib.comparator.default_comparator`
