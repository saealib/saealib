---
primary_layer: layer3
page_type: concept
---

# SurvivorSelection

`sl.algorithm.GA`(`sl.algorithm.GA`)は、次世代に残す個体を選択プールから選ぶ処理を、`sl.survivor_selection.SurvivorSelection`という差し替え可能な演算子に委ねています。 世代交代の方式を変えたいときは、`sl.algorithm.GA`本体ではなくこの`sl.survivor_selection.SurvivorSelection`だけを差し替えればよいです。

## SurvivorSelectionの役割

`sl.survivor_selection.SurvivorSelection`が実装を要求するメソッドは`select(pool, n_survivors, rng=None, *, first_child=None, comparator) -> np.ndarray`の1つだけです。 [sl.parent_selection.ParentSelection](parent_selection.md)と同様に、`comparator`は末尾のキーワード専用・必須引数で選択が借用するだけの値であり、`rng`の既定値`None`はrunがその選択に束縛した生成器を使います。 `pool`は、親個体群と子個体群など`sl.algorithm.Algorithm`側が構築した統合済みの`Population`で、その中から生き残る`n_survivors`件のインデックスを返します。
`first_child`は`pool`で子個体が始まる行の番号で、選択が境界を推測せずに親と子を見分けられます。`sl.algorithm.GA`は親を先に置き、親の行数を渡します。引数の既定値は`None`なので、この引数を書いていない選択もそのまま動き、値は渡されません。

$(\mu+\lambda)$方式（親と子を合わせたプールから選ぶ）か$(\mu,\lambda)$方式（子だけのプールから選ぶ）かは、`pool`に何を含めるかという`sl.algorithm.Algorithm`側の構築方法で決まります。 `sl.survivor_selection.SurvivorSelection`のインターフェース自体はどちらの方式かを区別しません。

## 組み込みのSurvivorSelection

| クラス | パラメータ | 特徴 |
|---|---|---|
| `sl.survivor_selection.Truncation` | `randomize_ties=False` | 打ち切り選択：`comparator.rank_population(pool)`でランク付けし、上位`n_survivors`個体を採用 |
| `sl.survivor_selection.RVEA` | `reference_points`、`alpha=2.0` | 角度罰則距離を使う参照ベクトル誘導選択{cite}`cheng2016rvea` |

`randomize_ties=True`を設定すると、打ち切り境界でタイになった個体（`compare_population`が`0`を返す場合）を、打ち切る前にシャッフルします。 既定の`False`では、`rank_population`が返す順序をそのまま使う決定的な打ち切りになります。 このタイブレークは`rng`を消費するため、`randomize_ties=True`の使用はチェックポイント再開時の乱数状態にも影響することに注意してください。

`sl.survivor_selection.Truncation`は`@register()`済みで、registry名は`survivor_selection.Truncation`です。
`sl.survivor_selection.RVEA`は`survivor_selection.RVEA`として登録されています。

`sl.survivor_selection.RVEA`は比較器の方向を適用した目的関数の各行から目的ごとの最小値を引いて平行移動し、最も角度が小さい参照方向に対応付け、角度罰則距離`(1 + M * r^alpha * theta / gamma) * ||f'||`で候補を順位付けします。ここで`gamma`はその参照方向と他の設定済み参照方向との最小角度、`r`は`self.progress.ratio`です。
参照ベクトルは固定で、Cheng et al.のIII-D節にある参照ベクトルの適応は含まれていません。目的に対する変換は選択の入力には効きません。
目的の大きさが異なるときは、参照点に目的の範囲を掛けて角度と罰則を比較可能な尺度で測ります。
空でないニッチごとの制約処理はCheng et al.のAlgorithm 5に従います。そのニッチに実行可能な候補（`cv <= 0`）が1つでもあれば、実行可能な候補のうちAPDが最小の候補を選びます。全候補が実行不能な場合だけ、制約違反`cv`が最小の候補を選びます。そのため、実行不能な解しか含まない参照ニッチでも、ほかのニッチで実行可能な解が捨てられる場合であっても、制約違反が最小の実行不能な解を1つ残します。
`n_survivors`が空でないニッチ数と異なるときの削減と補充では、実行可能な候補をAPDの昇順で、実行不能な候補（`cv`の昇順）より先に残します。詳細はクラスの説明にあります。
進行比率`r`は`self.progress.ratio`、すなわち評価済みFEの割合`fe / max_fe`を`[0, 1]`に切り詰めた値であり、論文の世代比率`t / t_max`ではありません。
`RVEA`を使う束縛されたrunでは既知の`max_fe`（`sl.max_fe(...)`などの終了条件または問題のハード上限）が必要で、未知の場合は準備が`ConfigurationError`で拒否します。
`1.0`のフォールバックは、束縛されていない直接呼び出し、または`max_fe`のない`standalone`ブロックにだけ適用されます。
選択は決定的で`rng`と`first_child`を無視します。目的関数値は有限で参照点の次元と一致する必要があり、参照点は有限な2次元配列で座標が非負、行のノルムが正、方向が重複しない必要があります。`alpha`は構築時だけでなく後から代入するときも有限な正の数である必要があります。

```python
import numpy as np
import saealib as sl

def two_objective(x):
    values = np.asarray(x, dtype=float)
    return np.array([float(np.sum(values**2)), float(np.sum((values - 1.0) ** 2))])

problem = sl.Problem(
    two_objective,
    dim=2,
    n_obj=2,
    direction=np.array([-1.0, -1.0]),
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
)
reference_points = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
optimizer = sl.Optimizer(
    problem,
    strategy=sl.strategy.Direct(
        algorithm=sl.algorithm.GA(
            crossover=sl.crossover.SBX(prob=0.9, eta=10.0),
            mutation=sl.mutation.Polynomial(prob_var=0.5, eta=10.0),
            parent_selection=sl.parent_selection.Random(),
            survivor_selection=sl.survivor_selection.RVEA(
                reference_points=reference_points
            ),
            population_size=4,
        )
    ),
    initializer=sl.initializer.LHS(4, 4),
    termination=sl.max_fe(16),
)
```

目的の大きさが異なるときは、参照点に目的の範囲を掛けます。

```python
import numpy as np
import saealib as sl

base_reference_points = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
scaled_reference_points = base_reference_points * np.array([1.0, 100.0])

def scaled_objectives(x):
    values = np.asarray(x, dtype=float)
    return np.array([
        float(np.sum(values**2)),
        100.0 * float(np.sum((values - 1.0) ** 2)),
    ])

scaled_problem = sl.Problem(
    scaled_objectives,
    dim=2,
    n_obj=2,
    direction=np.array([-1.0, -1.0]),
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
)
scaled_optimizer = sl.Optimizer(
    scaled_problem,
    strategy=sl.strategy.Direct(
        algorithm=sl.algorithm.GA(
            crossover=sl.crossover.SBX(prob=0.9, eta=10.0),
            mutation=sl.mutation.Polynomial(prob_var=0.5, eta=10.0),
            parent_selection=sl.parent_selection.Random(),
            survivor_selection=sl.survivor_selection.RVEA(
                reference_points=scaled_reference_points
            ),
            population_size=4,
        )
    ),
    initializer=sl.initializer.LHS(4, 4),
    termination=sl.max_fe(16),
)
```

## 独自SurvivorSelectionの実装方法

独自の世代交代方式が必要な場合は、`sl.survivor_selection.SurvivorSelection`を継承して`select()`だけを実装すればよいです。 次の例は、最良個体1件を必ず残し、残りはランダムに選ぶ生存選択です。

```python
import numpy as np
import saealib as sl


class ElitistSurvivorSelection(sl.survivor_selection.SurvivorSelection):
    """Always keeps the single best individual, choosing the rest at random."""

    def select(
        self,
        pool,
        n_survivors,
        rng: np.random.Generator | None = None,
        *,
        first_child: int | None = None,
        comparator: sl.comparator.Comparator,
    ):
        del first_child
        rng = self.rng if rng is None else rng
        sorted_idx = comparator.rank_population(pool)
        best = sorted_idx[:1]
        rest_pool = sorted_idx[1:]
        rest = rng.choice(rest_pool, size=n_survivors - 1, replace=False)
        return np.concatenate([best, rest])
```

`pool`は呼び出しごとに`sl.algorithm.Algorithm`が新しく組み立てるため、独自の`select()`は`sort_population`を直接ではなく`rank_population`でランク付けすべきです——理由は[sl.comparator.Comparator](../problem_and_ranking/comparators.md)を参照してください。 トーナメント方式の生存者選択や年齢ベースの入れ替えのように、そもそもランキングを前提としない方式も同じ`select()`シグネチャの中で実装できます。

## 関連コンポーネント

- [sl.algorithm.Algorithm](algorithm.md)：`sl.algorithm.GA.tell()`が`pool`をどう構築し`sl.survivor_selection.SurvivorSelection`をどう呼ぶか
- [sl.comparator.Comparator](../problem_and_ranking/comparators.md)：`rank_population`/`compare_population`による個体のランク付け

## 参照

- {py:class}`sl.survivor_selection.SurvivorSelection`
- {py:class}`saealib.survivor_selection.Truncation`
- {py:class}`saealib.survivor_selection.RVEA`
