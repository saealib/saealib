---
primary_layer: layer3
page_type: concept
---

# ParentSelection

`sl.algorithm.GA`(`sl.algorithm.GA`)は、交叉に使う親個体を個体群から選ぶ処理を、`sl.parent_selection.ParentSelection`という差し替え可能な演算子に委ねています。 選択圧（優れた個体をどれだけ優遇するか）を変えたいときは、`sl.algorithm.GA`本体ではなくこの`sl.parent_selection.ParentSelection`だけを差し替えればよいです。

## ParentSelectionの役割

`sl.parent_selection.ParentSelection`が実装する必要があるメソッドは`select(population, n_pair, n_parents, rng=None, *, comparator)`の1つだけです。`n_parents`個体からなる親のグループを`n_pair`組選び、そのインデックスを形状`(n_pair, n_parents)`の配列として返します。

## 組み込みParentSelection

| クラス | パラメータ | 特徴 |
|---|---|---|
| `sl.parent_selection.Tournament` | `tournament_size` | `tournament_size`個体をランダムに抽出し、最良個体を選ぶ操作を`n_pair * n_parents`回繰り返す{cite}`miller1995tournament` |
| `sl.parent_selection.Sequential` | なし | 比較を行わず、個体群のインデックスを順番に割り当てるだけ |
| `sl.parent_selection.LinearRank` | なし | 順位から導いた線形ランクベースの確率で選択する |
| `sl.parent_selection.Roulette` | なし | 目的関数の方向を反映して重みをずらす、単目的の適応度比例選択{cite}`blickle1996selection` |
| `sl.parent_selection.Random` | なし | 復元抽出の一様ランダム選択 |

`sl.parent_selection.Tournament`は、`comparator.compare_population`による1対1比較を繰り返してトーナメント内の最良個体を選びます{cite}`blickle1996selection`。 `compare_population`は集団に規則を適用し、同じ段の行を比較器の`compare`で比べるため、[sl.comparator.SPEA2](../problem_and_ranking/comparators.md)や[sl.comparator.Hypervolume](../problem_and_ranking/comparators.md)を含むどの`sl.comparator.Comparator`でも動作します。

`sl.parent_selection.Sequential`は比較を一切行わないため、選択圧という概念自体を持たない最も単純な選択方式です。 どの`sl.comparator.Comparator`とも組み合わせられます。

`sl.parent_selection.LinearRank`は、生の適応度ではなく`comparator.sort_population`が返す順位を確率に変換します。 これにより、目的関数値が負の値を取ったりスケールが大きく異なったりする問題でも、数値的な問題を起こさずに選択確率を計算できます。

`sl.parent_selection.Roulette`は単目的で実行可能な個体群だけを扱います。
生の目的関数値に比較器の方向を掛け、最小値を引いて1を足し、すべての重みを正にします。スコアがすべて等しいときは重みを均等にします。
複数目的の個体群、空の個体群、非有限の値、`cv > 0`の行は`ValidationError`で拒否します。
`sl.parent_selection.Random`は復元抽出でインデックスを一様に選び、個体群が空でないことと件数が0以上の整数であることを検査し、どちらかの件数が0のときは乱数を消費しません。

```python
import numpy as np
import saealib as sl

problem = sl.Problem(
    lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-5.0, -5.0],
    ub=[5.0, 5.0],
)

def make_optimizer(parent_selection):
    return sl.Optimizer(
        problem,
        strategy=sl.strategy.Direct(
            algorithm=sl.algorithm.GA(
                crossover=sl.crossover.SBX(prob=0.9, eta=10.0),
                mutation=sl.mutation.Polynomial(prob_var=0.5, eta=10.0),
                parent_selection=parent_selection,
                survivor_selection=sl.survivor_selection.Truncation(),
            )
        ),
        initializer=sl.initializer.LHS(6, 6),
        termination=sl.max_fe(12),
    )

roulette_optimizer = make_optimizer(sl.parent_selection.Roulette())
random_optimizer = make_optimizer(sl.parent_selection.Random())
```

```{note}
`sl.parent_selection.Sequential`、`sl.parent_selection.Roulette`、`sl.parent_selection.Random`は`@register()`済みで、registry名はそれぞれ`parent_selection.Sequential`、`parent_selection.Roulette`、`parent_selection.Random`です。`sl.parent_selection.Tournament`と`sl.parent_selection.LinearRank`は現状Registry未登録です。
Registry経由でクラスを文字列から解決する使い方をする場合はこの違いに注意してください。
```

## 独自ParentSelectionの実装方法

独自の選択方式が必要な場合は、`sl.parent_selection.ParentSelection`を継承して`select()`だけを実装すればよいです。 次の例は、比較を行わず親を完全にランダムに選ぶ選択方式です。

```python
import numpy as np
import saealib as sl


class RandomPairSelection(sl.parent_selection.ParentSelection):
    """A selection scheme that chooses parent individuals completely at random."""

    def select(
        self,
        population,
        n_pair,
        n_parents,
        rng: np.random.Generator | None = None,
        *,
        comparator: sl.comparator.Comparator,
    ):
        rng = self.rng if rng is None else rng
        n_pop = len(population)
        return rng.integers(0, n_pop, size=(n_pair, n_parents))
```

```{note}
`rng`の既定値は`None`で、runがその選択に束縛した生成器を使います。 そのため実行の外から単独で呼ぶときは自前の生成器を渡します。 `comparator`は末尾のキーワード専用・必須引数で、選択はそれを借用するだけで、保持も複製もしません。 両方の選択がこれを受け取ります。文脈依存のフックはそれぞれ名前付き引数を取り、`sl.evaluation_planner.EvaluationPlanner.plan(candidates, acquisition)`、`sl.surrogate.training_set.TrainingSet.build(archive, population, candidate_x=None, *, comparator=None, feature_encoder=None)`、`sl.surrogate.manager.SurrogateManager.fit`/`predict`はロールのページに記すとおり`population`、`comparator`、`feature_encoder`を受け取ります。
```

`comparator`で候補を比較する実装にすれば、`sl.parent_selection.Tournament`のように選択圧を持つ独自方式にもできます。

## 関連コンポーネント

- [sl.algorithm.Algorithm](algorithm.md)：`sl.algorithm.GA`が`sl.parent_selection.ParentSelection`をどう組み合わせるか
- [sl.crossover.Crossover](crossover.md)：`sl.parent_selection.ParentSelection`が選んだ親個体を受け取る演算子
- [sl.comparator.Comparator](../problem_and_ranking/comparators.md)：`sl.parent_selection.Tournament`/`sl.parent_selection.LinearRank`が個体を比較する際に使う

## 参照

- {py:class}`sl.parent_selection.ParentSelection`
- {py:class}`saealib.parent_selection.Tournament`
- {py:class}`saealib.parent_selection.Sequential`
- {py:class}`saealib.parent_selection.LinearRank`
- {py:class}`saealib.parent_selection.Roulette`
- {py:class}`saealib.parent_selection.Random`
