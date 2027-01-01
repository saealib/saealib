---
primary_layer: layer2
related_layers: [layer3]
page_type: concept
---

# NonDominatedSorter

[sl.comparator.ParetoComparator](comparators.md)系のComparator（`sl.comparator.NSGA2`/`sl.comparator.Hypervolume`/`sl.comparator.NSGA3`/`sl.comparator.RNSGA2`/`sl.comparator.EpsilonDominance`）は、個体群をフロントへ振り分ける処理を`sorter`という差し替え可能な引数に委ねています。[sl.comparator.dominator.Dominator](dominance.md)が「2点間の支配関係の定義」を担うのに対し、`sorter`は「その支配関係を使ってどうフロントに割り振るか」というもう1つの独立した差し替え軸です。

## NonDominatedSorterの役割

`NonDominatedSorter`は、抽象基底クラスではなく`Protocol`（構造的部分型）として定義されています。`__call__(f, direction=None, *, dominator=None) -> tuple[ranks, fronts]`というシグネチャを満たす呼び出し可能オブジェクトであれば、クラスを継承しなくても`sorter`として渡せます。

`ranks`は各個体のフロント番号（`0`が最良）を表す配列、`fronts`は`fronts[i]`がフロント`i`に属する個体のインデックスリストであるという契約を満たします。

## 組み込みNonDominatedSorter

`non_dominated_sort`/`dda_non_dominated_sort`はいずれも、上記の`(ranks, fronts)`契約を満たす関数です（クラスとしての階層は持たない）。

| 関数 | アルゴリズム |
|---|---|
| `non_dominated_sort` | {cite}`deb2002nsga2`の非劣ソート。フロントを1つずつ取り除く方式 |
| `dda_non_dominated_sort` | 支配度アプローチ（Zhou et al., 2017が支配度行列を、Mishra & Senwar, 2020がDDA-ENSのフロント割り当てを提案） |

`non_dominated_sort`の計算量はO(MN²)ですが、支配行列をNumPyでベクトル化して構築するため実測では高速に動作します。`dda_non_dominated_sort`は、`non_dominated_sort`と完全に同一の`(ranks, fronts)`を返すことが保証されているそのまま置き換え可能な代替関数であり、個体数`N`や目的数`M`が大きい場合（`M > 100`）のスケーラビリティ向けに用意されています。

両者とも、NaNを含む行の扱いは共通しています。NaNを含む行は通常のフロント分割から除外されます。`fronts`では最終の実フロントの後に1行ずつのセンチネルフロントとして追加されますが、`ranks`ではすべてのNaN行が同じ番号（そのセンチネルフロントのランク、`len(real fronts)`）を共有します。

`sorter`と`dominator`は独立した差し替え軸です。`non_dominated_sort`/`dda_non_dominated_sort`はどちらも、内部で`dominator.dominance_matrix()`を呼ぶだけで、支配関係の定義自体には関与しません。`dominator`を省略すると`sl.comparator.dominator.Pareto`が既定として使われます。

## 補助関数

Pareto系Comparatorの内部実装で使われる補助関数も、公開APIとして単体で利用できます。

**`crowding_distance(f_front)`**：単一フロント内の混雑度距離を計算します。`sl.comparator.NSGA2`が使います。境界解（各目的の最小値と最大値を取る解）には`inf`が割り当てられます。

**`crowding_distance_all_fronts(f, fronts)`**：`non_dominated_sort`が返す全フロントに対して`crowding_distance`を適用します。

**`spea2_fitness(f, direction=None, dominator=None)`**：`sl.comparator.SPEA2`が使う適応度計算{cite}`zitzler2001spea2`。強度（支配する個体数）、生の適応度（それを支配する個体の強度の総和）、密度（$k$近傍距離の逆数）の3要素から算出します。

```{warning}
`spea2_fitness`の戻り値は「低いほど良い」という規約であり、saealib全体の「高いほど良い」というスコア規約とは逆です。他のComparatorへそのまま渡さないよう注意してください。
```

## NonDominatedSorterの拡張方法

`NonDominatedSorter`はProtocolであるため、`(ranks, fronts)`契約を満たす関数を1つ書くだけで独自実装として使えます。基底クラスを継承する必要はありません。

```python
import numpy as np
from saealib import non_dominated_sort


def logged_non_dominated_sort(f, direction=None, *, dominator=None):
    """The minimal function satisfying the Protocol, simply adding pre-processing to the existing implementation."""
    print(f"sorting {len(f)} individuals")
    return non_dominated_sort(f, direction, dominator=dominator)
```

`sl.comparator.ParetoComparator(sorter=logged_non_dominated_sort, ...)`のように渡せば、既存の`sl.comparator.Comparator`実装を変更せずにソート方式を差し替えられます。

## 関連コンポーネント

- [sl.comparator.dominator.Dominator](dominance.md)：`sorter`と対になる、2点間の支配関係の定義
- [sl.comparator.Comparator](comparators.md)：`sorter`引数を持つ`sl.comparator.ParetoComparator`系のComparator

## 参照

- {py:class}`saealib.NonDominatedSorter`
- {py:func}`saealib.non_dominated_sort`
- {py:func}`saealib.dda_non_dominated_sort`
- {py:func}`saealib.crowding_distance`
- {py:func}`saealib.crowding_distance_all_fronts`
- {py:func}`saealib.spea2_fitness`
