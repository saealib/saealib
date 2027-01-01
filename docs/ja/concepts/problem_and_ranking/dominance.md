---
primary_layer: layer2
related_layers: [layer3]
page_type: concept
---

# 支配判定器

[sl.comparator.ParetoComparator](comparators.md)系のComparator（`sl.comparator.NSGA2`/`sl.comparator.Hypervolume`/`sl.comparator.NSGA3`/`sl.comparator.RNSGA2`/`sl.comparator.EpsilonDominance`）は、支配関係の定義そのものを`sl.comparator.dominator.Dominator`という差し替え可能なコンポーネントに委ねています。Pareto支配以外の選好関係を使いたいときは、これらのComparator本体ではなく`dominator`引数だけを差し替えればよいです。

## Dominatorの役割

`sl.comparator.dominator.Dominator`が実装を要求するメソッドは`dominance_matrix(f, direction=None)`と`dominates_many(fa, f_matrix, direction=None)`の2つです。`f`はshape `(n, n_obj)`の目的関数値の行列で、`dominance_matrix`は`D[i, j]`が「行`i`が行`j`を支配するか」を示すshape `(n, n)`のブール行列を返します。`dominates_many`は1つの目的ベクトル`fa`を`f_matrix`の各行と比較し、`(fa_dominates, dominates_fa)`というそれぞれshape `(n,)`のブール配列を返します。`f`、`fa`、`f_matrix`はNaNを含まない前提であり、呼び出し側がその保証を担います。

2点だけを比較する`dominates(fa, fb, direction=None) -> bool`も持ちます。これは`dominates_many`から導出される既定実装で、`dominates_many(fa, fb[None, :], direction)`を呼び、その最初の結果を返します。`fa`にNaNが含まれる場合は常に`False`（支配しない）を返す一方、`fb`側のNaNは`+inf`に置き換えられ「常に支配される」個体として扱われる、という非対称な扱いになっています。

## 組み込みDominator

| クラス | パラメータ | 特徴 |
|---|---|---|
| `sl.comparator.dominator.Pareto` | なし | 標準Pareto支配。全目的で以下、かつ少なくとも1目的で真に小さい場合に支配とみなす（既定） |
| `sl.comparator.dominator.Epsilon` | `eps, mode="additive"` | ε-boxに量子化してから内部で`sl.comparator.dominator.Pareto`に委譲する |

`sl.comparator.dominator.Epsilon`は、{cite}`laumanns2002epsilon`のε-支配を実装したものです。量子化モードは2種類あります。

- **additive**（既定）：各目的の箱番号を`floor(f_i / eps_i)`で計算する
- **multiplicative**：`floor(log(f_i) / log(1 + eps_i))`で計算する。目的関数値が全て正であることが前提で、そうでない場合は`ValueError`になる

`eps`はスカラーまたはshape `(n_obj,)`の配列で指定し、全要素が正でなければなりません（そうでない場合は構築時に`ValueError`）。

[sl.comparator.EpsilonDominance](comparators.md)は、`sl.comparator.ParetoComparator`の`dominator`引数に`sl.comparator.dominator.Epsilon(eps, mode)`を渡すだけの薄いラッパーです。

```{note}
新しいコードでは、`sl.comparator.dominator.Pareto().dominates(...)`または`sl.comparator.dominator.Pareto().dominance_matrix(...)`を直接使ってください。
```

## 独自Dominatorの実装方法

独自の支配関係が必要な場合は、`sl.comparator.dominator.Dominator`を継承して`dominance_matrix()`と`dominates_many()`の両方を実装します。次の例は、各目的にスケーリング係数をかけてからPareto支配を適用します。

```python
import numpy as np
import saealib as sl


class WeightedDominator(sl.comparator.dominator.Dominator):
    """Applies a scaling factor to each objective, then applies standard Pareto dominance."""

    def __init__(self, scale):
        self.scale = np.asarray(scale, dtype=float)
        self._pareto = sl.comparator.dominator.Pareto()

    def dominance_matrix(self, f, direction=None):
        return self._pareto.dominance_matrix(
            np.asarray(f, dtype=float) * self.scale, direction
        )

    def dominates_many(self, fa, f_matrix, direction=None):
        return self._pareto.dominates_many(
            np.asarray(fa, dtype=float) * self.scale,
            np.asarray(f_matrix, dtype=float) * self.scale,
            direction,
        )
```

`sl.comparator.dominator.Epsilon`と同様に、既存の`sl.comparator.dominator.Pareto`へ変換後の値を委譲する実装にすると、直接目的関数値を比較するロジックを自分で書かずに済みます。

## 関連コンポーネント

- [sl.comparator.Comparator](comparators.md)：`sl.comparator.ParetoComparator`系の`dominator`引数から`sl.comparator.dominator.Dominator`を注入する
- [NonDominatedSorter](nondominated_sorting.md)：`sl.comparator.dominator.Dominator`と対になる、フロントへの振り分け方の差し替え点
- [Population](../observation_and_state/population.md)：`ParetoArchive`は`sl.comparator.dominator.Dominator`を使って非劣解を判定します

## 参照

- {py:class}`sl.comparator.dominator.Dominator`
- {py:class}`saealib.comparator.dominator.Pareto`
- {py:class}`saealib.comparator.dominator.Epsilon`
