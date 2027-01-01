---
primary_layer: layer2
related_layers: [layer3]
page_type: concept
---

# Decomposition

`sl.decomposition.DecompositionComparator`は、複数目的を1つのスカラー値へ集約する処理を、`sl.decomposition.Decomposition`という差し替え可能なコンポーネントに委ねています。
MOEA/D{cite}`zhang2007moead`のようにサブ問題ごとの重みベクトルで探索を誘導する方式は、`sl.decomposition.Decomposition`と`sl.decomposition.DecompositionComparator`を組み合わせて実現します。

## Decompositionの役割

`sl.decomposition.Decomposition`が実装する必要があるメソッドは`aggregate(f, weights, ideal_point) -> np.ndarray`の1つだけです。`f`は形状`(N, n_obj)`の目的値行列、`weights`は形状`(n_obj,)`の非負の重みベクトル、`ideal_point`は形状`(n_obj,)`の理想点であり、形状`(N,)`のスカラー値を返します。スコアは低いほど良いという規約に統一されています。

`f`は、呼び出し側の`sl.decomposition.DecompositionComparator`が`direction`変換を適用済みの、最小化フレームである前提で渡されます。
独自の`sl.decomposition.Decomposition`を実装する際、`aggregate`の内部で改めて`direction`変換をする必要はありません。

## 組み込みDecomposition

いずれも{cite}`zhang2007moead`のMOEA/D論文がベースになっています。

| クラス | パラメータ | 特徴 |
|---|---|---|
| `sl.decomposition.WeightedSum` | なし | `score = f @ weights`という線形重み付き和。最も単純だが非凸フロントの一部に到達できない |
| `sl.decomposition.Tchebycheff` | なし | `score = max_j(w_j * \|f_ij - z_j*\|)`というChebyshev距離。非凸フロントにも到達できる |
| `sl.decomposition.PBI` | `theta=5.0` | `d1 + theta * d2`（重みベクトル方向への射影距離＋直交距離のペナルティ） |

`sl.decomposition.Tchebycheff`は、ゼロの重みをそのまま使うと退化してしまうため、内部で`1e-6`へ置換します（{cite}`zhang2007moead` Appendix Aの慣習）。

`sl.decomposition.PBI`の`theta`は、収束（重みベクトル方向への射影距離`d1`）と多様性（直交距離`d2`へのペナルティ）のトレードオフを制御するパラメータです。
値が大きいほど、重みベクトルの方向から外れた解に強いペナルティがかかります。
`theta=5.0`は{cite}`zhang2007moead`の既定値です。

## DecompositionComparator

`sl.decomposition.DecompositionComparator(decomposition, weights, ideal_point=None, *, eps_obj=1e-6, constraint_rule=None)`は、[sl.comparator.Comparator](comparators.md)のサブクラスとしてMOEA/D風の順位付けを実装します。実行可能性の段は制約規則が扱います。

順序付けの規則は、実行可能性を優先（実行可能性優先{cite}`deb2000feasibility`）した上で、集約スコアの昇順で並べます。

`ideal_point`を省略（`None`）すると、`sort_population`は個体群の実行可能個体から理想点を動的に計算します。
一方、2点だけを比較する`compare`では、その2点の目的関数値の最小値をローカルな理想点近似として使います。
この2つの計算方法は完全には一致しない場合があります。
`sort_population`はスコアを個体群のキャッシュに保存し、その鍵は`direction`、`weights`、`eps_obj`、分解オブジェクト、`ideal_point`、制約規則の基準を含む比較器の基準全体です。個体群が同じままこれらのいずれかを変えると順序を計算し直し、基準の異なる比較器どうしでキャッシュを共有しません。

独自の`sl.decomposition.Decomposition`はオブジェクトの同一性でキャッシュを識別します。同じ分解オブジェクトの中の配列などの属性をその場で変えても、新しい配列をその属性へ代入しても検知されず、キャッシュされた順位が返ります。再計算させるには、`SetParameter("comparator", "decomposition", new_decomposition)`のように別の分解オブジェクトへ差し替えます。比較器自身が持つ`weights`と`ideal_point`の配列は値をキーにするため、その場での変更も新しい`weights`配列の代入も検知され、`SetParameter("comparator", "weights", ...)`と`SetParameter("comparator", "ideal_point", ...)`で更新できます。`ideal_point`に直接代入するsetterはありません。

`weights`は非負の大きさのみを持ち、符号（最小化/最大化）は`direction`が表現するという役割分担になっています。
[Problem](problem.md)の`direction`/`weight`の役割分担と対応します。

## 独自Decompositionの実装方法

独自のスカラー化関数が必要な場合は、`sl.decomposition.Decomposition`を継承して`aggregate()`だけを実装すればよいです。
次の例は、重み付き積で集約する（全目的が正であることを前提とする）単純な実装です。

```python
import numpy as np
import saealib as sl


class WeightedProductDecomposition(sl.decomposition.Decomposition):
    """Aggregation via weighted product (a simple example assuming all objectives are positive)."""

    def aggregate(self, f, weights, ideal_point):
        f = np.asarray(f, dtype=float)
        w = np.asarray(weights, dtype=float)
        return np.prod(np.abs(f - ideal_point + 1e-6) ** w, axis=1)
```

`f`は既に最小化フレームに変換済みの値として渡されるため、この実装内で`direction`を意識する必要はありません。

## 関連コンポーネント

- [sl.comparator.Comparator](comparators.md)：`sl.decomposition.DecompositionComparator`が継承する基底クラス
- [Problem](problem.md)：`direction`/`weights`の役割分担

## 参照

- {py:class}`sl.decomposition.Decomposition`
- {py:class}`saealib.decomposition.WeightedSum`
- {py:class}`saealib.decomposition.Tchebycheff`
- {py:class}`saealib.decomposition.PBI`
- {py:class}`sl.decomposition.DecompositionComparator`
