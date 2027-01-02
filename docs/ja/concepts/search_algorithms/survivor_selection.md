---
primary_layer: layer3
page_type: concept
---

# SurvivorSelection

`sl.algorithm.GA`(`sl.algorithm.GA`)と`sl.algorithm.ES`は、次世代に残す個体を選択プールから選ぶ処理を、`sl.survivor_selection.SurvivorSelection`という差し替え可能な演算子に委ねています。 世代交代の方式を変えたいときは、アルゴリズム本体ではなくこの`sl.survivor_selection.SurvivorSelection`だけを差し替えればよいです。

## SurvivorSelectionの役割

`sl.survivor_selection.SurvivorSelection`が実装を要求するメソッドは`select(pool, n_survivors, rng=None, *, first_child=None, comparator) -> np.ndarray`の1つだけです。 [sl.parent_selection.ParentSelection](parent_selection.md)と同様に、`comparator`は末尾のキーワード専用・必須引数で選択が借用するだけの値であり、`rng`の既定値`None`はrunがその選択に束縛した生成器を使います。 `pool`は、親個体群と子個体群など`sl.algorithm.Algorithm`側が構築した統合済みの`Population`で、その中から生き残る`n_survivors`件のインデックスを返します。
`first_child`は`pool`で子個体が始まる行の番号で、選択が境界を推測せずに親と子を見分けられます。`sl.algorithm.GA`は親を先に置き、親の行数を渡します。引数の既定値は`None`なので、この引数を書いていない選択もそのまま動き、値は渡されません。

$(\mu+\lambda)$方式（親と子を合わせたプールから選ぶ）か$(\mu,\lambda)$方式（子だけのプールから選ぶ）かは、`pool`に何を含めるかという`sl.algorithm.Algorithm`側の構築方法で決まります。 `sl.survivor_selection.SurvivorSelection`のインターフェース自体はどちらの方式かを区別しません。

## 組み込みのSurvivorSelection

| クラス | パラメータ | 特徴 |
|---|---|---|
| `sl.survivor_selection.Truncation` | `randomize_ties=False` | 打ち切り選択：`comparator.rank_population(pool)`でランク付けし、上位`n_survivors`個体を採用。ESではプラス選択に使う |
| `sl.survivor_selection.OffspringTruncation` | なし | カンマ選択：`first_child`以降の子行だけを順位付けし、上位`n_survivors`個体を採用 |

`randomize_ties=True`を設定すると、打ち切り境界でタイになった個体（`compare_population`が`0`を返す場合）を、打ち切る前にシャッフルします。 既定の`False`では、`rank_population`が返す順序をそのまま使う決定的な打ち切りになります。 このタイブレークは`rng`を消費するため、`randomize_ties=True`の使用はチェックポイント再開時の乱数状態にも影響することに注意してください。

`sl.survivor_selection.Truncation`は`@register()`済みで、registry名は`survivor_selection.Truncation`です。
`sl.survivor_selection.OffspringTruncation`は`sl.algorithm.ES`向けのカンマ世代交代を実装します。`first_child`が欠けている場合や範囲外の場合は拒否し、子の行だけを使い、子の数が要求された生存数より少ないプールも拒否します。registry名は`survivor_selection.OffspringTruncation`です。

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
- {py:class}`saealib.survivor_selection.OffspringTruncation`
