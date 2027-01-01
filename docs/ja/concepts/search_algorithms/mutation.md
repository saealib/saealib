---
primary_layer: layer3
page_type: concept
---

# Mutation

`sl.algorithm.GA`(`sl.algorithm.GA`)は、交叉で生成した子個体に摂動を加える処理を、`sl.mutation.Mutation`という差し替え可能な演算子に委ねています。 突然変異の方式を変えたいときは、`sl.algorithm.GA`本体ではなくこの`sl.mutation.Mutation`だけを差し替えればよいです。

## Mutationの役割

`sl.mutation.Mutation`が実装する必要があるメソッドは`mutate_batch(candidates_batch, mutate_range, rng=...)`の1つだけです。形状`(n, dim)`の候補個体を受け取り、同じ形状の変異後個体を返します。`mutate_range`には設計変数の下限と上限が`(lb, ub)`タプルとして渡されます。基底クラスは`mutate_batch()`を1行で呼び出すことで、便利メソッド`mutate(p, mutate_range, rng=...)`を導出します。`sl.algorithm.GA`は`variation_execution="sequential"`のときこのメソッドを使います。`mutate()`だけを上書きしても既定のバッチモードには影響しません。`variation_execution`については[sl.algorithm.Algorithm](algorithm.md)と`sl.algorithm.GA`のAPIリファレンスを参照してください。

クラス属性`prob`と`prob_var`は2つのゲートを設定し、組み込みMutationの構築子はどちらもキーワード引数として受け取ります。`prob=`は個体のうち変異する割合、`prob_var=`は変数ごとの変異確率です。
各`mutate_batch()`実装は行ごとに1つのゲートを抽選して通過しない行を変更せずに残し、通過した行では次元ごとに1つのゲートを抽選して通過しない次元を変更せずに残します。
`sl.algorithm.GA`は選択したMutationメソッドを無条件に呼び、候補を事前に絞らないため、独自の`sl.mutation.Mutation`は行ゲートを自ら実装する必要があり、継承した単一行用の`mutate()`も同じゲートを使います。
`prob`を位置引数で渡すと、両方のキーワードを示す`TypeError`になります。

| 属性 | 意味 | 既定値 | 既定値での動作 |
|---|---|---|---|
| `prob` | 変異する個体の割合（行ごとに1ゲート） | `1.0` | すべての行が行ゲートを通過する |
| `prob_var` | 変異する変数ごとの確率（次元ごとに1ゲート） | `None` | `mutate_batch()`呼び出し時に`min(0.5, 1/dim)` |

## 組み込みMutation

| クラス | パラメータ | 特徴 |
|---|---|---|
| `sl.mutation.Uniform` | `*, prob=1.0, prob_var=None` | 選ばれた次元を`[lb, ub]`の一様乱数で置き換える |
| `sl.mutation.Gaussian` | `*, prob=1.0, sigma, prob_var=None` | 選ばれた次元に`N(0, sigma)`のガウス摂動を加える{cite}`rechenberg1973es` |
| `sl.mutation.Polynomial` | `*, prob=1.0, eta, prob_var=None` | 多項式変異{cite}`deb2001mooea`。`eta`が大きいほど摂動が小さくなる |
| `sl.mutation.IntegerUniform` | `*, prob=1.0, prob_var=None` | `[lb[i], ub[i]]`（両端含む）の一様整数乱数で置き換える。整数変数向け |
| `sl.mutation.Categorical` | `*, prob=1.0, prob_var=None` | `{0, ..., n_categories-1}`の一様整数乱数でカテゴリインデックスを置き換える。カテゴリ変数向け |

`prob`は`[0, 1]`のスカラー確率で、`Fraction`を含む任意の実数スカラーを受け付けます。`prob_var`は`None`、スカラー、0次元配列、または各要素が`[0, 1]`の変数ごとの1次元配列を受け付け、無効な値は`ValidationError`になります。利用者の`sl.mutation.Mutation`サブクラスは独自の`prob`の扱いを保てます。

組み込みの突然変異は範囲外の入力に自分で備えます。`sl.mutation.Polynomial`は境界へ切り詰めた入力から計算するため分数の`eta`でも有限に保ち、変更した次元を境界内に切り詰め、変更しない次元は元の値のまま返します。下限または上限が無限の変数も変更せずに返します。`sl.mutation.Uniform`は選んだ次元を境界内の値で置き換え、`sl.mutation.Gaussian`は有限のノイズを加え、境界外になる値はask出口の最適化の修復と最終的な切り詰めが処理します。離散一様突然変異は整数・カテゴリの範囲内の値で置き換えます。pymooとDEAPのアダプタも、ラップした演算子を呼ぶ前に入力を有限の境界へ切り詰めます。演算子が返した子は切り詰めずに返すため、境界外の子はask出口の最適化の修復と最終的な切り詰めが処理します。
連続変数だけの問題であれば、この中から1つを選んで`sl.algorithm.GA(mutation=..., ...)`に渡せばよいです。 探索の荒さを変数の値域そのものに合わせたいなら`sl.mutation.Uniform`、既存の値の近傍だけを摂動したいなら`sl.mutation.Gaussian`か`sl.mutation.Polynomial`を選ぶ、という判断が基本になります。 `sl.mutation.Gaussian`は`sigma`で摂動の大きさを直接指定するのに対し、`sl.mutation.Polynomial`は`eta`（分布指数）で摂動の集中度を指定し、値域からの相対的な摂動幅が自動的に決まります。 `sl.mutation.IntegerUniform`と`sl.mutation.Categorical`は、乱数の生成方法（値域内の一様整数乱数への置き換え）を共通の非公開実装で共有しているだけで、公開APIとしては別クラスとして扱います。

設計変数に整数変数とカテゴリ変数が混在する問題では、`sl.algorithm.GA` は変数型ごとに異なる `sl.mutation.Mutation` インスタンスを使います。`sl.algorithm.GA` コンストラクタの `integer_mutation`/`categorical_mutation` 引数を省略すると、`sl.mutation.IntegerUniform`/`sl.mutation.Categorical` が自動的に指定されます（`prob_var` は値が受け付けられるときだけ連続変数用 `mutation` からコピーされ、受け付けられなければ既定値は `None` になり、混合問題でその確率が必要な場合は `check_problem` が警告します）。構築後に連続変数用 `mutation` の確率を直接または `SetParameter` で変更しても、これらの既定演算子には反映されません。型ごとの確率を個別に制御する場合は、その演算子を明示的に渡してください。`sl.algorithm.GA.ask()` は変数型ごとに個体を列へ分け、対応する列だけに各 `sl.mutation.Mutation` を適用して結果を再構成します。既定のバッチモードは各型の列で `mutate_batch()` を呼び、逐次モードは各型の `mutate()` を呼んで、個体ごとの従来の振り分けと乱数列を保持します。変数型と `sl.mutation.Mutation` の対応は [Problem](../problem_and_ranking/problem.md) の `variables` 引数で決まります。

```{note}
`sl.mutation.Uniform`のみ`@register()`済みで、registry名は`mutation.Uniform`です。他の4クラスは現状Registry未登録です。Registry経由でクラスを文字列から解決する場合はこの違いに注意してください。
```

### 外部ライブラリアダプタ

`sl.mutation.Pymoo(operator, *, prob=1.0)`は、構築済みの[pymoo](https://pymoo.org/)突然変異演算子（例：`PM()`）をラップし、既存のpymooベースの研究コードを`sl.algorithm.GA`内でそのまま再利用できるようにします。

`sl.crossover.Pymoo`と異なり、`prob`は`sl.mutation.Pymoo`自身が適用します。これは、すべての組み込み`sl.mutation.Mutation`で個体レベルの確率判定を`mutate_batch()`内で行う規約に沿ったものです。`prob_var`はラップしたpymoo演算子から意図的に引き継がず、ここでは`None`のままです。そのため、`sl.algorithm.GA`の混合変数ルーティングは外部の`float`とは限らない値ではなく、独自の既定値にフォールバックします。`sl.algorithm.GA`の既定バッチモードでは、`sl.mutation.Pymoo.mutate_batch()`はゲート済み部分集合に対してラップした演算子の`_do()`を最大1回呼びます。`variation_execution="sequential"`では、継承した`mutate()`が1個体をそのバッチ実装に渡すため、直接`mutate()`を呼ぶ場合と同様に、ゲートを通過した個体ごとに`_do()`が1回呼ばれます。`rng`はpymooの`random_state`引数を介して渡されます。

`pymoo` extraのインストールについては[インストール](../../getting_started/installation.md)を参照してください。

## 拡張フック

境界外に出た値を丸めるといった後処理だけを足したい場合、サブクラスを新設せずに`with_post(fn)`で既存の`sl.mutation.Mutation`インスタンスへ処理を追加できます。 `with_post`は元のインスタンスを変更せず、`fn`を追加したコピーを返します。

```python
import numpy as np
import saealib as sl


def clip_offspring(offspring, mutate_range, rng, ctx=None):
    lb, ub = mutate_range
    return np.clip(offspring, lb, ub)


base = sl.mutation.Uniform(prob=1.0)
clipped = base.with_post(clip_offspring)
```

`fn`のシグネチャは`fn(offspring, mutate_range, rng, ctx) -> np.ndarray`で、既存のフック（既定では何もしない恒等関数）の結果を受け取って追加の変換を返します。 複数回`with_post`を呼べば、フックは呼び出した順に連結されます。

バッチモードでは、`sl.algorithm.GA`が`post_mutation_batch(offspring_batch, mutate_range, rng, ctx)`を呼びます。既定の実装は個体ごとに`post_mutation()`を呼ぶため、`with_post()`で追加したフックも引き続き動作します。後処理自体をベクトル化する場合は`post_mutation_batch()`を上書きします。この上書きでは、維持したい`with_post()`フックも自ら合成する必要があります。

## 独自Mutationの実装方法

独自の変異方式が必要な場合は、`sl.mutation.Mutation`を継承して`mutate_batch()`を実装します。次の例は、選ばれた次元を値域の中点へ置き換えます。

```python
import numpy as np
import saealib as sl


class MidpointMutation(sl.mutation.Mutation):
    def __init__(self, prob: float = 1.0, *, prob_var: float | None = None):
        super().__init__()
        self.prob = prob
        self.prob_var = prob_var

    def mutate_batch(self, candidates_batch, mutate_range, rng=None):
        rng = rng if rng is not None else self.rng
        candidates_batch = np.asarray(candidates_batch, dtype=float)
        n, dim = candidates_batch.shape
        p_var = self.prob_var if self.prob_var is not None else min(0.5, 1.0 / dim)
        gate = rng.random(n) < self.prob
        result = candidates_batch.copy()
        if not np.any(gate):
            return result

        selected = result[gate]
        var_gate = rng.random(selected.shape) < p_var
        lb, ub = mutate_range
        midpoint = (np.asarray(lb) + np.asarray(ub)) / 2.0
        selected[var_gate] = np.broadcast_to(midpoint, selected.shape)[var_gate]
        result[gate] = selected
        return result
```

個体レベルのゲートでは行ごとに1つの値を抽選し、通過しなかったすべての行を維持する必要があります。変数レベルの`prob_var`ゲートは演算子ごとに異なりますが、ここでは組み込みクラスと同じ規約に従います。これらの判定を省略すると、常に全次元が変異する実装になります。

### Genomeネイティブの変異

`sl.algorithm.GenomeGA`は変異演算子が`mutate_genomes(candidates, *, rng=None, space)`を定義していれば、`apply(candidates, rng=rng)`の代わりにそれを呼びます。
`candidates`は交叉が返した`GenomeBatch`、`space`は問題の`SearchSpace`で、メソッドは変異後の`GenomeBatch`を返します。
例は各順列の行を逆順にします。

```python
import numpy as np
import saealib as sl
from saealib.population.genome import PermutationBatch
from saealib.space import PermutationSpace


class ReverseMutation(sl.mutation.Mutation):
    """Reverse every candidate permutation."""

    def __init__(self):
        self.prob = 1.0
        self.prob_var = None

    def mutate_batch(self, candidates_batch, mutate_range=None, rng=None):
        return np.array(candidates_batch, copy=True)[:, ::-1]

    def mutate_genomes(self, candidates, *, rng=None, space):
        rows = candidates.array[:, ::-1]
        return PermutationBatch(rows, length=space.length)


candidates = PermutationBatch([[0, 1, 2], [2, 1, 0]], length=3)
mutated = ReverseMutation().mutate_genomes(
    candidates, rng=None, space=PermutationSpace(3)
)
print(mutated.array.tolist())
```

## 関連コンポーネント

- [sl.algorithm.Algorithm](algorithm.md)：`sl.algorithm.GA`が`sl.mutation.Mutation`をどう組み合わせるか
- [sl.crossover.Crossover](crossover.md)：変異の前に呼ばれる、対になる演算子
- [Problem](../problem_and_ranking/problem.md)：整数変数とカテゴリ変数、および混合変数Mutationとの対応の定義
- [拡張ガイドライン](../extension_guidelines.md)：`with_post` 型フックの一般的な設計思想

## 参照

- {py:class}`sl.mutation.Mutation`
- {py:class}`saealib.mutation.Uniform`
- {py:class}`saealib.mutation.Gaussian`
- {py:class}`saealib.mutation.Polynomial`
- {py:class}`saealib.mutation.IntegerUniform`
- {py:class}`saealib.mutation.Categorical`
- {py:class}`saealib.mutation.Pymoo`
