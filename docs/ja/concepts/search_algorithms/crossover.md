---
primary_layer: layer3
page_type: concept
---

# Crossover

`sl.algorithm.GA`(`sl.algorithm.GA`)は、選択した親個体から子個体を生成する処理を、`sl.crossover.Crossover`という差し替え可能な演算子に委ねています。 交叉の方式を変えたいときは、`sl.algorithm.GA`本体ではなくこの`sl.crossover.Crossover`だけを差し替えればよいです。

## Crossoverの役割

`sl.crossover.Crossover`が実装する必要があるメソッドは`crossover_batch(parents_batch, bounds=None, rng=...)`の1つだけです。形状`(n_pair, n_parents, dim)`の`n_pair`個の親グループを受け取り、形状`(n_pair, n_children, dim)`の子を返します。既定では各グループが`n_parents = 2`個の親を含み、`n_children = 2`個の子を生成します。2親2子以外の交叉方式を実装するには、サブクラスで`n_parents`/`n_children`クラス属性を上書きします。`bounds`には設計変数の下限と上限が`(lb, ub)`タプルとして渡され、`None`の場合は上限・下限なしです。

基底クラスは、`crossover_batch()`を1つの親グループで呼び出すことで、簡便メソッド`crossover(parent, bounds=None, rng=...)`を提供します。`sl.algorithm.GA`は`variation_execution="sequential"`でこのメソッドを使います。`crossover()`だけを上書きしても既定のバッチモードには影響しません。`variation_execution`については[sl.algorithm.Algorithm](algorithm.md)と`sl.algorithm.GA`のAPIリファレンスを参照してください。

交叉を実行するかどうかを決める個体レベルの確率は、どちらの交叉メソッド内でもなく`sl.algorithm.GA`が判定します。既定のバッチモードでは`sl.algorithm.GA.ask()`がゲートを抽選し、通過した親グループだけを`crossover_batch()`へ渡します。逐次モードでは、通過したグループごとに`crossover()`を呼びます。ゲートを通過しなかったグループは親をそのまま子として複製するため、どちらのメソッドも交叉が実行される前提で実装できます。

## 組み込みCrossover

| クラス | パラメータ | 特徴 |
|---|---|---|
| `sl.crossover.BLXAlpha` | `prob, alpha` | BLX-α交叉（Eshelman & Schaffer, 1993が導入）。`alpha`が大きいほど、子が親の値の範囲外まで広がりうる |
| `sl.crossover.SBX` | `prob, eta, *, prob_var=0.5` | シミュレーテッドバイナリ交叉{cite}`deb1995sbx`。`bounds`が有限値なら境界付き版に自動で切り替わる。`eta`が大きいほど子個体は親に近づく |
| `sl.crossover.Uniform` | `prob, swap_rate=0.5` | 各次元を独立に`swap_rate`の確率で親同士を入れ替える（Syswerda, 1989が導入） |
| `sl.crossover.OnePoint` | `prob` | 1点交叉 |
| `sl.crossover.TwoPoint` | `prob` | 2点交叉 |
| `sl.crossover.IntegerSBX` | `prob, eta, *, prob_var=0.5` | `sl.crossover.SBX`{cite}`deb1995sbx`と同じ計算をしたのち整数に丸める。整数変数向け |
| `sl.crossover.Categorical` | `prob` | 各次元を50/50でどちらかの親の値をそのままコピーする。カテゴリ変数向け |
| `sl.crossover.Binomial` | `rate=None` | 差分進化の二項交叉：親2から子1を作る。親0がターゲット、親1がドナー。ランダムな1座標は必ずドナーからコピーし、ほかの座標は一様乱数が`rate`以下のときドナーからコピーする。既定率`0.9` |
| `sl.crossover.Exponential` | `rate=None` | 差分進化の指数交叉：親2から子1を作る。ランダムな開始座標は必ずドナーからコピーし、巡回するドナー区間は一様乱数が`rate`より厳密に小さい間だけ延びる。既定率`0.9` |
| `sl.crossover.NoCrossover` | なし | ドナー（親1）を乱数を消費せずそのまま返す。子ごとの交叉率を受け取って無視する |

`prob`は`[0, 1]`のスカラー確率で、`Fraction`を含む任意の実数スカラーを受け付けます。`prob_var`と`swap_rate`はスカラー、0次元配列、または各要素が`[0, 1]`の変数ごとの1次元配列を受け付け、無効な値は`ValidationError`になります。基底の`sl.crossover.Crossover`を直接継承したサブクラスは独自の`prob`の扱いを保てますが、同梱の交叉演算子を継承したサブクラスは構築時と`SetParameter`の検査を引き継ぎます。

`sl.crossover.Binomial`、`Exponential`、`NoCrossover`は共有の1子DE交叉（`n_parents=2`、`n_children=1`）です。通常の`Crossover`ロールを持つため、`sl.crossover.Binomial`は1ペア1子に設定した`sl.algorithm.GA`でも使え、`Exponential`と`NoCrossover`も同じロールと形を持ちます。`DE`と`EnsembleDE`はこの親2・子1の形を要求します。DEのパラメータ制御と組み合わせると、`Binomial`と`Exponential`は子ごとの交叉率を受け付け、`NoCrossover`は受け取って無視します。固定の交叉率`rate`と制御部品を同時に指定した構成は`DE`、`EnsembleDE`、`Variant`、`GDE3`が拒否します。

組み込みの交叉は範囲外の親の値に自分で備えます。`sl.crossover.SBX`と`sl.crossover.IntegerSBX`は入力を有限の境界へ切り詰め、子をその境界内に収め、分数の`eta`でも有限の値を返します。ほかの組み込みは親の値をコピーまたは混合し、NaNを作りません。`sl.crossover.BLXAlpha`は境界外の子を作ることがありますが、その場合はask出口の最適化の修復と最終的な切り詰めが処理します。pymooとDEAPの交叉アダプタは、ラップした演算子を呼ぶ前に範囲外の親の入力を切り詰め、演算子が返した子は切り詰めずに返します。境界外の子はask出口の最適化の修復と最終的な切り詰めが処理します。
連続変数だけの問題であれば、この中から1つを選んで`sl.algorithm.GA(crossover=..., ...)`に渡せばよいです。 `sl.crossover.BLXAlpha`/`sl.crossover.Uniform`は無制約な問題で素直に使え、境界を活かした交叉が必要なら`sl.crossover.SBX`を選ぶ、という判断が基本になります。

設計変数に整数変数やカテゴリ変数が混在する問題では、`sl.algorithm.GA`は変数の型ごとに異なる`sl.crossover.Crossover`インスタンスを使い分けます。`sl.algorithm.GA`コンストラクタの`integer_crossover`/`categorical_crossover`引数を省略すると、`sl.crossover.IntegerSBX`/`sl.crossover.Categorical`が自動的に補われます（`prob`は`sl.algorithm.GA`の構築時に連続変数用の`crossover`からコピーされます）。構築後に連続変数用の`crossover`の確率を直接または`SetParameter`で変更しても、コピー済みの`prob`の値は変わりません。

交叉を行うかどうかは、親の組ごとに、全型に共通の現在の`crossover.prob`で決まります。組み込みの整数・カテゴリ用交叉演算子に別の`prob`を指定しても、この判定は変わりません。整数交叉の変数ごとの確率を設定するには、`prob_var`を指定した`sl.crossover.IntegerSBX`を`integer_crossover`に渡してください。

`sl.algorithm.GA.ask()`は親個体を変数型ごとの列に分割し、各`sl.crossover.Crossover`を該当する列だけに適用してから結果を組み立て直します。既定のバッチモードでは型ごとの`crossover_batch()`を各列に適用し、逐次モードでは型ごとの`crossover()`を呼び出して従来のペア単位のルーティングと乱数列を保ちます。この仕組み上、`integer_crossover`/`categorical_crossover`へ独自クラスを渡す場合、その`n_children`/`n_parents`を、問題にその変数型があるときに連続変数用の`crossover`と一致させる必要があります。有効な変数型で一致しない場合は`ConfigurationError`になります。問題に含まれない型の演算子は無視されるため、連続変数だけの問題では`sl.crossover.Pymoo(PCX())`のような親3・子1の交叉を既定の整数用・カテゴリ用演算子のまま使えます。

変数の型と`sl.crossover.Crossover`の対応づけは[Problem](../problem_and_ranking/problem.md)の`variables`引数で決まります。

```{note}
`sl.crossover.BLXAlpha`、`sl.crossover.Order`、`sl.crossover.Binomial`、`sl.crossover.Exponential`、`sl.crossover.NoCrossover`が現在`@register()`済みで、registry名は`crossover.<Name>`です。`SBX`、`Uniform`、`OnePoint`、`TwoPoint`、`IntegerSBX`、`Categorical`は現状Registry未登録です。Registry経由でクラスを文字列から解決する場合はこの違いに注意してください。
```

### 外部ライブラリアダプタ

`sl.crossover.Pymoo(operator, *, prob=None, n_parents=None, n_children=None)`は、構築済みの[pymoo](https://pymoo.org/)交叉演算子（例：`SBX()`）をラップし、既存のpymooベースの研究コードを`sl.algorithm.GA`内でそのまま再利用できるようにします。 `prob`/`n_parents`/`n_children`は、ラップした演算子自身の値が既定になります。

`sl.algorithm.GA`の既定のバッチモードでは、`sl.crossover.Pymoo.crossover_batch()`がゲートを通過したバッチ全体に対して、ラップした演算子の`_do()`を1回だけ呼び、pymooの集団単位のベクトル化を維持します。`variation_execution="sequential"`では、継承した`crossover()`が1つの親グループをバッチ実装へ渡すため、直接`crossover()`を呼ぶ場合と同じくグループごとに`_do()`が1回呼ばれます。大きな集団でこのグループ単位のオーバーヘッドを避けられることが、既定のバッチモードでアダプタを使う主な利点です。`rng`はpymooの`random_state`引数を介してラップした演算子へ渡され、saealibのシード管理下で再現性が保たれます。

`pymoo` extraのインストールについては[インストール](../../getting_started/installation.md)を参照してください。

## 拡張フック

境界外に出た値を丸めるといった後処理だけを足したい場合、サブクラスを新設せずに`with_post(fn)`で既存の`sl.crossover.Crossover`インスタンスへ処理を追加できます。 `with_post`は元のインスタンスを変更せず、`fn`を追加したコピーを返します。

```python
import numpy as np
import saealib as sl

base = sl.crossover.BLXAlpha(prob=1.0, alpha=0.5)


def clip_to_bounds(offspring, parents, rng, ctx=None):
    return np.clip(offspring, -1.0, 1.0)


repaired = base.with_post(clip_to_bounds)
```

`fn`のシグネチャは`fn(offspring, parents, rng, ctx) -> np.ndarray`で、既存のフック（既定では何もしない恒等関数）の結果を受け取って追加の変換を返します。 複数回`with_post`を呼べば、フックは呼び出した順に連結されます。

バッチモードでは、`sl.algorithm.GA`が`post_crossover_batch(offspring_batch, parents_batch, rng, ctx)`を呼びます。既定の実装は親グループごとに`post_crossover()`を呼ぶため、`with_post()`で追加したフックも引き続き動作します。後処理自体をベクトル化する場合は`post_crossover_batch()`を上書きします。この上書きでは、維持したい`with_post()`フックも自ら合成する必要があります。

## 独自Crossoverの実装方法

独自の交叉方式が必要な場合は、`sl.crossover.Crossover`を継承して`crossover_batch()`を実装します。次の例は、各親ペアの平均を2個の子として返します。

```python
import numpy as np
import saealib as sl


class AverageCrossover(sl.crossover.Crossover):
    def __init__(self, prob: float = 1.0):
        super().__init__()
        self.prob = prob

    def crossover_batch(self, parents_batch, bounds=None, rng=None):
        mean = parents_batch.mean(axis=1)
        return np.repeat(mean[:, np.newaxis, :], self.n_children, axis=1)
```

`n_parents`/`n_children`を2以外にする場合や、`bounds`を使う独自の丸め処理が必要な場合は、クラス属性を上書きして`crossover_batch()`内で`bounds`を使います。継承した`crossover()`が1つの親グループを自動的に処理します。`crossover()`だけの上書きが有効なのは、実装済みの具体的な交叉を`variation_execution="sequential"`専用に拡張する場合です。

### Genomeネイティブの交叉

`sl.algorithm.GenomeGA`は密な配列ではなく`GenomeBatch`の値を変化させます。
`crossover_genomes(parents, *, n_pair, n_parents, rng=None)`を定義する交叉は`apply()`の代わりに呼ばれます。`parents`は`n_parents`行の連続するグループを`n_pair`個持つ`GenomeBatch`で、メソッドは各グループの子を1行ずつ持つ`GenomeBatch`（通常は`n_pair * n_children`行）を返します。
`crossover_genomes`がなければ、`sl.algorithm.GenomeGA`は`apply(parents, rng=rng)`へフォールバックします。
例は`PermutationBatch`の行を使います。

```python
import numpy as np
import saealib as sl


class ReverseParentsCrossover(sl.crossover.Crossover):
    """Swap the two parent rows of every group."""

    def crossover_batch(self, parents_batch, bounds=None, rng=None):
        return parents_batch[:, ::-1, :]

    def crossover_genomes(self, parents, *, n_pair, n_parents, rng=None):
        rows = parents.array.reshape(n_pair, n_parents, -1)[:, ::-1, :]
        return sl.population.genome.PermutationBatch(rows.reshape(-1, rows.shape[-1]), length=parents.length)


parents = sl.population.genome.PermutationBatch([[0, 1, 2], [2, 1, 0]], length=3)
children = ReverseParentsCrossover().crossover_genomes(
    parents, n_pair=1, n_parents=2, rng=None
)
print(children.array.tolist())
```

## 関連コンポーネント

- [sl.algorithm.Algorithm](algorithm.md)：`sl.algorithm.GA`と`sl.algorithm.DE`が`sl.crossover.Crossover`をどう組み合わせるか
- [差分進化（DE）](../../algorithms/differential_evolution.md)：DE系統での`sl.crossover.Binomial`、`Exponential`、`NoCrossover`
- [sl.mutation.Mutation](mutation.md)：交叉の次に呼ばれる、対になる演算子
- [sl.parent_selection.ParentSelection](parent_selection.md)：`sl.crossover.Crossover`に渡す親個体を選ぶ演算子
- [Problem](../problem_and_ranking/problem.md)：整数変数とカテゴリ変数の定義と、混合変数向けCrossoverの対応関係
- [拡張のガイドライン](../extension_guidelines.md)：`with_post`系フックの一般的な設計思想

## 参照

- {py:class}`sl.crossover.Crossover`
- {py:class}`saealib.crossover.BLXAlpha`
- {py:class}`saealib.crossover.SBX`
- {py:class}`saealib.crossover.Uniform`
- {py:class}`saealib.crossover.OnePoint`
- {py:class}`saealib.crossover.TwoPoint`
- {py:class}`saealib.crossover.IntegerSBX`
- {py:class}`saealib.crossover.Categorical`
- {py:class}`sl.crossover.Binomial`
- {py:class}`sl.crossover.Exponential`
- {py:class}`sl.crossover.NoCrossover`
- {py:class}`saealib.crossover.Pymoo`
