---
primary_layer: layer2
related_layers: [layer3]
page_type: concept
---

# 値の変換

サロゲート、学習データ集合、獲得関数は距離や大きさを比べるため、範囲の広い変数が範囲の狭い変数より強く効きます。
そこでsaealibは、これらの部品が値を読む直前に値を変換します。
部品の外側にある値は、アーカイブ、候補、予測、コールバック、結果のすべてが問題の単位のままです。

## 既定

- 変数は、上下限が0と1になるように割られます。すべてのサロゲート、最近傍の学習データ集合、獲得関数が対象です。
- 目的は、`sl.acquisition.ParEGO`では範囲で、`sl.surrogate.SklearnGPR`と`sl.surrogate.Kriging`では平均0と標準偏差1になるように割られます。ほかの部品は目的をそのまま読みます。
- `feature_encoder`で符号化した行と、上下限のない変数はそのままです。

部品に渡す長さや距離は、変換後の単位で数えます。
`sl.surrogate.rbf_kernel.Gaussian(length_scale=0.2)`は変数の範囲の5分の1を表し、`sl.acquisition.CORSDistance`の`delta=0.2`も同じです。

`Optimizer.diagnose()`は、効いている変換とその出どころを`transform_selected`というコードで示します。

## 変え方

`with_transform`は、変数（`x`）、目的（`f`）、またはその両方の手順を決めます。
`Optimizer`に付けると実行全体に、部品に付けるとその部品とその下のすべてに効きます。
`x`と`f`のそれぞれについて、最も近い指定が使われます。

```python
import numpy as np
import saealib as sl

problem = sl.Problem(
    func=lambda x: (np.log10(x[0]) + 2.0) ** 2 + (x[1] - 3.0) ** 2,
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[1e-5, 0.0],
    ub=[1.0, 10.0],
)
surrogate = sl.surrogate.SklearnGPR()
optimizer = sl.Optimizer(
    problem,
    strategy=sl.strategy.IndividualBased(
        surrogate_manager=sl.surrogate.manager.Global(surrogate)
    ),
)
optimizer.with_transform(x=[sl.transform.Log(columns=[0]), sl.transform.BoundsScaling()])
surrogate.with_transform(f=None)
```

| 指定 | 効果 |
|---|---|
| `x=sl.transform.BoundsScaling()` | 上下限が0と1になる（既定） |
| `x=sl.transform.Log(columns=[0])` | 0列目が常用対数になり、1の差が10倍を表す |
| `x=[sl.transform.Log(columns=[0]), sl.transform.BoundsScaling()]` | 対数にしてから、対数の上下限が0と1になる |
| `x=None` | 問題の単位のまま |
| `f=sl.transform.RangeScaling()` | 評価済みの最小値と最大値が0と1になる |
| `f=sl.transform.StandardScaling()` | 評価済みの行の平均が0、標準偏差が1になる |

手順は書いた順に適用され、それぞれが前の手順を終えた値と上下限を測ります。
`sl.transform.RangeScaling`と`sl.transform.StandardScaling`は、アーカイブのうち上下限の内側にあり、値が有限の行を測ります。少数の近傍で学習するサロゲートでも、符号化した行でも同じです。
測るのは、サロゲートマネージャーの呼び出し1回につき1度です。そのような行がないときは、これらの手順は適用されません。
入れ子にした`sl.surrogate.rows.RowSelector`はそれぞれ自分の`x`変換で距離を計算し、自分の`f`変換で目的値を読むため、外側と内側で別の手順を使え、内側は`f=None`で変換前の目的値を読めます。

`columns`は0から数えます。`Optimizer`や上の部品に付けた`f`の指定では、問題の目的の番号を表します。
`training_set`を使う管理部品では、制約値、ラベル、順位、勝率は変換されません。`sl.surrogate.PerObjective`の子のように1つの目的を学習するサロゲートは、変換のうち自分に関係する部分だけを使います。子サロゲート自身に付けた指定の`columns`は自分の列の番号を表すため、目的が1つだけなら0列目です。
`targets`を使う管理部品では、サロゲート自身や`sl.surrogate.PerObjective`の子に付けた指定でも、`columns`は常に問題の目的の番号を表します。たとえば`targets=["g", "f"]`でも`with_transform(f=sl.transform.StandardScaling(columns=(0,)))`は目的0に掛かります。子に同じ列番号を書いた場合も、子自身の0列目ではなく目的0を表します。こうした管理部品で`columns`を指定しない変換（モデルの既定を含む）は、`"g"`を含む学習するすべての対象列に掛かります。`sl.surrogate.rows.RowSelector`は`f`の指定に従って目的値を読むため、行選択部品またはその上に付けた`with_transform(f=...)`は`data.f`に掛かります。
`minimize`と`maximize`には同じ指定を`transform={"x": None}`として渡せます。部品のspecでは`transform`というキーに書きます。

指定は構成の一部なので、実行中に付け直すことはできません。
変えるときは、新しい指定を持つ部品に置き換えます。
実行の外で部品を直接呼ぶと、渡した値がそのまま使われます。

## 制限

- `f`に使えるのは、引いて割る手順だけです。ほかの関数を通すと、予測の平均と標準偏差を正確に戻せません。目的の対数を使いたいときは、`func`から対数を返します。
- 最初の評価の前に、`x`の各手順を、変数ごとに上下限の間の等間隔の33点で試します。下限の0の対数のように、そこで有限の値にならない手順や、単調に増えも減りもしない手順は拒否されます。33点の間にある欠けは、部品がその値を読んだときに初めて見つかり、実行が止まります。
- 目的を持つ{term}`予測量 <predicted quantity>`は、すべて問題の単位に戻されます。`kind`を示さない予測量は目的とみなします。ただし、その予測量についてサロゲートを取り囲むマネージャーの`predicts`辞書が別の種類を名付けている場合は除きます。`objective`予測量は常に目的として扱います。目的が複数のとき、`samples`には、先頭以外に長さが目的の数と等しい軸がちょうど1つ必要です。`covariance`は換算できません。エラーには、`with_transform(f=None)`を呼ぶ部品が示されます。
- `with_transform`が変えるのは部品が読む値であり、候補の作り方ではありません。サンプリング、交叉、突然変異は問題の単位で動きます。
- 比較器には効きません。`sl.comparator.SPEA2`と`sl.comparator.WeightedSum`は、`func`が返した目的をそのまま使います。
- `sl.acquisition.ExpectedImprovement(xi=...)`は、獲得関数に`f`の手順がない限り、目的の単位で数えます。

## 自分の手順を書く

部品の側に変換のコードは要りません。クラスの既定は1行で書けます。

```python
import saealib as sl


class ScaledRBF(sl.surrogate.RBF):
    default_transform = {"f": sl.transform.RangeScaling()}
```

1つの値の関数には`sl.transform.Transform`を、引く値と割る幅を決める手順には`sl.transform.Scaling`を継承します。

```python
import numpy as np
import saealib as sl


class SquareRoot(sl.transform.Transform):
    def apply(self, values):
        return np.sqrt(values)


class MedianScaling(sl.transform.Scaling):
    def fit(self, values, bounds):
        shift = np.median(values, axis=0)
        return shift, np.median(np.abs(values - shift), axis=0)
```

`apply`は、上下限の間で単調に増えるか、単調に減る必要があります。
幅が0の列は割られません。

獲得関数が受け取るアーカイブは、列が変換されています。`archive.x`、`archive.f`、`get_array()`、`get_knn()`で読みます。`archive.genomes`と`archive.extract()`は元の値を返すことになるため、拒否されます。
`feature_encoder`があるときは、変換を切っても`archive.x`には符号化した行が入ります。

## 参照

- {py:meth}`saealib.Optimizer.with_transform`
- {py:class}`sl.transform.BoundsScaling`
- {py:class}`sl.transform.RangeScaling`
- {py:class}`sl.transform.StandardScaling`
- {py:class}`saealib.transform.Log`
- {py:class}`sl.transform.Transform`
- {py:class}`sl.transform.Scaling`
