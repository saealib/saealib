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
- 目的は、`ParEGOAcquisition`では範囲で、`SklearnGPRSurrogate`では平均0と標準偏差1になるように割られます。ほかの部品は目的をそのまま読みます。
- `targets`を使う管理部品では、`columns`を指定しない変換（モデルの既定を含む）が学習するすべての対象列に掛かり、`"g"`も含みます。`training_set`の経路は従来の規則のままです。
- `feature_encoder`で符号化した行と、上下限のない変数はそのままです。

部品に渡す長さや距離は、変換後の単位で数えます。
`GaussianKernel(length_scale=0.2)`は変数の範囲の5分の1を表し、`CORSDistance`の`delta=0.2`も同じです。

`Optimizer.diagnose()`は、効いている変換とその出どころを`transform_selected`というコードで示します。

## 変え方

`with_transform`は、変数（`x`）、目的（`f`）、またはその両方の手順を決めます。
`Optimizer`に付けると実行全体に、部品に付けるとその部品とその下のすべてに効きます。
`x`と`f`のそれぞれについて、最も近い指定が使われます。

```python
import numpy as np
from saealib import (
    BoundsScaling,
    GlobalSurrogateManager,
    IndividualBasedStrategy,
    LogTransform,
    Optimizer,
    Problem,
    SklearnGPRSurrogate,
)

problem = Problem(
    func=lambda x: (np.log10(x[0]) + 2.0) ** 2 + (x[1] - 3.0) ** 2,
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[1e-5, 0.0],
    ub=[1.0, 10.0],
)
surrogate = SklearnGPRSurrogate()
optimizer = Optimizer(
    problem,
    strategy=IndividualBasedStrategy(
        surrogate_manager=GlobalSurrogateManager(surrogate)
    ),
)
optimizer.with_transform(x=[LogTransform(columns=[0]), BoundsScaling()])
surrogate.with_transform(f=None)
```

| 指定 | 効果 |
|---|---|
| `x=BoundsScaling()` | 上下限が0と1になる（既定） |
| `x=LogTransform(columns=[0])` | 0列目が常用対数になり、1の差が10倍を表す |
| `x=[LogTransform(columns=[0]), BoundsScaling()]` | 対数にしてから、対数の上下限が0と1になる |
| `x=None` | 問題の単位のまま |
| `f=RangeScaling()` | 評価済みの最小値と最大値が0と1になる |
| `f=StandardScaling()` | 評価済みの行の平均が0、標準偏差が1になる |

手順は書いた順に適用され、それぞれが前の手順を終えた値と上下限を測ります。
`RangeScaling`と`StandardScaling`は、アーカイブのうち上下限の内側にあり、値が有限の行を測ります。少数の近傍で学習するサロゲートでも、符号化した行でも同じです。
測るのは、サロゲートマネージャーの呼び出し1回につき1度です。そのような行がないときは、これらの手順は適用されません。

`columns`は0から数えます。`Optimizer`や上の部品に付けた`f`の指定では、問題の目的の番号を表します。
`training_set`を使う管理部品では、`PerObjectiveSurrogate`の子のように1つの目的を学習するサロゲートが、自分に関係する部分だけを使います。子サロゲート自身に付けた指定は自分の列の番号を表すため、目的が1つだけなら0列目です。
`targets`を使う管理部品では、サロゲート自身や`PerObjectiveSurrogate`の子に付けた指定でも、`columns`は常に問題の目的の番号を表します。たとえば`targets=["g", "f"]`でも`with_transform(f=StandardScaling(columns=(0,)))`は目的0に掛かります。子に同じ列番号を書いた場合も、子自身の0列目ではなく目的0を表します。
`targets`を使う管理部品で`columns`を指定しない変換は、`"g"`を含む学習するすべての対象列に掛かります。`training_set`の経路は従来の規則のままです。
`minimize`と`maximize`には同じ指定を`transform={"x": None}`として渡せます。部品のspecでは`transform`というキーに書きます。

指定は構成の一部なので、実行中に付け直すことはできません。
変えるときは、新しい指定を持つ部品に置き換えます。
実行の外で部品を直接呼ぶと、渡した値がそのまま使われます。

## 制限

- `f`に使えるのは、引いて割る手順だけです。ほかの関数を通すと、予測の平均と標準偏差を正確に戻せません。目的の対数を使いたいときは、`func`から対数を返します。
- 最初の評価の前に、`x`の各手順を、変数ごとに上下限の間の等間隔の33点で試します。下限の0の対数のように、そこで有限の値にならない手順や、単調に増えも減りもしない手順は拒否されます。33点の間にある欠けは、部品がその値を読んだときに初めて見つかり、実行が止まります。
- 目的を持つ予測チャネルは、すべて問題の単位に戻されます。`kind`を示さないチャネルは目的とみなします。ただし、そのチャネルについてサロゲートを取り囲むマネージャーの`predicts`辞書が別の種類を名付けている場合は除きます。`objective`チャネルは常に目的として扱います。目的が複数のとき、`samples`には、先頭以外に長さが目的の数と等しい軸がちょうど1つ必要です。`covariance`は換算できません。エラーには、`with_transform(f=None)`を呼ぶ部品が示されます。
- `training_set`の経路では、ラベル、順位、勝率、制約値は変換されません。`targets`の経路では、`columns`を指定しない変換が制約の対象列を含むすべての学習列に掛かります。明示した列番号は問題の目的の番号を表します。
- `with_transform`が変えるのは部品が読む値であり、候補の作り方ではありません。サンプリング、交叉、突然変異は問題の単位で動きます。
- 比較器には効きません。`SPEA2Comparator`と`WeightedSumComparator`は、`func`が返した目的をそのまま使います。
- `ExpectedImprovement(xi=...)`は、獲得関数に`f`の手順がない限り、目的の単位で数えます。

## 自分の手順を書く

部品の側に変換のコードは要りません。クラスの既定は1行で書けます。

```python
from saealib import RBFSurrogate, RangeScaling


class ScaledRBF(RBFSurrogate):
    default_transform = {"f": RangeScaling()}
```

1つの値の関数には`Transform`を、引く値と割る幅を決める手順には`Scaling`を継承します。

```python
import numpy as np
from saealib.transforms import Scaling, Transform


class SquareRoot(Transform):
    def apply(self, values):
        return np.sqrt(values)


class MedianScaling(Scaling):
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
- {py:class}`saealib.BoundsScaling`
- {py:class}`saealib.RangeScaling`
- {py:class}`saealib.StandardScaling`
- {py:class}`saealib.LogTransform`
- {py:class}`saealib.transforms.Transform`
- {py:class}`saealib.transforms.Scaling`
