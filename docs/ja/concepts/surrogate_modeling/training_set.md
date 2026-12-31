---
primary_layer: layer3
page_type: concept
---

# 学習データ集合

`GlobalSurrogateManager`/`LocalSurrogateManager`/`PairwiseSurrogateManager`は、交換可能なコンポーネントである`TrainingSet`に学習データの構築を委譲します。`training_set`引数で渡します。

## TrainingSetの役割

`TrainingSet`の実装境界は次のとおりです。

```python
build(
    archive,
    population,
    candidate_x=None,
    *,
    comparator=None,
    feature_encoder=None,
) -> TrainingData
```

`candidate_x`は`LocalSurrogateManager`が候補ごとのk-NN検索中心として渡す引数で、`GlobalSurrogateManager`は`None`を渡して呼び出します。
`comparator`は順位付けを使う集合が必要とし、`feature_encoder`は準備済みマネージャーが特徴をエンコードするときに渡します。
`TrainingSet`は問題に結び付けられたコンポーネントであり、ラベルと特徴を作るときに問題の制約と空間を読みます。

`TrainingData`は、`train_x`（通常は形状`(n_train, dim)`で、`PairwiseComparisonSet`だけが`(n_train, 2*dim)`を使います）と、回帰では`(n_train, n_obj)`、分類またはランキングでは`(n_train,)`となる`train_y`を保持するデータクラスです。

組み込みの9クラスは、直交する2つの軸に沿って整理されています。

- **データソース軸**：学習データの取得元 — アーカイブ / 個体群 / k近傍 / ペア / 参照点
- **ラベル付け軸**：値の割り当て方 — 生の目的値（回帰） / 二値分類 / 多段階ランキング / ペア比較

## 予測値の意味

サロゲートは、学習に使った`train_y`と同じ種類の値を返します。そのため、予測値の読み方は学習データの集合で決まります。

| 学習データの集合 | 予測値 | 読み方 |
|---|---|---|
| `ArchiveObjectiveSet`、`KNNObjectiveSet` | 目的値 | 問題の方向に従う |
| `FeasibilityClassificationSet`、`TopKBipartitionSet`、`LevelBasedSet`、`PairwiseComparisonSet`、`ReferencePointComparisonSet` | ラベルまたは順位 | 最小化でも最大化でも、大きいほど良い |
| `ConstraintObjectiveSet`、`KNNConstraintObjectiveSet` | 制約値 | `ProbabilityOfFeasibility`または`ProductOfFeasibility`で読む |

学習データの集合は、この意味をクラス属性`target_kind`で宣言します。値は、目的値の`"objective"`、ラベルまたは順位の`"score"`、制約値の`"constraint"`です。
既定値はありません。`build()`を定義して`target_kind`を宣言しないクラスは、定義した時点で`ConfigurationError`になり、書き足す行の候補がメッセージに示されます。継承元が宣言している場合も同じです。継承元の値は、継承元の`build()`を説明するものだからです。
`build()`を定義し直さないサブクラスは、継承元の値を引き継ぎます。`build()`と`target_kind`を別々の集合から継承するクラスは、自分で宣言するまで拒否されます。
抽象クラス（`@abstractmethod`の付いたメソッドが残るクラス）は、宣言を最初の具象サブクラスに任せられます。
これ以外の値は、クラスを定義した時点で拒否されます。その時点で分からないものは、`create_runtime()`と、実行中の変更の適用時に確認されます。プロパティで計算する値、インスタンスに設定した値、dataclassの`field()`で与えた値、後からクラスに代入した`build()`が該当します。`AttributeError`を送出するプロパティのように、`target_kind`を読めない場合も、ここで拒否されます。
`ArchiveObjectiveSet`と`KNNObjectiveSet`を`ComparisonSurrogate`と組み合わせた場合は、ラベルとして扱います。0か1の値をとる目的のように、このサロゲートで目的そのものを予測する場合は、サブクラスかインスタンスに`target_kind = "objective"`と設定します。
`"score"`の学習データ集合は、ラベルまたは順位が問題の制約を使うとき`learns_constraints = True`も宣言します。組み込みのスコアの集合は`True`にしています。目的値だけを読む独自のスコアの集合は`False`のままにし、その集合を使う明示した管理部品では準備時に`constraints_not_learned`が報告されます。

ラベルと制約値は、どの候補を評価するかを決めるために使い、目的値としては保存しません。
目的値を必要とする部品と組み合わせると、`create_runtime()`は`ConfigurationError`を送出し、実行中の変更は拒否されます。該当するのは、`gen_ctrl > 0`の`GenerationBasedStrategy`、`PredictedFeedback`、予測値をアーカイブの目的値と比べる獲得関数（`ExpectedImprovement`、`BatchExpectedImprovement`、`EHVIAcquisition`、`SMSEGOAcquisition`、`ParEGOAcquisition`）です。
`PreSelectionStrategy`または`IndividualBasedStrategy`と組み合わせ、ラベルには`MeanPrediction`などを、制約値には`ProbabilityOfFeasibility`または`ProductOfFeasibility`を使います。
`MeanPrediction`、`CORSDistance`、`LowerConfidenceBound`と制約値の組み合わせは拒否されます。`MeanPrediction`が既定で使われる場合も同じです。目的の方向に従うため、最大化問題では違反が最も大きい候補を選んでしまうからです。
`CompositeAcquisition`の中では、獲得関数ごとに、読むチャンネルとの組み合わせを確認します。目的値のチャンネルに`MeanPrediction`、制約値のチャンネルに`ProbabilityOfFeasibility`を使う組み合わせは動きます。
独自の獲得関数は、読める種類を[`accepts`](acquisition_functions.md)で、読むチャンネルを`channels`で宣言し、それ以外の種類との組み合わせは拒否されます。制約値を読む場合は、小さい値ほど高いスコアを返すようにします。
アーカイブと比べる獲得関数を継承したものは、組み込みの`score()`か、アーカイブから求める組み込みの基準値を使う限り、`super()`経由でも、`accepts`と`channels`の値にかかわらず拒否されます。`score()`と`compute_reference()`の両方を上書きし、組み込みの処理を呼ばなければ、独自の獲得関数として扱います。
`predict()`を上書きした独自のサロゲートマネージャーは、返す予測の中身を`predicts`で宣言し、同じように確認されます。[SurrogateManager](surrogate_manager.md)を参照してください。`predicts = "unknown"`の場合は、採点の前に確認し、実行中に`ConfigurationError`を送出します。

## 文献パターンとの対応

| パターン | 出典 | 対応クラス |
|---|---|---|
| P1 CA-LLSO | {cite}`wei2021callso` | `LevelBasedSet` |
| P2 CPS-MOEA | {cite}`zhang2018cpsmoea` | `TopKBipartitionSet` |
| P3 Pairwise SAEA | {cite}`hao2024pairwise` | `PairwiseComparisonSet` |
| P4 SAPSO pbest | （一般） | `ReferencePointComparisonSet` |
| P5 CSEA / 事前選択 | （一般） | `KNNObjectiveSet`, `ArchiveObjectiveSet` |
| P6 制約BO | {cite}`regis2005cors,letham2019constraintbo` | `ConstraintObjectiveSet`, `KNNConstraintObjectiveSet` |

## 組み込みのTrainingSet

| クラス | パラメータ | 説明 |
|---|---|---|
| `ArchiveObjectiveSet` | なし | アーカイブ全体を生の目的値とともに使います。`GlobalSurrogateManager`の既定値です。 |
| `KNNObjectiveSet` | `n_neighbors=50` | `candidate_x`に最も近いアーカイブ上のk点。`LocalSurrogateManager`の既定値。 |
| `ConstraintObjectiveSet` | なし | アーカイブ全体を生の制約値`g`とともに使います。 |
| `KNNConstraintObjectiveSet` | `n_neighbors=50` | `ConstraintObjectiveSet`のk-NN版 |
| `FeasibilityClassificationSet` | `source="archive"` | 制約ごとの実行可能性判定による二値分類ラベル。 |
| `TopKBipartitionSet` | `source="archive", top_ratio=0.5` | ソート後、上位`floor(n * top_ratio)`件にlabel=1、残りにlabel=0を付けます。 |
| `LevelBasedSet` | `source="population", n_levels=5` | ソート後、`n_levels`個の等分されたグループに複数レベルのラベルを割り当てます。 |
| `PairwiseComparisonSet` | `source="archive", n_pairs=None` | 2点をペアにし、比較の勝敗をラベル付けします |
| `ReferencePointComparisonSet` | `ref_source="population_best"` | アーカイブ上の点が参照点を支配するかどうかの二値ラベル。 |

`ConstraintObjectiveSet`/`KNNConstraintObjectiveSet`は、問題に制約がない場合（`archive.g`の列が0）に`ValidationError`を送出します。`computed=True`の制約は候補ごとに直接計算するため学習列から除き、局所的なleave-one-out精度評価の学習にも残りの制約列だけを使います。すべての制約が計算指定のときは学習する制約列が残らないため拒否します。

`FeasibilityClassificationSet`は、`Result`とサマリー履歴が使うのと同じ判定で、各制約の許容幅を反映した違反量がすべて0の行を実行可能としてラベル付けします。この判定には`computed=True`の制約も含まれます。問題に制約がない場合は`cv <= 0`にフォールバックします。

`source`引数を持つクラス（`FeasibilityClassificationSet`/`TopKBipartitionSet`/`LevelBasedSet`/`PairwiseComparisonSet`）は、`source="population"`を指定したときに`population=None`であれば、いずれも`ValidationError`を送出します。
順位付けを使う集合は、比較器が利用できない場合も`ValidationError`を送出します。
`source="population"`と`ref_source="population_best"`では、評価されなかった`PSO`の粒子のように値のない行を除きます。値のある行が1つもないときは、アーカイブを使います。
無限大の目的値や制約値は評価された値ですが、数値の学習データ集合（`ArchiveObjectiveSet`、`KNNObjectiveSet`、`ConstraintObjectiveSet`、`KNNConstraintObjectiveSet`）は近傍を選ぶ前に無限大の目的値を持つ行を除くため、k近傍集合も有限の目的値を持つ`k`行を返します。ラベル、順位、ペアの集合はそのような行を残します。マネージャーは宣言された`target_kind`に従い、独自の学習データ集合にも同じ有限目的値の絞り込みを適用します。`"objective"`と`"constraint"`は無限大の目的値を除き、`"score"`は残します。有限の行が1つも残らない場合は、すべての目的値が無限大であると示す`ValidationError`を送出します。行を除いたときは実行ごとに1回、その件数と、失敗した評価では例外を送出するか、NaNを返して`on_failure="skip"`を使う案内を含む`RuntimeWarning`を送出します。
数値を学習するモデルは無限大の値がどこにあるかを学習しないため、候補をその領域から遠ざけることもありません。そのような領域は制約として表すか、ラベルの学習データ集合を使ってください。

`PairwiseComparisonSet`は、各ペア`(a, b)`について`train_x = [x_a, x_b]`を連結し、形状`(n_pairs, 2*dim)`の配列を構築します。元の行全体に制約規則を1回適用し、段が異なる組は段で決め、同じ段の2行はその2行だけの集団として比較します。aがbに勝つか同点なら`1`、それ以外は`0`とラベル付けします。
ペア内の順序はコンポーネントの乱数ストリームで決めるため、ラベルは元の行の並びに左右されません。同点の場合や`n_pairs`が小さい場合は、すべて同じラベルになることもあります。
集合の他の行の混雑度が組のラベルを決めることはありません。
`ReferencePointComparisonSet`は参照行を`comparator.sort_population(ref_source)[0]`で選び、アーカイブの行をその参照行と、同じ全体への規則適用と同一段2行比較でラベル付けします。
`n_pairs=None`の場合はすべてのペア`n*(n-1)/2`個を使い、`n_pairs`が小さい場合はコンポーネントに結び付けられた乱数ストリームでペアを抽出します。

```{warning}
`PairwiseComparisonSet`の`train_x`は`(n_pairs, 2*dim)`という特殊な形状であり、`RBFSurrogate`のような標準的な回帰サロゲートとは形状が非互換です。[ComparisonSurrogate](surrogate.md)系のペア比較専用サロゲートと組み合わせる必要があります。
```

`PairwiseComparisonSet`と異なり、`ReferencePointComparisonSet`の`train_x`は`(n_archive, dim)`だけなので、`GlobalSurrogateManager`/`LocalSurrogateManager`と互換性があります。

## 独自TrainingSetの実装方法

独自の学習データ抽出方式が必要な場合は、`TrainingSet`をサブクラス化し、`target_kind`を宣言して`build()`を実装します。次の例は、直近に追加された`k`件だけを学習データとして使う実装です。

```python
from saealib import TrainingData, TrainingSet


class RecentKSet(TrainingSet):
    """Uses only the most recently added k entries as training data."""

    target_kind = "objective"

    def __init__(self, k: int = 20):
        self.k = k

    def build(
        self,
        archive,
        population,
        candidate_x=None,
        *,
        comparator=None,
        feature_encoder=None,
    ):
        x = archive.get_array("x")[-self.k :]
        y = archive.get_array("f")[-self.k :]
        return TrainingData(train_x=x, train_y=y)
```

`target_kind`の値は、`train_y`の中身で決まります。次の例では回帰サロゲートがラベルを学習し、どの問題でも大きい予測値を優先します。

```python
import numpy as np
from saealib import ArchiveObjectiveSet, TrainingData


class BetterHalfSet(ArchiveObjectiveSet):
    """Label the better half of the archive on the first objective as 1."""

    target_kind = "score"

    def build(
        self,
        archive,
        population,
        candidate_x=None,
        *,
        comparator=None,
        feature_encoder=None,
    ):
        data = super().build(archive, population, feature_encoder=feature_encoder)
        gain = data.train_y[:, 0] * self.problem.direction[0]
        labels = (gain >= np.median(gain)).astype(float)
        return TrainingData(train_x=data.train_x, train_y=labels[:, None])
```

## 関連コンポーネント

- [SurrogateManager](surrogate_manager.md)：`training_set`引数を持つマネージャー
- [Surrogate](surrogate.md)：`TrainingData`の受け渡し先です。`PairwiseComparisonSet`は`ComparisonSurrogate`系と組み合わせる必要があります。
- [Comparator](../problem_and_ranking/comparators.md)：`TopKBipartitionSet`/`LevelBasedSet`/`PairwiseComparisonSet`/`ReferencePointComparisonSet`で使うソートと比較。

## 参照

- {py:class}`saealib.TrainingSet`
- {py:class}`saealib.TrainingData`
- {py:class}`saealib.ArchiveObjectiveSet`
- {py:class}`saealib.KNNObjectiveSet`
- {py:class}`saealib.ConstraintObjectiveSet`
- {py:class}`saealib.KNNConstraintObjectiveSet`
- {py:class}`saealib.FeasibilityClassificationSet`
- {py:class}`saealib.TopKBipartitionSet`
- {py:class}`saealib.LevelBasedSet`
- {py:class}`saealib.PairwiseComparisonSet`
- {py:class}`saealib.ReferencePointComparisonSet`
