---
primary_layer: layer3
page_type: concept
---

# 学習データ集合

`sl.surrogate.manager.Global`/`sl.surrogate.manager.Local`/`sl.surrogate.manager.Pairwise`は、交換可能なコンポーネントである`sl.surrogate.training_set.TrainingSet`に学習データの構築を委譲します。`training_set`引数で渡します。

## TrainingSetの役割

`sl.surrogate.training_set.TrainingSet`の実装境界は次のとおりです。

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

`candidate_x`は`sl.surrogate.manager.Local`が候補ごとのk-NN検索中心として渡す引数で、`sl.surrogate.manager.Global`は`None`を渡して呼び出します。
`comparator`は順位付けを使う集合が必要とし、`feature_encoder`は準備済みマネージャーが特徴をエンコードするときに渡します。
`sl.surrogate.training_set.TrainingSet`は問題に結び付けられたコンポーネントであり、ラベルと特徴を作るときに問題の制約と空間を読みます。

`TrainingData`は、`train_x`（通常は形状`(n_train, dim)`で、`sl.surrogate.training_set.PairwiseComparison`だけが`(n_train, 2*dim)`を使います）と、回帰では`(n_train, n_obj)`、分類またはランキングでは`(n_train,)`となる`train_y`を保持するデータクラスです。

組み込みの9クラスは、直交する2つの軸に沿って整理されています。

- **データソース軸**：学習データの取得元 — アーカイブ / 個体群 / k近傍 / ペア / 参照点
- **ラベル付け軸**：値の割り当て方 — 生の目的値（回帰） / 二値分類 / 多段階ランキング / ペア比較

## 予測値の意味

サロゲートは、学習に使った`train_y`と同じ種類の値を返します。そのため、予測値の読み方は学習データの集合で決まります。

| 学習データの集合 | 予測値 | 読み方 |
|---|---|---|
| `sl.surrogate.training_set.ArchiveObjective`、`sl.surrogate.training_set.KNNObjective` | 目的値 | 問題の方向に従う |
| `sl.surrogate.training_set.FeasibilityClassification`、`sl.surrogate.training_set.TopKBipartition`、`sl.surrogate.training_set.LevelBased`、`sl.surrogate.training_set.PairwiseComparison`、`sl.surrogate.training_set.ReferencePointComparison` | ラベルまたは順位 | 最小化でも最大化でも、大きいほど良い |
| `sl.surrogate.training_set.ConstraintObjective`、`sl.surrogate.training_set.KNNConstraintObjective` | 制約値 | `sl.acquisition.ProbabilityOfFeasibility`または`sl.acquisition.ProductOfFeasibility`で読む |

学習データの集合は、この意味をクラス属性`target_kind`で宣言します。値は、目的値の`"objective"`、ラベルまたは順位の`"score"`、制約値の`"constraint"`です。
既定値はありません。`build()`を定義して`target_kind`を宣言しないクラスは、定義した時点で`ConfigurationError`になり、書き足す行の候補がメッセージに示されます。継承元が宣言している場合も同じです。継承元の値は、継承元の`build()`を説明するものだからです。
`build()`を定義し直さないサブクラスは、継承元の値を引き継ぎます。`build()`と`target_kind`を別々の集合から継承するクラスは、自分で宣言するまで拒否されます。
抽象クラス（`@abstractmethod`の付いたメソッドが残るクラス）は、宣言を最初の具象サブクラスに任せられます。
これ以外の値は、クラスを定義した時点で拒否されます。その時点で分からないものは、`create_runtime()`と、実行中の変更の適用時に確認されます。プロパティで計算する値、インスタンスに設定した値、dataclassの`field()`で与えた値、後からクラスに代入した`build()`が該当します。`AttributeError`を送出するプロパティのように、`target_kind`を読めない場合も、ここで拒否されます。
`sl.surrogate.training_set.ArchiveObjective`と`sl.surrogate.training_set.KNNObjective`を`sl.surrogate.ComparisonSurrogate`と組み合わせた場合は、ラベルとして扱います。0か1の値をとる目的のように、このサロゲートで目的そのものを予測する場合は、サブクラスかインスタンスに`target_kind = "objective"`と設定します。
`"score"`の学習データ集合は、ラベルまたは順位が問題の制約を使うとき`learns_constraints = True`も宣言します。組み込みのスコアの集合は`True`にしています。目的値だけを読む独自のスコアの集合は`False`のままにし、その集合を使う明示した管理部品では準備時に`constraints_not_learned`が報告されます。

ラベルと制約値は、どの候補を評価するかを決めるために使い、目的値としては保存しません。
目的値を必要とする部品と組み合わせると、`create_runtime()`は`ConfigurationError`を送出し、実行中の変更は拒否されます。該当するのは、`gen_ctrl > 0`の`sl.strategy.GenerationBased`、`sl.feedback.Predicted`、予測値をアーカイブの目的値と比べる獲得関数（`sl.acquisition.ExpectedImprovement`、`sl.acquisition.BatchExpectedImprovement`、`sl.acquisition.EHVI`、`sl.acquisition.SMSEGO`、`sl.acquisition.ParEGO`）です。
`sl.strategy.PreSelection`または`sl.strategy.IndividualBased`と組み合わせ、ラベルには`sl.acquisition.MeanPrediction`などを、制約値には`sl.acquisition.ProbabilityOfFeasibility`または`sl.acquisition.ProductOfFeasibility`を使います。
`sl.acquisition.MeanPrediction`、`sl.acquisition.CORSDistance`、`sl.acquisition.LowerConfidenceBound`と制約値の組み合わせは拒否されます。`sl.acquisition.MeanPrediction`が既定で使われる場合も同じです。目的の方向に従うため、最大化問題では違反が最も大きい候補を選んでしまうからです。
`sl.acquisition.Composite`の中では、獲得関数ごとに、読むチャンネルとの組み合わせを確認します。目的値のチャンネルに`sl.acquisition.MeanPrediction`、制約値のチャンネルに`sl.acquisition.ProbabilityOfFeasibility`を使う組み合わせは動きます。
独自の獲得関数は、読める種類を[`accepts`](acquisition_functions.md)で、読むチャンネルを`channels`で宣言し、それ以外の種類との組み合わせは拒否されます。制約値を読む場合は、小さい値ほど高いスコアを返すようにします。
アーカイブと比べる獲得関数を継承したものは、組み込みの`score()`か、アーカイブから求める組み込みの基準値を使う限り、`super()`経由でも、`accepts`と`channels`の値にかかわらず拒否されます。`score()`と`compute_reference()`の両方を上書きし、組み込みの処理を呼ばなければ、独自の獲得関数として扱います。
`predict()`を上書きした独自のサロゲートマネージャーは、返す予測の中身を`predicts`で宣言し、同じように確認されます。[sl.surrogate.manager.SurrogateManager](surrogate_manager.md)を参照してください。`predicts = "unknown"`の場合は、採点の前に確認し、実行中に`ConfigurationError`を送出します。

## 文献パターンとの対応

| パターン | 出典 | 対応クラス |
|---|---|---|
| P1 CA-LLSO | {cite}`wei2021callso` | `sl.surrogate.training_set.LevelBased` |
| P2 CPS-MOEA | {cite}`zhang2018cpsmoea` | `sl.surrogate.training_set.TopKBipartition` |
| P3 Pairwise SAEA | {cite}`hao2024pairwise` | `sl.surrogate.training_set.PairwiseComparison` |
| P4 SAPSO pbest | （一般） | `sl.surrogate.training_set.ReferencePointComparison` |
| P5 CSEA / 事前選択 | （一般） | `sl.surrogate.training_set.KNNObjective`, `sl.surrogate.training_set.ArchiveObjective` |
| P6 制約BO | {cite}`regis2005cors,letham2019constraintbo` | `sl.surrogate.training_set.ConstraintObjective`, `sl.surrogate.training_set.KNNConstraintObjective` |

## 組み込みのTrainingSet

| クラス | パラメータ | 説明 |
|---|---|---|
| `sl.surrogate.training_set.ArchiveObjective` | なし | アーカイブ全体を生の目的値とともに使います。`sl.surrogate.manager.Global`の既定値です。 |
| `sl.surrogate.training_set.KNNObjective` | `n_neighbors=50` | `candidate_x`に最も近いアーカイブ上のk点。`sl.surrogate.manager.Local`の既定値。 |
| `sl.surrogate.training_set.ConstraintObjective` | なし | アーカイブ全体を生の制約値`g`とともに使います。 |
| `sl.surrogate.training_set.KNNConstraintObjective` | `n_neighbors=50` | `sl.surrogate.training_set.ConstraintObjective`のk-NN版 |
| `sl.surrogate.training_set.FeasibilityClassification` | `source="archive"` | 制約ごとの実行可能性判定による二値分類ラベル。 |
| `sl.surrogate.training_set.TopKBipartition` | `source="archive", top_ratio=0.5` | ソート後、上位`floor(n * top_ratio)`件にlabel=1、残りにlabel=0を付けます。 |
| `sl.surrogate.training_set.LevelBased` | `source="population", n_levels=5` | ソート後、`n_levels`個の等分されたグループに複数レベルのラベルを割り当てます。 |
| `sl.surrogate.training_set.PairwiseComparison` | `source="archive", n_pairs=None` | 2点をペアにし、比較の勝敗をラベル付けします |
| `sl.surrogate.training_set.ReferencePointComparison` | `ref_source="population_best"` | アーカイブ上の点が参照点を支配するかどうかの二値ラベル。 |

`sl.surrogate.training_set.ConstraintObjective`/`sl.surrogate.training_set.KNNConstraintObjective`は、問題に制約がない場合（`archive.g`の列が0）に`ValidationError`を送出します。`computed=True`の制約は候補ごとに直接計算するため学習列から除き、局所的なleave-one-out精度評価の学習にも残りの制約列だけを使います。すべての制約が計算指定のときは学習する制約列が残らないため拒否します。

`sl.surrogate.training_set.FeasibilityClassification`は、`Result`とサマリー履歴が使うのと同じ判定で、各制約の許容幅を反映した違反量がすべて0の行を実行可能としてラベル付けします。この判定には`computed=True`の制約も含まれます。問題に制約がない場合は`cv <= 0`にフォールバックします。

`source`引数を持つクラス（`sl.surrogate.training_set.FeasibilityClassification`/`sl.surrogate.training_set.TopKBipartition`/`sl.surrogate.training_set.LevelBased`/`sl.surrogate.training_set.PairwiseComparison`）は、`source="population"`を指定したときに`population=None`であれば、いずれも`ValidationError`を送出します。
順位付けを使う集合は、比較器が利用できない場合も`ValidationError`を送出します。
`source="population"`と`ref_source="population_best"`では、評価されなかった`sl.algorithm.PSO`の粒子のように値のない行を除きます。値のある行が1つもないときは、アーカイブを使います。
無限大の目的値や制約値は評価された値ですが、数値の学習データ集合（`sl.surrogate.training_set.ArchiveObjective`、`sl.surrogate.training_set.KNNObjective`、`sl.surrogate.training_set.ConstraintObjective`、`sl.surrogate.training_set.KNNConstraintObjective`）は近傍を選ぶ前に無限大の目的値を持つ行を除くため、k近傍集合も有限の目的値を持つ`k`行を返します。ラベル、順位、ペアの集合はそのような行を残します。マネージャーは宣言された`target_kind`に従い、独自の学習データ集合にも同じ有限目的値の絞り込みを適用します。`"objective"`と`"constraint"`は無限大の目的値を除き、`"score"`は残します。有限の行が1つも残らない場合は、すべての目的値が無限大であると示す`ValidationError`を送出します。行を除いたときは実行ごとに1回、その件数と、失敗した評価では例外を送出するか、NaNを返して`on_failure="skip"`を使う案内を含む`RuntimeWarning`を送出します。
数値を学習するモデルは無限大の値がどこにあるかを学習しないため、候補をその領域から遠ざけることもありません。そのような領域は制約として表すか、ラベルの学習データ集合を使ってください。

`sl.surrogate.training_set.PairwiseComparison`は、各ペア`(a, b)`について`train_x = [x_a, x_b]`を連結し、形状`(n_pairs, 2*dim)`の配列を構築します。元の行全体に制約規則を1回適用し、段が異なる組は段で決め、同じ段の2行はその2行だけの集団として比較します。aがbに勝つか同点なら`1`、それ以外は`0`とラベル付けします。
ペア内の順序はコンポーネントの乱数ストリームで決めるため、ラベルは元の行の並びに左右されません。同点の場合や`n_pairs`が小さい場合は、すべて同じラベルになることもあります。
集合の他の行の混雑度が組のラベルを決めることはありません。
`sl.surrogate.training_set.ReferencePointComparison`は参照行を`comparator.sort_population(ref_source)[0]`で選び、アーカイブの行をその参照行と、同じ全体への規則適用と同一段2行比較でラベル付けします。
`n_pairs=None`の場合はすべてのペア`n*(n-1)/2`個を使い、`n_pairs`が小さい場合はコンポーネントに結び付けられた乱数ストリームでペアを抽出します。

```{warning}
`sl.surrogate.training_set.PairwiseComparison`の`train_x`は`(n_pairs, 2*dim)`という特殊な形状であり、`sl.surrogate.RBF`のような標準的な回帰サロゲートとは形状が非互換です。[sl.surrogate.ComparisonSurrogate](surrogate.md)系のペア比較専用サロゲートと組み合わせる必要があります。
```

`sl.surrogate.training_set.PairwiseComparison`と異なり、`sl.surrogate.training_set.ReferencePointComparison`の`train_x`は`(n_archive, dim)`だけなので、`sl.surrogate.manager.Global`/`sl.surrogate.manager.Local`と互換性があります。

## 独自TrainingSetの実装方法

独自の学習データ抽出方式が必要な場合は、`sl.surrogate.training_set.TrainingSet`をサブクラス化し、`target_kind`を宣言して`build()`を実装します。次の例は、直近に追加された`k`件だけを学習データとして使う実装です。

```python
import saealib as sl
from saealib import TrainingData


class RecentKSet(sl.surrogate.training_set.TrainingSet):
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
import saealib as sl
from saealib import TrainingData


class BetterHalfSet(sl.surrogate.training_set.ArchiveObjective):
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

- [sl.surrogate.manager.SurrogateManager](surrogate_manager.md)：`training_set`引数を持つマネージャー
- [sl.surrogate.Surrogate](surrogate.md)：`TrainingData`の受け渡し先です。`sl.surrogate.training_set.PairwiseComparison`は`sl.surrogate.ComparisonSurrogate`系と組み合わせる必要があります。
- [sl.comparator.Comparator](../problem_and_ranking/comparators.md)：`sl.surrogate.training_set.TopKBipartition`/`sl.surrogate.training_set.LevelBased`/`sl.surrogate.training_set.PairwiseComparison`/`sl.surrogate.training_set.ReferencePointComparison`で使うソートと比較。

## 参照

- {py:class}`sl.surrogate.training_set.TrainingSet`
- {py:class}`saealib.TrainingData`
- {py:class}`saealib.surrogate.training_set.ArchiveObjective`
- {py:class}`saealib.surrogate.training_set.KNNObjective`
- {py:class}`saealib.surrogate.training_set.ConstraintObjective`
- {py:class}`saealib.surrogate.training_set.KNNConstraintObjective`
- {py:class}`saealib.surrogate.training_set.FeasibilityClassification`
- {py:class}`saealib.surrogate.training_set.TopKBipartition`
- {py:class}`saealib.surrogate.training_set.LevelBased`
- {py:class}`saealib.surrogate.training_set.PairwiseComparison`
- {py:class}`saealib.surrogate.training_set.ReferencePointComparison`
