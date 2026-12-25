---
primary_layer: layer3
page_type: concept
---

# サロゲート管理

[Surrogate](surrogate.md)がfit/predictだけを扱うのに対し、`SurrogateManager`はモデルのフィットとバッチ予測を協調させます。オプティマイザに渡したacquisitionが、返された予測をスコア化します。

マネージャーは`Optimizer(problem, surrogate=manager)`で渡すか、実行時に`ReplaceComponent("strategy.surrogate_manager", manager)`で置き換えます。
`surrogate=`に素の`Surrogate`を渡すと、問題向けの既定マネージャーで包まれます。学習データや精度評価を選ぶ場合はマネージャーを渡します。

## SurrogateManagerの役割

`SurrogateManager`は、学習データ、フィット、予測、精度報告を協調させます。

**`fit(archive, *, population=None, comparator=None, feature_encoder=None, progress=None) -> None`**：現在のアーカイブと作業用Populationに対してサロゲートをフィットします。
戦略が一連の予測呼び出しの前に呼びます。

**`predict(candidates_x, archive, *, refit=True, population=None, comparator=None, feature_encoder=None, progress=None) -> SurrogatePrediction`**：候補を予測します。
`refit=True`（既定値）では予測前にサロゲートを再学習し、`refit=False`ではアーカイブが変わっていないときに直近の学習済みモデルを再利用します。

**`last_accuracy: SurrogateAccuracy | None`**：直近のfitまたはpredictが計算した精度指標です。詳細は[サロゲート精度評価と動的切り替え](surrogate_switching.md)で扱います。
クラス属性`reports_surrogate_accuracy`は、マネージャーがこの値を公開するかを宣言します。

**`on_generation_end(gen, archive)`**：世代末フックです。既定実装は何もしません。独自マネージャーがオーバーライドできます。

マネージャーは、結び付けられた`Problem.space`と戦略の任意の`feature_encoder`から特徴入力を受け取ります。
`FeatureEncoder`は`saealib.space.FeatureEncoder`として公開される`Protocol`で、`SearchSpace.services`のサービスとして解決されます。
実行準備は、準備済みの戦略が`FeatureEncoder`を使う場合にエンコーダを選びます。`VectorSpace`は恒等エンコーディングを既定にし、選択元と理由をINFOで報告します。`PermutationSpace`と`SequenceSpace`は組み込みの既定エンコーダを使い、エンコーディングがサロゲートの学習対象を決めることを示して、明示選択を勧めるWARNINGを報告します。このWARNINGは実行を妨げません。
`SearchSpace.services`に明示されたエンコーダは既定より優先され、既定選択の診断は出ません。`ObjectSpace`と独自の空間はエンコーダを自動で補わないため、必要な戦略を使う場合は空間が提供します。
診断ストリームは`optimizer.diagnose()`で確認できます。`Optimizer.validate()`が返すのはERRORだけなので、INFOとWARNINGは診断ストリームで確認してください。

## 組み込みSurrogateManager

| クラス | 方式 |
|---|---|
| `GlobalSurrogateManager` | アーカイブ全体で1回グローバルにフィットし、全候補を一括予測する |
| `LocalSurrogateManager` | 候補ごとにk近傍でローカルフィット |
| `CompositeSurrogateManager` | 名前付きの予測チャンネルを組み合わせる |
| `PairwiseSurrogateManager` | ペア比較サロゲートで勝率を予測する |

`GlobalSurrogateManager(surrogate, training_set=None, accuracy_evaluator=None)`は、`training_set`省略時に`ArchiveObjectiveSet()`が使われます。

`LocalSurrogateManager(surrogate, training_set=None, accuracy_evaluator=None)`は、`training_set`省略時に`KNNObjectiveSet(n_neighbors=50)`が使われます。`n_neighbors`は`LocalSurrogateManager`自体のコンストラクタ引数ではなく、既定の`training_set`が持つパラメータです。候補間で同一の`surrogate`インスタンスを使い回して再フィットする実装のため、スレッドセーフではありません。

`CompositeSurrogateManager(managers)`は各名前付きマネージャーの`predict()`を呼び出し、複数チャンネルの`SurrogatePrediction`を返します。`CompositeAcquisition`を使うとチャンネルごとにacquisitionを評価し、結果のスコア配列を`product_combine`または`rank_weighted_combine(weights=None)`で組み合わせられます。

`PairwiseSurrogateManager(surrogate, training_set=None, n_ref=10)`は、`training_set`省略時に`PairwiseComparisonSet()`が使われます。`n_ref`は1以上の整数です。

各マネージャーの`training_set`/`accuracy_evaluator`引数の詳細は、それぞれ[TrainingSet](training_set.md)と[サロゲート精度評価と動的切り替え](surrogate_switching.md)を参照してください。
フィットの前に、マネージャーは`target_kind`が`"objective"`または`"constraint"`の学習データ集合から無限大の目的値を持つ行を除き、実行ごとに1回、その件数と、失敗した評価では例外を送出するかNaNを返して`on_failure="skip"`を使う案内を含む警告を送出します。

### アーカイブベースのacquisition

これらのacquisitionは候補の幾何学的な特徴をアーカイブと直接比較してスコア化するため、サロゲートの予測を必要としません。

| クラス | パラメータ | スコアの意味 |
|---|---|---|
| `NoveltyAcquisition` | `k=1` | アーカイブへのk近傍平均距離が大きいほど良い |
| `InverseDensityAcquisition` | `eps=1.0` | ε近傍密度の逆数 |
| `MaximinDistanceAcquisition` | なし | 候補間の最小距離とアーカイブまでの最小距離の合計 |

## SurrogateManagerとアーカイブベースacquisitionの拡張

独自の予測方式が必要な場合は`SurrogateManager`を継承し、アーカイブと特徴入力に応じて`predict()`と`fit()`を実装します。
`predict()`を定義するクラスは、クラス属性を2つ宣言します。組み込みのマネージャーを継承した場合も同じです。宣言がなければ、クラスを定義した時点で`ConfigurationError`になり、選べる行がメッセージに表示されます。`predict()`を上書きしないマネージャーでは、どちらも不要です。

- `predicts`：予測の中身です。
  - `"objective"`、大きいほど良いラベルや順位なら`"score"`、制約値なら`"constraint"`。
  - `"training_set"`：マネージャーが持つ`training_set`の`target_kind`と同じです。組み込みのマネージャーの予測をそのまま渡す`predict()`で使います。
  - `"unknown"`：事前には決まりません。返すすべてのチャンネルに、`PredictionChannel(value, kind="score")`のように中身を書きます。`kind`のないチャンネルは、採点の前に`ConfigurationError`になります。
  - 返すすべてのチャンネルの名前から上の値への辞書。例：`{"objective": "objective", "rank": "score"}`
- `provides_uncertainty`：`True`、`False`、`"unknown"`、またはチャンネル名からの辞書です。

値を1つだけ書いた場合は、`"objective"`チャンネルと、`kind`のないほかのチャンネルの中身を表します。宣言と異なる`kind`を書いたチャンネルは、採点の前に拒否されます。ただし、`"score"`の宣言の下で`"objective"`と書いたチャンネルは除きます。`predict()`が値を変換する場合は、新しい`PredictionChannel`を返します。辞書で書くと、どのチャンネルがあるかも`create_runtime()`に伝わり、存在しないチャンネルを読む獲得関数は評価の前に拒否されます。
実行中の`predict()`呼び出しは、独自の戦略が直接呼ぶ場合も含めて予測に宣言を当てはめ、ラベルと制約値はチャンネルの名前にかかわらず目的値としては保存しません。実行外の呼び出しは返されたままのチャンネルを受け取ります。そのような呼び出しで使う場合は、チャンネルに`kind`を書きます。`"unknown"`の場合、獲得関数との組み合わせは、開始時ではなく実行中に確認します。

```python
import numpy as np
from saealib import AcquisitionFunction, AcquisitionResult
from saealib.surrogate import PredictionChannel, SurrogateManager, SurrogatePrediction


class NearestRankManager(SurrogateManager):
    """Predict the rank of the nearest archive row; larger is better."""

    predicts = {"rank": "score"}
    provides_uncertainty = False

    def fit(self, archive, **options):
        """Nothing to train."""

    def predict(self, candidates_x, archive, **options):
        x = archive.get_array("x")
        gain = archive.get_array("f")[:, 0] * self.problem.direction[0]
        rank = np.argsort(np.argsort(gain)).astype(float)
        distance = np.linalg.norm(candidates_x[:, None] - x[None], axis=2)
        nearest = distance.argmin(axis=1)
        channel = PredictionChannel(value=rank[nearest, None])
        return SurrogatePrediction(channels={"rank": channel})


class RankAcquisition(AcquisitionFunction):
    """Prefer candidates with a larger rank."""

    reads = ("score",)
    requires_uncertainty = False
    channel = "rank"

    def evaluate(
        self,
        candidates_x,
        prediction,
        archive,
        rng=None,
        *,
        prepared=None,
        progress,
    ):
        return AcquisitionResult(scores=prediction.channels["rank"].value[:, 0].copy())
```

別のマネージャーを包み、予測をそのまま返すマネージャーでは、2つの宣言に`"unknown"`と書きます。内側のマネージャーが返す各チャンネルには、それぞれの`kind`が付きます。

```python
class CachedManager(SurrogateManager):
    """Record fit calls and return the inner manager's predictions."""

    _child_roles = {"inner": "surrogate_manager"}
    predicts = "unknown"
    provides_uncertainty = "unknown"

    def __init__(self, inner):
        self.inner = inner

    def fit(self, archive, **options):
        self.inner.fit(archive, **options)

    def predict(self, candidates_x, archive, **options):
        return self.inner.predict(candidates_x, archive, **options)
```

両方を戦略に渡します。例：`PreSelectionStrategy(20, 2, surrogate_manager=NearestRankManager(), acquisition=RankAcquisition())`

独自のアーカイブベース基準が必要な場合は`AcquisitionFunction`を継承し、`prepare()`と`evaluate()`を実装します。

```python
import numpy as np
from saealib import AcquisitionFunction, AcquisitionResult


class ConstantAcquisition(AcquisitionFunction):
    """A minimal acquisition that assigns every candidate the same score."""

    reads = ()
    requires_uncertainty = False

    def evaluate(
        self,
        candidates_x,
        prediction,
        archive,
        rng=None,
        *,
        prepared=None,
        progress,
    ):
        return AcquisitionResult(scores=np.ones(len(candidates_x)))
```

## 関連コンポーネント

- [Surrogate](surrogate.md)：`SurrogateManager`が協調させるfit/predictの実体
- [TrainingSet](training_set.md)：各`SurrogateManager`が学習データの抽出に使う
- [AcquisitionFunction](acquisition_functions.md)：スコアリング戦略で予測をスコア化する
- [サロゲート精度評価と動的切り替え](surrogate_switching.md)：`accuracy_evaluator`/`last_accuracy`の詳細
- [strategies](../execution_and_evaluation/strategies.md)：候補生成、スコアリング、評価計画を構成する

## 参照

- {py:class}`saealib.SurrogateManager`
- {py:class}`saealib.GlobalSurrogateManager`
- {py:class}`saealib.LocalSurrogateManager`
- {py:class}`saealib.CompositeSurrogateManager`
- {py:class}`saealib.PairwiseSurrogateManager`
- {py:func}`saealib.product_combine`
- {py:func}`saealib.rank_weighted_combine`
- {py:class}`saealib.NoveltyAcquisition`
- {py:class}`saealib.InverseDensityAcquisition`
- {py:class}`saealib.MaximinDistanceAcquisition`
