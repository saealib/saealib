---
primary_layer: layer3
page_type: concept
---

# サロゲート管理

[sl.surrogate.Surrogate](surrogate.md)がfit/predictだけを扱うのに対し、`sl.surrogate.manager.SurrogateManager`はモデルのフィットとバッチ予測を協調させます。オプティマイザに渡したacquisitionが、返された予測をスコア化します。

マネージャーは`Optimizer(problem, surrogate=manager)`で渡すか、実行時に`ReplaceComponent("strategy.surrogate_manager", manager)`で置き換えます。
`surrogate=`に素の`sl.surrogate.Surrogate`を渡すと、問題向けの既定マネージャーで包まれます。学習データや精度評価を選ぶ場合はマネージャーを渡します。

制約のある問題では、既定の管理部品が、`minimize`、`maximize`、`Optimizer`、実行時の組み立てのいずれでも、mainアーカイブの行で目的とすべての制約を学習します。既定であることはフレームワークが作成したときに記録し、設定が変わるまでコピーとpresetを通して保ちます。`n_neighbors`や`transform`、`accuracy_evaluator`などを追加した場合は保持して明示した管理部品として扱います。既定の管理部品でライブラリが選んだ学習対象の一覧は、設定の変更、モデルの差し替え、コピー、presetを通してもライブラリが選んだものとして保たれ、目的だけを学ぶフォールバックを利用できます。利用者が`targets`を明示したときだけ、このフォールバックは終わります。明示した管理部品は設定どおりに動かし、制約を学習しない場合は{term}`準備時 <preparation>`に`constraints_not_learned`警告を出します。既定の管理部品では、モデルの`check_fit`が制約列を拒否して目的列を受け入れる場合、目的と制約を要求したのにモデルが目的列の数だけを返す場合、またはモデルが受け取る行で制約列を学習できない場合（有限の値がない、RBFで有限の行が1本だけ、`sl.surrogate.rbf_kernel.Cubic`・`sl.surrogate.rbf_kernel.ThinPlateSpline`・`polynomial_degree=1`の多項式基底に対して行が少なすぎるかアフィン従属、`sl.surrogate.SklearnLGBM`で2行未満、出力をまとめて学ぶモデルで全列が有限な行がない）に、そのすべての行で目的だけを学ぶフォールバックにして、そのモデルについて`constraint_learning_fallback`警告を1回出し、`surrogate.manager.Local(model)`で警告なしに目的だけを学び続ける方法と`surrogate.PerObjective([...])`で制約も学ぶ方法を示します。モデルを替えると新しいモデルに判断し直し、そのモデルもフォールバックする場合は改めて警告を出します。既定の管理部品では、`sl.surrogate.Torch.check_fit`は厳密に`nn.Linear`である層、または最後のモジュールが厳密に`nn.Linear`である厳密な`nn.Sequential`からのみ対象列の幅を読み取り、それ以外のモジュールと`predict`を上書きした派生クラスには幅を返しません。読み取れた幅が一致しない場合はフィット前に拒否し、目的列だけを返すモデルは予測の形から検出して、目的だけを学ぶ場合に使う行で目的に再フィットします。制約の`targets`を明示した管理部品でモデルがその列を拒否する場合は実行前に`check_fit_refused`で拒否し、モデルが目的列だけを返す場合はフォールバックせず予測の形のエラーを出します。どちらにも同じ案内を含めます。既定の管理部品で制約列を要求しているときにサロゲートの`fit`が例外を送出すると、同じ2つの案内を含む実行時警告を出した後で元の例外をそのまま再送出します。警告を例外にする設定でも、警告が元の例外を置き換えることはありません。目的だけを学ぶフォールバックが学習対象の制約を落とした場合、計算指定の列も含めて部分的な制約{term}`予測量 <predicted quantity>`は公開せず、獲得関数が制約予測量を読むときは準備時に不足を報告します。`computed=True`の制約は学習せず、`evaluation_adapter`を含む評価器のペイロードを使って、評価回数に数えずに候補ごとに直接計算し、目的だけを学ぶ管理部品でも予測標準偏差は0になります。すべての制約が計算指定のときは、目的だけを学ぶ管理部品でも完全な正確値の制約予測量を供給します。詳細は[制約と違反の集約](../problem_and_ranking/constraints.md)を参照してください。

## SurrogateManagerの役割

`sl.surrogate.manager.SurrogateManager`は、学習データ、フィット、予測、精度報告を協調させます。

**`fit(archive, *, population=None, comparator=None, feature_encoder=None) -> None`**：現在のアーカイブと作業用Populationに対してサロゲートをフィットします。
戦略が一連の予測呼び出しの前に呼びます。

**`predict(candidates_x, archive, *, refit=True, population=None, comparator=None, feature_encoder=None) -> SurrogatePrediction`**：候補を予測します。
`refit=True`（既定値）では予測前にサロゲートを再学習し、`refit=False`ではアーカイブが変わっていないときに直近の学習済みモデルを再利用します。ただし、共有学習を行う`Single`と`targets`付きの`Global`では、直近のfit後にサロゲートまたは子を交換すると再学習します。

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
| `sl.surrogate.manager.Global` | アーカイブ全体で1回グローバルにフィットし、全候補を一括予測する |
| `sl.surrogate.manager.Local` | 候補ごとにk近傍でローカルフィット |
| `sl.surrogate.manager.Composite` | 名前付きの予測量を組み合わせる |
| `sl.surrogate.manager.Pairwise` | ペア比較サロゲートで勝率を予測する |

`sl.surrogate.manager.Global(surrogate, training_set=None, accuracy_evaluator=None, *, targets=None)`は、`training_set`省略時に`sl.surrogate.training_set.ArchiveObjective()`が使われます。`targets`を指定すると`sl.surrogate.rows.AllRows()`と共有学習を使い、`training_set`とは同時に指定できません。

`sl.surrogate.manager.Local(surrogate, training_set=None, accuracy_evaluator=None, *, targets=None, n_neighbors=None)`は、`training_set`と`targets`をどちらも省略すると`sl.surrogate.training_set.KNNObjective(n_neighbors=n_neighbors)`を使います。`n_neighbors`の既定は50です。
`targets`を指定すると`sl.surrogate.rows.Nearest(n_neighbors)`と候補ごとの学習を使い、`training_set`とは同時に指定できません。`training_set`と`n_neighbors`の同時指定も拒否されます。候補間で同じ`surrogate`を使い回して再フィットするため、このマネージャーはスレッドセーフではありません。`n_neighbors`はそれを使う子に保存されます。`strategy.surrogate_manager.training_set`の`n_neighbors`を変更するか、`targets`の場合は`strategy.surrogate_manager.rows`の`k`を変更してください。

```python
# training_set の場合
runtime.request(sl.SetParameter("strategy.surrogate_manager.training_set", "n_neighbors", 6))
# targets の場合
runtime.request(sl.SetParameter("strategy.surrogate_manager.rows", "k", 6))
```

`sl.surrogate.manager.Composite(managers)`は各名前付きマネージャーの`predict()`を呼び出し、複数予測量の`SurrogatePrediction`を返します。`sl.acquisition.Composite`を使うと予測量ごとにacquisitionを評価し、結果のスコア配列を`product_combine`または`rank_weighted_combine(weights=None)`で組み合わせられます。`rank_weighted_combine`は同点のスコアに同じ順位を与えるため、同点の候補を並べ替えても合成点数は変わりません。

`sl.surrogate.manager.Pairwise(surrogate, training_set=None, n_ref=10)`は、`training_set`省略時に`sl.surrogate.training_set.PairwiseComparison()`が使われます。`n_ref`は1以上の整数です。

各マネージャーの`training_set`/`accuracy_evaluator`引数の詳細は、それぞれ[sl.surrogate.training_set.TrainingSet](training_set.md)と[サロゲート精度評価と動的切り替え](surrogate_switching.md)を参照してください。
フィットの前に、マネージャーは`target_kind`が`"objective"`または`"constraint"`の学習データ集合から無限大の目的値を持つ行を除き、実行ごとに1回、その件数と、失敗した評価では例外を送出するかNaNを返して`on_failure="skip"`を使う案内を含む警告を送出します。

### アーカイブベースのacquisition

これらのacquisitionは候補の幾何学的な特徴をアーカイブと直接比較してスコア化するため、サロゲートの予測を必要としません。

| クラス | パラメータ | スコアの意味 |
|---|---|---|
| `sl.acquisition.Novelty` | `k=1` | アーカイブへのk近傍平均距離が大きいほど良い |
| `sl.acquisition.InverseDensity` | `eps=1.0` | ε近傍密度の逆数 |
| `sl.acquisition.MaximinDistance` | なし | 候補間の最小距離とアーカイブまでの最小距離の合計 |

## targets、行、学習の単位

`sl.surrogate.manager.Single`は、予測するものを`targets`で、学習に使う行を`rows`で選びます。`sl.surrogate.manager.Global`と`sl.surrogate.manager.Local`は、よく使う2組を短く書くためのものです。`targets`を省略すると、`training_set`で学習データを選びます。この経路では、制約値、ラベル、順位、勝率は変換されず、子サロゲートに付けた変換の`columns`はその子自身の列の番号を表します（目的が1つだけなら0列目です）。
`targets`は`"f"`と`"g"`を受け付け、それぞれ問題の列に展開します。`computed=True`の制約は学習する制約列から除き、直接計算した値で埋めます。次の例は目的と制約を1つのモデルで予測します。

```python
import numpy as np
import saealib as sl

problem = sl.Problem(
    func=lambda x: float(np.sum(np.asarray(x) ** 2)),
    dim=2,
    n_obj=1,
    direction=np.asarray([-1.0]),
    lb=[-1.0, -1.0],
    ub=[1.0, 1.0],
    constraints=[sl.InequalityConstraint(lambda x: float(x[0] + x[1] - 1.0))],
)
manager = sl.surrogate.manager.Global(
    sl.surrogate.RBF(sl.surrogate.rbf_kernel.Gaussian()), targets=["f", "g"]
)
optimizer = sl.Optimizer(
    problem,
    strategy=sl.strategy.IndividualBased(0.1, surrogate_manager=manager),
    initializer=sl.initializer.LHS(8, 8),
    termination=sl.max_fe(20),
)
runtime = optimizer.create_runtime(seed=0)
runtime.run()
result = runtime.result()
print(result.archive.get_array("f").shape[1], result.archive.get_array("g").shape[1])
```

`rows`は学習元と学習に使う行を決めます。`sl.surrogate.rows.AllRows()`はアーカイブの全行、`sl.surrogate.rows.PopulationRows()`は個体群、`sl.surrogate.rows.Nearest(k)`は候補ごとに最も近い`k`行を使います。`sl.surrogate.rows.Nearest(k, around="population")`は個体群に最も近い行を使い、共有学習にも使えます。独自の`sl.surrogate.rows.RowSelector`は`select(data)`から`data.x`の行番号を返し、対応する目的列を`data.f`で読めます。`data.f`にはその部品の`f`変換が掛かります。距離にはその行選択部品自身の`x`変換を使い、行選択部品を別の行選択部品の中に入れた場合も、それぞれが自分の変換で距離を計算します。
`fit_scope`は学習の単位を決めます。`"shared"`は1回だけ学習して全候補で使い回し、`"candidate"`は候補または候補の群ごとに学習します。独自の`sl.surrogate.fit_scope.FitScope`は候補ごとに1つの群ラベルを返します。ラベルは全候補をちょうど1回ずつ含む必要があり、型によらずNaNは拒否されます。`one_fit = True`は全候補で1回学習することを表します。`around="population"`を書かない`sl.surrogate.rows.Nearest(k)`は候補ごとの学習が必要なので、`"shared"`との組み合わせは準備時に拒否されます。`sl.surrogate.rows.AllRows()`と候補ごとの学習の組み合わせは警告になります。
`accuracy_evaluator`は`one_fit=True`の学習単位が必要で、目的（`"f"`）の列だけを評価します。実行前の検査では、目的列だけについても`check_fit`を呼びます。`targets`を使う場合、精度はすべての目的列が有限な共通行のうち、行の部品が選んだ行で1回だけ計算します。直前に学習した列と行がその目的列と共通行に一致しない場合は、目的列と共通行だけで学び直してから評価し、この学び直しでも`post_fit`を呼びます。その選択が0行なら、前回の値を残さず空の`SurrogateAccuracy()`にします。`targets=["g"]`のように目的の列を含まない指定に`accuracy_evaluator`を付けると、構築時に拒否されます。

```python
import saealib as sl

local = sl.surrogate.manager.Single(
    sl.surrogate.RBF(sl.surrogate.rbf_kernel.Gaussian()),
    targets=["f", "g"],
    rows=sl.surrogate.rows.Nearest(20),
    fit_scope="candidate",
)
shared = sl.surrogate.manager.Single(
    sl.surrogate.RBF(sl.surrogate.rbf_kernel.Gaussian()),
    targets=["f", "g"],
    rows=sl.surrogate.rows.Nearest(20, around="population"),
    fit_scope="shared",
)
```

`"f[0]"`のような列の一部、`"cv"`、独自の`PredictionTarget`はまだ使えません。`targets`を使う管理部品を`sl.surrogate.manager.Composite`や別の管理部品の中に入れる構成も、まだ使えません。入れ子の`targets`管理部品は準備時に拒否されます。`targets`と`training_set`は同時に指定できません。
この経路の変換は[値の変換](transforms.md)を参照してください。`targets`を使う場合、`with_transform(f=...)`の`columns`は`sl.surrogate.PerObjective`の子でも常に問題の目的の番号を表します。`columns`を指定しない変換は、学習するすべての対象列に掛かります。

モデルが`covariance`か`samples`を返したとき、1回の学習がその予測量の全列だけを持つなら、別の予測量を別の学習で学んでいても、マネージャーはその予測量の値を保ちます。1回の学習が複数の予測量にまたがる場合や、1つの予測量が複数の学習に分かれる場合は拒否します。エラーにはモデル名、返した物、直し方（対象を1種類にする、またはモデルが`std`だけを返す）を示します。候補ごとの学習では、候補間の共分散と標本を`sl.surrogate.manager.Local`と同様に捨てます。
`targets`を使う管理部品が学習した状態を保存するとき（`fit_scope.one_fit=True`）、モデルはその状態を通常のインスタンス属性に持ちます。`__slots__`の属性に学習後の値が入っているモデルは、継承元や子モデルの分も含めて、クラス名と属性名を示して拒否されます。候補ごとの学習はモデルをすぐ使うだけで、状態を保存しません。

## SurrogateManagerとアーカイブベースacquisitionの拡張

独自の予測方式が必要な場合は`sl.surrogate.manager.SurrogateManager`を継承し、アーカイブと特徴入力に応じて`predict()`と`fit()`を実装します。
`predict()`を定義するクラスは、クラス属性を2つ宣言します。組み込みのマネージャーを継承した場合も同じです。宣言がなければ、クラスを定義した時点で`ConfigurationError`になり、選べる行がメッセージに表示されます。`predict()`を上書きしないマネージャーでは、どちらも不要です。

- `predicts`：予測の中身です。
  - `"objective"`、大きいほど良いラベルや順位なら`"score"`、制約値なら`"constraint"`。
  - `"training_set"`：マネージャーが持つ`training_set`の`target_kind`と同じです。組み込みのマネージャーの予測をそのまま渡す`predict()`で使います。
  - `"unknown"`：事前には決まりません。返すすべての予測量に、`PredictedQuantity(value, kind="score")`のように中身を書きます。`kind`のない予測量は、採点の前に`ConfigurationError`になります。
  - 返すすべての予測量の名前から上の値への辞書。例：`{"objective": "objective", "rank": "score"}`
- `provides_uncertainty`：`True`、`False`、`"unknown"`、または予測量名からの辞書です。

値を1つだけ書いた場合は、`"objective"`予測量と、`kind`のないほかの予測量の中身を表します。宣言と異なる`kind`を書いた予測量は、採点の前に拒否されます。ただし、`"score"`の宣言の下で`"objective"`と書いた予測量は除きます。`predict()`が値を変換する場合は、新しい`PredictedQuantity`を返します。辞書で書くと、どの予測量があるかも`create_runtime()`に伝わり、存在しない予測量を読む獲得関数は評価の前に拒否されます。
実行中の`predict()`呼び出しは、独自の戦略が直接呼ぶ場合も含めて予測に宣言を当てはめ、ラベルと制約値は予測量の名前にかかわらず目的値としては保存しません。実行外の呼び出しは返されたままの予測量を受け取ります。そのような呼び出しで使う場合は、予測量に`kind`を書きます。`"unknown"`の場合、獲得関数との組み合わせは、開始時ではなく実行中に確認します。

```python
import numpy as np
import saealib as sl


class NearestRankManager(sl.surrogate.manager.SurrogateManager):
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
        quantity = sl.surrogate.PredictedQuantity(value=rank[nearest, None])
        return sl.surrogate.SurrogatePrediction(quantities={"rank": quantity})


class RankAcquisition(sl.acquisition.AcquisitionFunction):
    """Prefer candidates with a larger rank."""

    accepts = ("score",)
    requires_uncertainty = False
    quantities = ("rank",)

    def evaluate(
        self,
        candidates_x,
        prediction,
        archive,
        rng=None,
        *,
        prepared=None,
    ):
        return sl.AcquisitionResult(scores=prediction.quantities["rank"].value[:, 0].copy())
```

別のマネージャーを包み、予測をそのまま返すマネージャーでは、2つの宣言に`"unknown"`と書きます。内側のマネージャーが返す各予測量には、それぞれの`kind`が付きます。

```python
import saealib as sl


class CachedManager(sl.surrogate.manager.SurrogateManager):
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

両方を戦略に渡します。例：`sl.strategy.PreSelection(20, 2, surrogate_manager=NearestRankManager(), acquisition=RankAcquisition())`

独自のアーカイブベース基準が必要な場合は`sl.acquisition.AcquisitionFunction`を継承し、`prepare()`と`evaluate()`を実装します。

```python
import numpy as np
import saealib as sl


class ConstantAcquisition(sl.acquisition.AcquisitionFunction):
    """A minimal acquisition that assigns every candidate the same score."""

    accepts = ()
    requires_uncertainty = False

    def evaluate(
        self,
        candidates_x,
        prediction,
        archive,
        rng=None,
        *,
        prepared=None,
    ):
        return sl.AcquisitionResult(scores=np.ones(len(candidates_x)))
```

`targets`を使う管理部品では、行、モデル、獲得関数も同じ境界で拡張できます。独自の`sl.surrogate.rows.RowSelector`は`select(data)`から`data.x`の行番号を返し、対応する目的列を`data.f`で読めます。`source(data)`を上書きするとアーカイブではなく個体群を使えます。

```python
import numpy as np
import saealib as sl


class CenterRows(sl.surrogate.rows.RowSelector):
    """Use the k rows nearest to the center of the selected collection."""

    def __init__(self, k=5):
        self.k = k

    def select(self, data):
        center = np.mean(data.x, axis=0, keepdims=True)
        return np.argsort(data.distances(center)[0])[: self.k]
```

独自の`sl.surrogate.RegressionSurrogate`は`fit`と`predict`を実装します。`check_fit(data)`は`data.n_features`（符号化後の幅。分からないときは`None`）と`data.targets`（各項目は`name`と`levels`を持つ）を受け取り、`True`、理由の文字列、または`None`を返します。`sl.surrogate.PostFitSurrogate.check_fit`は内側のモデルの答えを返します。`sl.surrogate.PerObjective.check_fit`は自分の列数を確認した後、各子モデルに対応する1列と同じ`n_features`を渡します。最初の拒否の理由を返し、拒否がなく子のどれかが`None`を返した場合は`None`を返します。`fit`を上書きした派生クラスでは、組み込みの`check_fit`規則により`None`になります。`sl.surrogate.Torch.check_fit`でも、`predict`を上書きした派生クラスには幅の答えを返しません。

```python
import numpy as np
import saealib as sl


class MeanSurrogate(sl.surrogate.RegressionSurrogate):
    """Predict the training mean for every target column."""

    def fit(self, train_x, train_y):
        values = np.asarray(train_y, dtype=float).reshape(len(train_x), -1)
        self.mean = values.mean(axis=0)

    def predict(self, test_x):
        rows = len(np.atleast_2d(test_x))
        return sl.SurrogatePrediction.objective(np.tile(self.mean, (rows, 1)))

    def check_fit(self, data):
        return "expects two target columns" if len(data.targets) != 2 else True
```

独自の`sl.acquisition.PointwiseAcquisition`は`quantities = ("objective", "constraint")`、`accepts = {"objective": ("objective",), "constraint": ("constraint",)}`、`requires_uncertainty`を宣言できます。準備時に予測量の有無が確認されます。

```python
import numpy as np
import saealib as sl


class PenalizedMean(sl.acquisition.PointwiseAcquisition):
    """Prefer low objectives with small constraint violations."""

    quantities = ("objective", "constraint")
    accepts = {
        "objective": ("objective",),
        "constraint": ("constraint",),
    }
    requires_uncertainty = False

    def compute_reference(self, archive, rng=None):
        return None

    def score(self, prediction, reference=None, rng=None):
        gain = prediction.quantities["objective"].value[:, 0] * self.problem.direction[0]
        violation = np.maximum(
            prediction.quantities["constraint"].value, 0.0
        ).sum(axis=1)
        return gain - 10.0 * violation
```

## 関連コンポーネント

- [sl.surrogate.Surrogate](surrogate.md)：`sl.surrogate.manager.SurrogateManager`が協調させるfit/predictの実体
- [sl.surrogate.training_set.TrainingSet](training_set.md)：各`sl.surrogate.manager.SurrogateManager`が学習データの抽出に使う
- [sl.acquisition.AcquisitionFunction](acquisition_functions.md)：スコアリング戦略で予測をスコア化する
- [サロゲート精度評価と動的切り替え](surrogate_switching.md)：`accuracy_evaluator`/`last_accuracy`の詳細
- [strategies](../execution_and_evaluation/strategies.md)：候補生成、スコアリング、評価計画を構成する

## 参照

- {py:class}`sl.surrogate.manager.SurrogateManager`
- {py:class}`saealib.surrogate.manager.Global`
- {py:class}`saealib.surrogate.manager.Local`
- {py:class}`saealib.surrogate.manager.Composite`
- {py:class}`saealib.surrogate.manager.Pairwise`
- {py:class}`saealib.surrogate.manager.Single`
- {py:class}`sl.surrogate.rows.RowSelector`
- {py:class}`sl.surrogate.fit_scope.FitScope`
- {py:func}`saealib.product_combine`
- {py:func}`saealib.rank_weighted_combine`
- {py:class}`saealib.acquisition.Novelty`
- {py:class}`saealib.acquisition.InverseDensity`
- {py:class}`saealib.acquisition.MaximinDistance`
