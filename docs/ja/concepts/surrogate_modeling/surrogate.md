---
primary_layer: layer3
page_type: concept
---

# Surrogate

`saealib`は、目的関数を近似する予測モデルの責務を`sl.surrogate.Surrogate`という差し替え可能なコンポーネントに限定しています。
`sl.surrogate.Surrogate`はfit/predictだけを知り、予測値をどうスコアに変換するか（[sl.acquisition.AcquisitionFunction](acquisition_functions.md)）や、学習データをどこから集めるか（[sl.surrogate.training_set.TrainingSet](training_set.md)、[sl.surrogate.manager.SurrogateManager](surrogate_manager.md)経由）は一切知りません。

## Surrogateの役割

`sl.surrogate.Surrogate`が実装を要求するメソッドは2つあります。

**`fit(train_x, train_y) -> None`**：形状`(n_samples, n_features)`の入力と、形状`(n_samples, n_obj)`（単目的では`(n_samples,)`）の出力でモデルを学習します。

**`predict(test_x) -> SurrogatePrediction`**：形状`(n_samples, n_features)`の入力に対する予測を返します。

クラス属性`provides_uncertainty: bool = False`は、予測が不確実性（標準偏差）を伴うかどうかを示します。
既定は`False`で、ガウス過程の実装だけが`True`にオーバーライドします。

`sl.surrogate.Surrogate`と`predict()`の間には2つのマーカー基底クラスがあります。

**`sl.surrogate.RegressionSurrogate`**：`train_y`が実数値の目的関数出力である回帰サロゲート向けのマーカー。

**`sl.surrogate.ComparisonSurrogate`**：`train_y`が`{0, 1}`の二値比較ラベルである比較サロゲート向け。
`predict_proba(test_x) -> SurrogatePrediction`（値は`[0, 1]`の勝率）が主インターフェースで、`predict()`は既定で`predict_proba()`に委譲します。

## SurrogatePrediction

`predict()`の戻り値は`SurrogatePrediction`という統一データクラスです。

| フィールド | 内容 |
|---|---|
| `quantities` | 名前付き`PredictedQuantity`の辞書。各{term}`予測量 <predicted quantity>`は形状`(n_samples, n_output)`の`value`と任意の`std`を保持します。省略できる`kind`は値の中身を表します |
| `label` | 分類モデルのみが持つクラスラベル |
| `metadata` | SHAP値など実装固有の付加情報を格納する`dict` |
| `x` | 任意のクエリ点。形状`(n_samples, n_features)` |

`value`と`std`は、予測が指す予測量（既定は`"objective"`）の便利なプロパティです。`SurrogatePrediction.objective(value, std=None)`は単一目的の予測を作ります。獲得関数が宣言する[`quantities`](acquisition_functions.md)が、読む予測量を決めます。
サロゲートの予測が目的関数値ではない量（新規性スコアなど）を表す場合、この仕組みによってpbestのような値が汚染されるのを防ぎます。
`sl.acquisition.Novelty`などのアーカイブベースの基準は、候補とアーカイブの設計点を直接受け取ります。

## 組み込みSurrogate

**`sl.surrogate.RBF(kernel, polynomial_degree="auto", solver="lstsq", alpha=1e-8)`**：RBF補間によるサロゲートです{cite}`gutmann2001rbf,regis2005cors,rasmussen2006gpml`（RBF補間自体の起源はHardy, 1971）。
`kernel`は既定値を持たない必須の`sl.surrogate.rbf_kernel.RBFKernel`オブジェクトです（組み込みカーネルは以下に示します）。カスタムカーネルは`evaluate(r)`を実装するサブクラスとして作ります。
`predict()`は`std=None`を明示的に返します（RBF補間は不確実性を提供しません）。

| パラメータ | 値 | 役割 |
|---|---|---|
| `polynomial_degree` | `"auto"`（既定） / `None` / `0` / `1` | 補間系を多項式項で拡張します（`kernel.auto_polynomial_degree`から決定 / なし / 定数 / 線形）。`sl.surrogate.rbf_kernel.ThinPlateSpline`のような条件付き正定値カーネルには多項式項が必要です。`sl.surrogate.rbf_kernel.Gaussian`のような狭義正定値カーネルには不要ですが、`"auto"`は定数項に解決されます。目的関数値すべてに同じ定数を足しても予測が変わらないようにするためです。 |
| `solver` | `"lstsq"`（既定） / `"solve"` / `"tikhonov"` | 線形系（多項式項で拡張されている場合を含む）の解法：最小二乗法（ランク落ちした系にも対応） / 直接法 / `alpha`によるリッジ正則化。 |
| `alpha` | `1e-8`（既定） | リッジ正則化の強さ。`solver="tikhonov"`の場合だけ使われます。 |

`kernel`と`polynomial_degree`は設定した値そのものです。`resolved_kernel`と`resolved_polynomial_degree`は、`fit()`が実際に解決して使う値を公開し、設定した`sl.surrogate.rbf_kernel.RBFKernel`インスタンス自体は不変に保ちます。
`kernel`/`polynomial_degree`/`solver`/`alpha`を再設定すると、fit済みの状態は無効になり、次の`fit()`まで`predict()`は`RuntimeError`を送出します。

`length_scale`フィールドを持つカーネル（[変換後の変数](transforms.md)の単位で、既定では上下限の幅が1）は、`None`のままにすると訓練点間のペアワイズ距離の中央値へ自動的に解決されます。

各カーネルは独立した2つの次数を宣言します。`min_polynomial_degree`はそのカーネルが受け付ける最小の次数で、これを下回る値（`None`を含む）を渡すと`ValidationError`になります。`auto_polynomial_degree`は`polynomial_degree="auto"`の解決先で、最小次数より高いことがあります。

| カーネル | 式 | `min_polynomial_degree` | `"auto"`の解決先 |
|---|---|---|---|
| `sl.surrogate.rbf_kernel.Gaussian` | $\exp\left(-\dfrac{r^2}{2\,\ell^2}\right)$ | なし | `0`（定数） |
| `sl.surrogate.rbf_kernel.ThinPlateSpline` | $r^2 \log r$（`length_scale`は未使用） | `1`（線形） | `1`（線形） |
| `sl.surrogate.rbf_kernel.Linear` | $r$（`length_scale`は未使用） | `0`（定数） | `0`（定数） |
| `sl.surrogate.rbf_kernel.Cubic` | $r^3$（`length_scale`は未使用） | `1`（線形） | `1`（線形） |
| `sl.surrogate.rbf_kernel.Multiquadric` | $\sqrt{r^2 + \ell^2}$ | `0`（定数） | `0`（定数） |
| `sl.surrogate.rbf_kernel.Matern`（`nu=0.5/1.5/2.5`） | Matérn共分散。`length_scale` = $\ell$ | なし | `0`（定数） |

6種類のカーネルと3種類の`solver`はいずれもサポート対象です。それぞれテストで検証されており、そのまま利用できます。`sl.surrogate.rbf_kernel.Gaussian`や`sl.surrogate.rbf_kernel.Matern`に`polynomial_degree=None`を渡すこともサポートしており、`"auto"`が追加する定数項を落とせます。

**`sl.surrogate.Kriging(length_scale=None, nugget=1e-10, *, joint_covariance=False)`**：追加の依存なしで動くガウス過程 / Kriging回帰サロゲートです（NumPy/SciPyのみ）{cite}`sacks1989dace,rasmussen2006gpml`。
平均0のMatérn 5/2 ARDカーネルを使い、目的値には既定で`default_transform={"f": StandardScaling()}`を適用します（`SklearnGPR`と同じです）。
既定の`length_scale=None`では、`fit()`のたびに変数ごとの長さスケールを、学習データの列ごとの範囲（定数列は`1.0`）を掛けた`[1e-2, 1e2]`の範囲で、決定的な複数開始点のL-BFGS-Bにより対数長さスケール空間で周辺尤度を最大化して学習します。探索範囲と開始点を列の範囲に合わせるため、`x`の元の単位のまま再スケーリングせずに学習できます。信号分散は目的ごとの閉形式プロファイル`(y^T A^{-1} y) / n`（`A = R + nugget * I`）なので、学習後の共分散は`sigma_f^2 * (R + nugget * I)`になります。最適化に失敗したときや全目的が定数のときは、有限で正の長さスケールを保って`RuntimeWarning`を1回出します。学習を避けるには`length_scale`を明示してください。マネージャー経由で学習するときは`sl.surrogate.manager.Global`か`sl.surrogate.manager.Single`を推奨します。既定の`Local`マネージャーは候補ごとに1回学習します。変数1つあたり10行未満では長さスケールの学習が不安定になることがあり、予測標準偏差が過小に出ることがあります。ノイズのある目的では`nugget`を上げてください。観測ノイズは学習しません。
`length_scale`にスカラーまたは系列を渡すとハイパーパラメータは固定されます。スカラーは全特徴量に同じ値を使い、系列は特徴量ごとの長さスケールとして扱い、信号分散は1で、`nugget`は訓練共分散の対角成分に加えます。
`length_scales`は直近のfitで使った特徴量ごとの長さスケールの防御的なコピーを返します。複数目的の学習fitでは特徴量ごとの長さスケールを目的間で共有し、信号分散は目的ごとに学習します。`length_scale`や`nugget`を変えるとfit済みの状態は無効になります。
`length_scale`の単位は呼び出し方で変わります。マネージャー経由では変数が上下限で`[0, 1]`に割られるため、`1.0`は上下限の幅全体を表します。直接`fit(x, y)`を呼ぶと、`x`の元の単位で数えます。マネージャーで元の単位を使うには`with_transform(x=None)`を指定します。
入力が不正なとき、`nugget=0`で重複する行があるとき、`joint_covariance=True`で出力列が複数あるとき、または訓練共分散が正定値でないとき、`fit`は`ValidationError`を送出します。
`predict`は目的ごとに独立した過程の`value`と`std`を形状`(n_test, n_obj)`で返し、密な逆行列を作らず三角行列の系を解きます。非常に小さい正の`length_scale`ではNaNを返さず相関がゼロになる極限として扱います。
既定の`joint_covariance=False`では`covariance`は`None`です。これにより、1回のfitで目的と制約をまとめて学習する既定のマネージャーでも利用できます。
`joint_covariance=True`では、テスト点間の事後`covariance`も形状`(n_test, n_test)`で返します。この設定は単目的回帰だけに使えます。準備時には複数目的の問題で評価前に拒否され、`fit`は複数の出力列を拒否します。単目的では`StandardScaling`の逆換算により元の目的値の単位で共分散を返します。
目的と制約の両方にまたがる共分散はマネージャーに拒否されるため、`joint_covariance=True`のモデルでは目的と制約に別々のマネージャーを使うか、`targets=["f"]`のように対象を1種類に限定してください。
`sl.acquisition.BatchExpectedImprovement`を`Kriging`と使うときは、候補間の相関を得るために`joint_covariance=True`が必要です。既定の`covariance=None`では候補を独立とみなします。

**`sl.surrogate.Quadratic()`**：通常の最小二乗法（`numpy.linalg.lstsq`）で学習する、追加の依存なしの二次多項式応答曲面です（NumPy/SciPyのみ）{cite}`sacks1989dace`。
基底は定数項、各線形項、各二乗項、各ペアの交差項で、`d`特徴量あたり`1 + d + d(d + 1) / 2`個の係数を持ち、順序は`[1, x_0, ..., x_{d-1}, x_0^2, x_0 x_1, ..., x_{d-1}^2]`です。
データ数が係数より少ない場合やランク落ちの訓練集合では、失敗せずに最小ノルムの最小二乗解を返します。
`predict`は`value`を形状`(n_test, n_obj)`で返し、`std=None`です。モデルは`provides_uncertainty = False`を宣言します。

### `Kriging`と`SklearnGPR`の使い分け

scikit-learnを依存に入れられないとき、単目的の候補間共分散を`BatchExpectedImprovement`に渡したいとき、または長さスケールを明示的に固定したいときは`sl.surrogate.Kriging`を選びます。scikit-learnの他のカーネルや最適化の再開始、より幅広いハイパーパラメータの指定が必要なときは`sl.surrogate.SklearnGPR`を選びます。固定カーネルで数百行を扱う場合も、`SklearnGPR(kernel=..., optimizer=None)`のほうが速いです。`SklearnGPR()`は学習可能なカーネルや最適化器を渡さない限り既定の固定カーネルを使うため、長さスケールを学習しません。一方`Kriging()`は既定でARD長さスケールを学習します。どちらのモデルも既定で目的値を標準化します。


```python
import numpy as np
import saealib as sl

train_x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
train_y = np.array([0.0, 1.0, 1.0, 2.0])
test_x = np.array([[0.5, 0.5]])

kriging = sl.surrogate.Kriging(length_scale=1.0, nugget=1e-10)
kriging.fit(train_x, train_y)
prediction = kriging.predict(test_x)
assert prediction.value.shape == (1, 1)
assert prediction.std is not None
assert prediction.quantities["objective"].covariance is None

joint_kriging = sl.surrogate.Kriging(
    length_scale=1.0, nugget=1e-10, joint_covariance=True
)
joint_kriging.fit(train_x, train_y)
joint_prediction = joint_kriging.predict(test_x)
assert joint_prediction.quantities["objective"].covariance.shape == (1, 1)

quadratic = sl.surrogate.Quadratic()
quadratic.fit(train_x, train_y)
quadratic_prediction = quadratic.predict(test_x)
assert quadratic_prediction.value.shape == (1, 1)
assert quadratic_prediction.std is None
```

どちらのモデルも、対象を指定したマネージャー経由でサロゲート支援の戦略に渡せます。

```python
import numpy as np
import saealib as sl

problem = sl.Problem(
    lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-5.0, -5.0],
    ub=[5.0, 5.0],
)
manager = sl.surrogate.manager.Single(
    sl.surrogate.Kriging(length_scale=1.0, nugget=1e-10),
    targets=["f"],
    rows=sl.surrogate.rows.AllRows(),
    fit_scope="shared",
)
optimizer = sl.Optimizer(
    problem,
    strategy=sl.strategy.IndividualBased(0.5, surrogate_manager=manager),
    initializer=sl.initializer.LHS(8, 8),
    termination=sl.max_fe(16),
)
```

**`sl.surrogate.PerObjective(surrogates)`**：`sl.surrogate.RegressionSurrogate`のサブクラスで、目的ごとに異なるサロゲートを割り当てる合成クラス。
`fit`時に`train_y`の列数と`len(surrogates)`が一致しないと`ValueError`になります。
`check_fit(data)`はまずその列数を確認し、次に各子モデルへ対応する1列と`n_features`を渡します。最初の拒否の理由を返し、拒否がなく子のどれかが`None`を返した場合は`None`を返します。
`provides_uncertainty`は、構成する全サロゲートが`True`の場合のみ`True`を返す複合判定になっています。

### 外部ライブラリアダプタ

scikit-learn互換API経由の回帰サロゲートには`Sklearn`という接頭辞が付きます。

| クラス | モデル |
|---|---|
| `sl.surrogate.SklearnGPR` | ガウス過程{cite}`sacks1989dace,rasmussen2006gpml`。`provides_uncertainty=True`を提供 |
| `sl.surrogate.SklearnRFR` | ランダムフォレスト回帰 |
| `sl.surrogate.SklearnSVM` | SVM |
| `sl.surrogate.SklearnNN` | MLP |
| `sl.surrogate.SklearnXGB` | XGBoost（`xgboost` 追加機能） |
| `sl.surrogate.SklearnLGBM` | LightGBM（`lightgbm` 追加機能） |
| `sl.surrogate.Torch` | PyTorchベースのモデル（`torch` 追加機能） |

`sl.surrogate.SklearnGPR`は`return_std=True`でGPカーネルから標準偏差を計算し、`provides_uncertainty=True`を返します。
`kernel`を省略した場合は固定カーネル`ConstantKernel(1.0, "fixed") * RBF(1.0, "fixed")`を使い、学習に使う解が少ないときに、全ての予測が同じ値になるのを防ぎます。学習するには自由な境界を持つ`kernel`を渡し、scikit-learn自身の既定を使うには`kernel=None`を渡します。
`sl.surrogate.Kriging`も事後標準偏差により`provides_uncertainty=True`を提供します。

実行可能性予測向けの分類サロゲートには次のクラスがあります。

| クラス | モデル |
|---|---|
| `sl.surrogate.SklearnClassificationSurrogate` | scikit-learn互換の分類モデル全般 |
| `sl.surrogate.SklearnRFCClassification` | ランダムフォレスト分類 |
| `sl.surrogate.SklearnSVCClassification` | SVM分類 |

これらの分類サロゲートの学習データ抽出方法は[sl.surrogate.training_set.TrainingSet](training_set.md)の`sl.surrogate.training_set.FeasibilityClassification`を参照してください。
ペア比較には、これらの分類サロゲートではなく`sl.surrogate.ComparisonSurrogate`系の専用実装を使い、[sl.surrogate.manager.SurrogateManager](surrogate_manager.md)の`sl.surrogate.manager.Pairwise`および`sl.surrogate.training_set.PairwiseComparison`と組み合わせます。

各追加機能のインストール方法は[インストール](../../getting_started/installation.md)を参照してください。

```{note}
scikit-learn/XGBoost/LightGBM/PyTorch以外のBoTorch/SMTサロゲート用アダプターは、現時点で
`saealib` に実装されていません。`pyproject.toml` に対応する追加機能もありません。pymooにはアダプターがありますが、[Problem](../problem_and_ranking/problem.md)/[sl.crossover.Crossover](../search_algorithms/crossover.md)/[sl.mutation.Mutation](../search_algorithms/mutation.md)/[sl.algorithm.Algorithm](../search_algorithms/algorithm.md)
のレベルであり、`sl.surrogate.Surrogate` としてではありません。pymooはサロゲートモデルを提供しません。
```

## 拡張フック

フィット後の後処理だけを足したい場合、サブクラスを新設せずに`with_post_fit(fn)`で既存の`sl.surrogate.Surrogate`インスタンスへ処理を追加できます。
`with_post_fit`は元のインスタンスを変更せず、`fn`を追加したコピーを返します。

```python
import saealib as sl


def log_fit(train_x, train_y, ctx=None):
    print(f"fit on {len(train_x)} samples")


base = sl.surrogate.RBF(kernel=sl.surrogate.rbf_kernel.Gaussian())
logged = base.with_post_fit(log_fit)
```

`fn`のシグネチャは`fn(train_x, train_y, progress) -> None`で、マネージャーは第3引数に自分の`self.progress`を渡します。
`sl.surrogate.PostFitSurrogate`は別のサロゲートを包み、`check_fit`では内側のモデルの答えを返します。

## 独自Surrogateの実装方法

独自の予測モデルが必要な場合は、`sl.surrogate.Surrogate`を継承して`fit()`/`predict()`を実装します。
回帰なら`sl.surrogate.RegressionSurrogate`、比較なら`sl.surrogate.ComparisonSurrogate`（`predict_proba()`を実装）を継承先に選びます。

`targets`を使う管理部品が学習した状態を保存するとき（`fit_scope.one_fit=True`）、その状態は通常のインスタンス属性で表します。学習後の値を`__slots__`の属性に保持するモデルは、継承元のスロットと子モデルも含めて確認され、クラス名と属性名を示して拒否されます。候補ごとの学習は状態を保存しません。

次の例は、最近傍点の目的関数値をそのまま予測値として返す単純な回帰サロゲートです。

```python
import numpy as np
import saealib as sl


class NearestNeighborSurrogate(sl.surrogate.RegressionSurrogate):
    """A simple surrogate that returns the nearest point's objective value directly as the prediction."""

    def fit(self, train_x, train_y):
        self.train_x = np.asarray(train_x, dtype=float)
        self.train_y = np.asarray(train_y, dtype=float)

    def predict(self, test_x):
        test_x = np.atleast_2d(test_x)
        dists = np.linalg.norm(self.train_x[None, :, :] - test_x[:, None, :], axis=2)
        nearest = dists.argmin(axis=1)
        value = self.train_y[nearest]
        return sl.SurrogatePrediction.objective(value)
```

## 不確実性対応表

不確実性ベースの[sl.acquisition.AcquisitionFunction](acquisition_functions.md)を使うには、`sl.surrogate.Surrogate`が`std`を返す必要があります。

| クラス | `provides_uncertainty` |
|---|---|
| `sl.surrogate.SklearnGPR` / `sl.surrogate.Kriging` | `True` |
| `sl.surrogate.RBF` / `sl.surrogate.Quadratic` / `sl.surrogate.SklearnRFR` / `sl.surrogate.SklearnSVM` / `sl.surrogate.SklearnNN` / `sl.surrogate.SklearnXGB` / `sl.surrogate.SklearnLGBM` / `sl.surrogate.Torch` | `False` |
| `sl.surrogate.PerObjective` | 構成する全サロゲートが`True`の場合のみ`True` |

`Optimizer.validate()`は{term}`予測量 <predicted quantity>`ごとに不確実性の対応を確認します。獲得関数が不確実性を必要とし、対応するサロゲートが不確実性を提供しない場合、エラー診断を報告します。

## 関連コンポーネント

- [sl.surrogate.manager.SurrogateManager](surrogate_manager.md)：`sl.surrogate.Surrogate`のfit/predictを協調させる
- [sl.surrogate.training_set.TrainingSet](training_set.md)：`sl.surrogate.Surrogate`に渡す学習データの抽出方法
- [sl.acquisition.AcquisitionFunction](acquisition_functions.md)：`predict()`の結果をスコアへ変換する
- [サロゲート精度評価と動的切り替え](surrogate_switching.md)：サロゲートの汎化性能の評価
- [インストール](../../getting_started/installation.md)：各追加機能のインストール方法

## 参照

- {py:class}`sl.surrogate.Surrogate`
- {py:class}`sl.surrogate.RegressionSurrogate`
- {py:class}`sl.surrogate.ComparisonSurrogate`
- {py:class}`saealib.SurrogatePrediction`
- {py:class}`saealib.surrogate.RBF`
- {py:class}`saealib.surrogate.Kriging`
- {py:class}`saealib.surrogate.Quadratic`
- {py:class}`sl.surrogate.rbf_kernel.RBFKernel`
- {py:class}`saealib.surrogate.rbf_kernel.Gaussian`
- {py:class}`saealib.surrogate.rbf_kernel.ThinPlateSpline`
- {py:class}`saealib.surrogate.rbf_kernel.Linear`
- {py:class}`saealib.surrogate.rbf_kernel.Cubic`
- {py:class}`saealib.surrogate.rbf_kernel.Multiquadric`
- {py:class}`saealib.surrogate.rbf_kernel.Matern`
- {py:class}`saealib.surrogate.PerObjective`
- {py:class}`saealib.surrogate.SklearnGPR`
- {py:class}`saealib.surrogate.SklearnRFR`
- {py:class}`saealib.surrogate.SklearnSVM`
- {py:class}`saealib.surrogate.SklearnNN`
- {py:class}`saealib.surrogate.SklearnXGB`
- {py:class}`saealib.surrogate.SklearnLGBM`
- {py:class}`saealib.surrogate.Torch`
- {py:class}`sl.surrogate.SklearnClassificationSurrogate`
- {py:class}`saealib.surrogate.SklearnRFCClassification`
- {py:class}`saealib.surrogate.SklearnSVCClassification`
