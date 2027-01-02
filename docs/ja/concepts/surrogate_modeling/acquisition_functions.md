---
primary_layer: layer3
page_type: concept
---

# AcquisitionFunction

サロゲート支援戦略は[sl.surrogate.Surrogate](surrogate.md)の予測を渡し、`sl.acquisition.AcquisitionFunction`で候補をスコア化します。
`sl.acquisition.AcquisitionFunction`は候補、予測、アーカイブ、準備済みデータを受け取り、その判断のカウンターを`self.progress`から読みますが、Surrogateの内部実装や予測を生成したアルゴリズムは知りません。

## AcquisitionFunctionの役割

`sl.acquisition.AcquisitionFunction`が実装するメソッドは`prepare(archive, rng=None)`と`evaluate(candidates_x, prediction, archive, rng=None, *, prepared=...) -> AcquisitionResult`です。
その判断のカウンター（step、評価回数、決定回数、世代）は`self.progress`から読みます。
呼び出し時に渡した`rng`は常に使われます。省略すると、`prepare`と`evaluate`は実行がそのコンポーネントに束縛した生成器を使います。どの実行にも束縛されていない場合、`sl.acquisition.PointwiseAcquisition`は`ConfigurationError`を送出します。
`sl.acquisition.ParEGO`と`sl.acquisition.EHVI`はコンストラクタでも`rng`を受け取ります。これが使われるのは、乱数を引くメソッドを`rng`なしで直接呼んだときだけです。該当するメソッドは、`sl.acquisition.ParEGO`では`compute_reference`、`sl.acquisition.EHVI`では`score`です。実行内でも同じなので、独自のコンポーネントからこれらを直接呼ぶときは`rng`を渡してください。
点ごとの基準には、便利な基底クラス`sl.acquisition.PointwiseAcquisition`がこの処理を2つのメソッドに分けます。

**`compute_reference(archive, rng=None) -> Any`**：`sl.acquisition.PointwiseAcquisition`で、スコアリングに使う参照値（現在の最良値など）をアーカイブから計算します。
参照値を使わない獲得関数は`None`を返してよいです。
目的値から参照値を求める組み込み獲得関数は、境界内にあり目的値がすべて有限の行だけを使います。そのような行が残らない場合は、境界内に有限の目的値を持つ行がないと示す`ValidationError`を送出します。無限大の予測は目的値の採点では利用できない値のままです。
`sl.acquisition.ExpectedImprovement`、`sl.acquisition.EHVI`、`sl.acquisition.ParEGO`、`sl.acquisition.SMSEGO`、`sl.acquisition.BatchExpectedImprovement`の自動の参照値は、境界内にあり、目的値がすべて有限で、問題の制約定義のもとで厳密に実行可能な行だけから取ります。実行可能性は制約定義とアーカイブの`g`だけで決め、比較器の探索時の`eps_cv`や集約値`cv`では決めません。問題が未束縛でアーカイブに制約列`g`がある場合、または制約付きの問題が束縛されているがアーカイブに`g`がない場合は判定できないため、呼び出しは拒否せずに境界内の有限な全行を使い、実行不可能な行を使った可能性があることと、獲得関数をコンポーネントの属性として保持するか`with standalone(acquisition, problem=problem):`で問題を束縛する方法、または`g`を持つアーカイブを使う方法を`RuntimeWarning`で通知します。コンポーネントの属性として保持した獲得関数はそのコンポーネントとともに束縛され、警告を出さずに実行可能な行を使います。`evaluate`の中で都度作成した獲得関数は未束縛なので、境界内の有限な全行を使い、同じ警告を出します。実行可能な行がない場合、これらの獲得関数は有限な予測に1、非有限な予測に0を付けます。そのため実行可能確率との積を取ると確率だけが残ります。`sl.acquisition.EHVI`と`sl.acquisition.SMSEGO`の自動のハイパーボリューム参照点は境界内の有限な全行から決め、Pareto frontだけを実行可能な行から取ります。`sl.acquisition.ExpectedImprovement`の固定`reference=`は実行可能な行がない場合も含め常に優先され、警告を出しません。利用者が渡した`reference_point`はそのまま使います。`rank_weighted_combine`では同点に同じ順位を与えるので、候補の並び順が合成点数に混ざりません。

**`score(prediction, reference, rng=None) -> np.ndarray`**：`sl.acquisition.PointwiseAcquisition`で、`SurrogatePrediction`と参照値からスコアを計算します。
saealib全体の規約どおり、スコアは高いほど良いです。

`compute_reference()`はカウンターを引数で受け取りません。コンポーネントは`self.progress`から読みます。`sl.acquisition.LowerConfidenceBound`は省略可能な`beta_schedule`を`self.progress.decision_count`から決めるため、`prepare(archive, rng=None)`を直接オーバーライドします。その戻り値は`reference`として`score()`にそのまま渡されます。

`evaluate()`か`score()`を定義するクラスは、クラス属性を2つ宣言します。宣言がなければ、クラスを定義した時点で`ConfigurationError`になり、選べる行がメッセージに表示されます。どちらのメソッドも上書きしないサブクラスは、値を継承します。

- `accepts`：採点で読める予測の種類のタプルです。`"objective"`は目的値、`"score"`は大きいほど良いラベルや順位、`"constraint"`は制約値です。予測を読まない場合は`()`にします。複数{term}`予測量 <predicted quantity>`を読む場合は予測量名ごとに種類を対応付けたマッピングにします。予測の種類は[sl.surrogate.training_set.TrainingSet](training_set.md)の`target_kind`で決まります。
- `requires_uncertainty`：採点に`SurrogatePrediction.std`が必要かどうかです。

読めない種類の予測が届く構成と、必要な不確実性が届かない構成は、`create_runtime()`と実行中の変更で拒否されます。`sl.acquisition.Composite`は、2つの値を中の獲得関数から求めます。`evaluate()`を上書きしたサブクラスでは宣言が必要で、その予測量と各部品の両方で検査されます。

省略できる`quantities`は、獲得関数が読む予測量の名前のtupleで、既定は`("objective",)`です。サロゲートマネージャーがその予測量を返さないと分かっている獲得関数は拒否されます。予測量の名前と中身は変わりません。ほかの予測量は名前で読めるままです。組み込みの`evaluate()`はどこから呼ばれても宣言予測量を読みます。利用者独自の`evaluate()`は、渡された予測が指す予測量を読みます。`score()`の直接呼び出しもその予測量を読みます。`sl.acquisition.Composite`の中の各部品は、担当する予測量を`"objective"`という名前で受け取ります。別の予測量を宣言した部品は拒否されます。

`score()`の中で`SurrogatePrediction(...)`、`dataclasses.replace(...)`、`select_quantity()`から作った予測は新しい予測です。その`value`は新しい予測の`"objective"`を読みます。作った予測量の中身が採点中の予測と種類が違う場合は、その予測量に`kind=`を指定します。

```python
import numpy as np
import saealib as sl

class ValueMean(sl.acquisition.MeanPrediction):
    quantities = ("value",)
    accepts = ("objective", "score")

prediction = sl.surrogate.SurrogatePrediction({
    "objective": sl.surrogate.PredictedQuantity(np.array([[10.0], [20.0]])),
    "value": sl.surrogate.PredictedQuantity(np.array([[2.0], [1.0]])),
})
scores = ValueMean().evaluate(
    np.zeros((2, 1)), prediction, None, rng=np.random.default_rng(0)
).scores
print(scores)  # [-2. -1.]
```

`direction_sensitive: bool`（既定`True`）は、スコアが目的の方向に従うかどうかを示します。
実行可能性確率のように目的の方向という概念を持たない獲得関数は、`direction_sensitive = False`にします。この場合、渡された`direction`の長さは検査しません。

## 組み込みAcquisitionFunction

| クラス | 特徴 | `accepts` | `requires_uncertainty` |
|---|---|---|---|
| `sl.acquisition.MeanPrediction` | 予測平均のみを使う、最も単純な獲得関数 | objective, score | `False` |
| `sl.acquisition.ExpectedImprovement` | 期待改善量（EI）{cite}`jones1998ego` | objective | `True` |
| `sl.acquisition.BatchExpectedImprovement` | バッチの多様性を考慮したqEI風選択用の同時EI | objective | `True` |
| `sl.acquisition.LowerConfidenceBound` | 信頼下限（LCB）{cite}`srinivas2012gpucb` | objective, score | `True` |
| `sl.acquisition.MaxUncertainty` | 予測の不確実性が大きいほど良い（探索寄り） | 3種類すべて | `True` |
| `sl.acquisition.EHVI` | 期待ハイパーボリューム改善量{cite}`emmerich2006ehvi,hupkens2015ehvi,daulton2020ehvi`。多目的向け | objective | `True` |
| `sl.acquisition.SMSEGO` | SMS-EMOA風のハイパーボリューム指標（SMS-EGO、Ponweiser et al., 2008）。多目的向け | objective | `True` |
| `sl.acquisition.ParEGO` | ランダムスカラー化によるParEGO{cite}`knowles2006parego,chugh2020scalarizing`。多目的向け | objective | `True` |
| `sl.acquisition.ProbabilityOfFeasibility` | 単一制約の実行可能性確率{cite}`schonlau1997pof,gelbart2014pof` | objective, constraint | `True` |
| `sl.acquisition.ProductOfFeasibility` | 複数制約の実行可能性確率の積{cite}`gelbart2014pof` | objective, constraint | `True` |
| `sl.acquisition.Novelty` | アーカイブの最近傍点までの平均距離 | — | `False` |
| `sl.acquisition.InverseDensity` | アーカイブ近傍密度の逆数 | — | `False` |
| `sl.acquisition.MaximinDistance` | 候補とアーカイブの多様性基準 | — | `False` |

表の不確実性ベースの獲得関数は`requires_uncertainty=True`です。
アーカイブベースの獲得関数（`sl.acquisition.Novelty`、`sl.acquisition.InverseDensity`、`sl.acquisition.MaximinDistance`）は予測の不確実性を必要としません。
不確実性ベースの獲得関数を使うには、組み合わせる`sl.surrogate.Surrogate`が`std`を返す（`provides_uncertainty=True`）必要があります。
バッチ獲得関数には、候補の共分散など明示的な同時事後分布の表現も必要です。
この契約の決定論的な実装例はサンプルを参照してください。組み込みSurrogateでは`sl.surrogate.SklearnGPR`と`sl.surrogate.Kriging`がこれを満たします。`sl.acquisition.BatchExpectedImprovement`で候補間の相関を使うには、単目的の`sl.surrogate.Kriging(joint_covariance=True)`が必要です。既定の`joint_covariance=False`では`covariance`が`None`になり、候補は独立として扱われます。詳細は[sl.surrogate.Surrogate](surrogate.md)の不確実性対応表を参照してください。

`sl.acquisition.MaxUncertainty`/`sl.acquisition.ProbabilityOfFeasibility`/`sl.acquisition.ProductOfFeasibility`は`direction_sensitive = False`です。
不確実性の大きさや実行可能性確率は、目的の最大化と最小化という方向の概念を持たないためです。

`sl.acquisition.ProbabilityOfFeasibility`/`sl.acquisition.ProductOfFeasibility`は、制約値`g`を予測する回帰サロゲートと組み合わせて使います。分類サロゲートとは組み合わせません。`sl.surrogate.training_set.FeasibilityClassification`のラベルは実行可能な行を1とするため、小さいほど良い`g`とは向きが逆です。両部品はラベルや順位の予測（`"score"`）を拒否します。学習した実行可能性のラベルで行を順位付ける場合は、分類モデルと`sl.acquisition.MeanPrediction`を使ってください。
制約付き問題に束縛されているときは、予測列ごとに対応する制約の`feasible_intervals()`を使います。不等式`g(x) <= threshold`は`Phi((threshold - mu) / sigma)`、等式`|h(x)| <= tolerance`は区間`[-tolerance, tolerance]`に入る確率、複数の区間ならその和で、列の順は制約の順に従います。束縛された問題がない場合や、その問題に制約がない場合、境界は0のままです。
目的値の予測は制約のない問題では受け入れます。制約のある問題では、予測した目的値自体が制約されることを示す`constraint_idx`または`constraint_indices`を渡さない限り拒否します。
`violation_from_value()`をオーバーライドする制約クラスは、`sl.acquisition.ProbabilityOfFeasibility`、`sl.acquisition.ProductOfFeasibility`、`sl.repair.Gradient`で使う場合に`feasible_intervals()`も定義する必要があります。詳しくは[制約と違反の集約](../problem_and_ranking/constraints.md)を参照してください。
予測列が束縛された制約と一対一に対応しない場合は`sl.acquisition.ProbabilityOfFeasibility(obj_idx=..., constraint_idx=...)`または`sl.acquisition.ProductOfFeasibility(constraint_indices=...)`を使います。`constraint_idx`を省略した`sl.acquisition.ProbabilityOfFeasibility`は、制約ごとに1列の予測か、すべての制約の実行可能区間が同じ場合のちょうど1列の予測だけを受け入れ、それ以外の列数はしきい値がすべて0のときも含めて拒否します。任意の列を読むには`constraint_idx`と`obj_idx`の両方を渡します。複数の制約を1列にまとめた場合、そのうちの1つの制約を学習し忘れていても気づけません。`sl.acquisition.ProductOfFeasibility`は複数制約への1列を拒否し、`sl.acquisition.ProbabilityOfFeasibility`を案内します。`constraint_idx`を渡し、かつ予測が2列以上あるときは、`sl.acquisition.ProbabilityOfFeasibility`に`obj_idx`も明示する必要があります。明示した`0`は指定として扱い、`obj_idx`を省略した場合は他の箇所でも列0を意味します。保存したpresetは、省略した`obj_idx`と明示した`0`を区別したまま復元します。
[sl.surrogate.training_set.TrainingSet](training_set.md)の`sl.surrogate.training_set.ConstraintObjective`で学習データを抽出し、目的側の獲得関数（EIなど）と`sl.acquisition.Composite`の`product_combine`で組み合わせるのが典型的な使い方です。

```python
import numpy as np
import saealib as sl

problem = sl.Problem(
    lambda x: np.sum(x**2),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-5.0, -5.0],
    ub=[5.0, 5.0],
    constraints=[
        sl.InequalityConstraint(lambda x: x[0] - 1.0),
        sl.InequalityConstraint(lambda x: x[1] - 1.0),
    ],
)
gp_surrogate = sl.surrogate.SklearnGPR()
gp_g1 = sl.surrogate.SklearnGPR()
gp_g2 = sl.surrogate.SklearnGPR()
ei_manager = sl.surrogate.manager.Global(gp_surrogate, sl.surrogate.training_set.ArchiveObjective())
pof_manager = sl.surrogate.manager.Global(
    sl.surrogate.PerObjective([gp_g1, gp_g2]),
    sl.surrogate.training_set.ConstraintObjective(),
)
optimizer = sl.Optimizer(
    problem,
    surrogate=sl.surrogate.manager.Composite(
        {"objective": ei_manager, "feasibility": pof_manager}
    ),
    acquisition=sl.acquisition.Composite(
        {"objective": sl.acquisition.ExpectedImprovement(), "feasibility": sl.acquisition.ProductOfFeasibility()},
        sl.surrogate.manager.product_combine,
    ),
    termination=sl.max_fe(10),
)
```

## weightsとdirectionの意味

`weights`は各目的の重要度を表し、`direction`は目的を最大化するか（`+1`）最小化するか（`-1`）を表します。
`sl.acquisition.MeanPrediction`と`sl.acquisition.CORSDistance`は、方向 × 重み × 予測平均を全目的について合計します。
2目的とも最小化する問題で`sl.acquisition.MeanPrediction(weights=[2.0, 1.0])`を使うと、予測が`(1, 4)`の候補のスコアは`-6`、`(3, 1)`の候補は`-7`となり、前者を優先します。重みがなければ後者を優先します。
`sl.acquisition.MaxUncertainty`は、重み × 標準偏差を合計し、方向は使いません。

重みは、有限で負でない値を目的ごとに1つ渡します。制約値の予測量を読む`sl.acquisition.MaxUncertainty`には、制約ごとに1つ渡します。
重み`0`の目的は、予測が`nan`や無限大でも合計から除かれます。少なくとも1つは正の値にします。
それ以外の値は`ValidationError`になります。重みの数が違う場合は、`create_runtime()`または変更の適用時に拒否されます。独自のサロゲートマネージャーや、制約値を返す独自の学習データの集合では、最初の採点で予測の列数と比べ、`ValidationError`を送出します。
予測値がラベルまたは順位の場合、列は目的に対応しないため、重みは使いません。

実行の中の方向は`Problem.direction`だけが決めます。獲得関数のコンストラクタは`direction`を取りません。`self.direction`は読めますが、代入はできません。
自分で作って直接呼び出す獲得関数にはProblemがないため、`self.direction`は`None`になり、全目的を最小化します。実行が使ったコピーは、実行が終わった後もそのProblemの方向を保ちます。直接の呼び出しで最大化する場合や、別の方向で採点する場合は、`prepare()`と`evaluate()`に`direction`を渡します。目的ごとに`+1`または`-1`を渡し、効果はその呼び出しに限られます。ラベルの採点でも、渡した値に従います。独自の`evaluate`、`score`、`compute_reference`が`direction`を宣言する必要はありません。静的型検査に指摘される場合は、`prepare`と`evaluate`に`direction=None`を宣言します。`sl.acquisition.Composite`は、受け取った値を各獲得関数に渡します。ほかの獲得関数を内部に持つ独自の獲得関数は、`direction=self.direction`を渡します。

予測値がラベルまたは順位の場合（[sl.surrogate.training_set.TrainingSet](training_set.md)を参照）、戦略が候補を採点する間の`self.direction`は全列で`+1`です。ラベルはどの問題でも大きいほど良いためです。`self.direction`に従う獲得関数は、組み込みでも独自でも、ラベルのために変更する必要はありません。

これは、獲得関数を呼び出したスレッドで`score()`または`evaluate()`を実行している間だけ成り立ちます。ほかのスレッドに処理を渡すコードでは、先に`self.direction`を読み、その値を渡します。ほかのスレッドの中で読むと問題の方向になり、呼び出しに渡された`direction`は見えません。

```python
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import saealib as sl


class ThreadedMean(sl.acquisition.PointwiseAcquisition):
    """候補をいくつかに分け、複数のスレッドで採点する。"""

    accepts = ("objective", "score")
    requires_uncertainty = False

    def compute_reference(self, archive, rng=None):
        return None

    def score(self, prediction, reference=None, rng=None):
        direction = self.direction
        blocks = np.array_split(prediction.value, 4)
        with ThreadPoolExecutor() as pool:
            return np.concatenate(list(pool.map(lambda block: block @ direction, blocks)))
```

## 独自AcquisitionFunctionの実装方法

独自の点ごとのスコアリング方式が必要な場合は、`sl.acquisition.PointwiseAcquisition`を継承して`compute_reference()`/`score()`を実装します。
アーカイブには境界の外の行が含まれることがあります。最良値は、`in_bounds`列が`True`の行だけから求めてください。
次の例は、予測平均が閾値を下回る候補ほど高いスコアを与える単純な獲得関数です。

```python
import saealib as sl


class ThresholdAcquisition(sl.acquisition.PointwiseAcquisition):
    """Gives a higher score to candidates whose predictive mean falls further below a threshold (assumes minimization)."""

    accepts = ("objective",)
    requires_uncertainty = False

    def __init__(self, threshold: float = 0.0):
        self.threshold = threshold

    def compute_reference(self, archive, rng=None):
        return None

    def score(self, prediction, reference=None, rng=None):
        m = prediction.value[:, 0]
        return self.threshold - m
```

`Optimizer(problem, acquisition=ThresholdAcquisition())`に渡すか、`ReplaceComponent`でacquisitionの子を置き換えて組み込みます。

```{note}
`Optimizer.validate()`は予測量ごとに不確実性の対応を確認します。獲得関数が不確実性を必要とし、対応するサロゲートが不確実性を提供しない場合、ERROR診断を報告します。
```

## 関連コンポーネント

- [sl.surrogate.Surrogate](surrogate.md)：`SurrogatePrediction`の提供元。不確実性対応表もこちらを参照する
- [sl.surrogate.manager.SurrogateManager](surrogate_manager.md)：`sl.acquisition.AcquisitionFunction`へ予測を提供する
- [sl.surrogate.training_set.TrainingSet](training_set.md)：`sl.acquisition.ProbabilityOfFeasibility`/`sl.acquisition.ProductOfFeasibility`と組み合わせる制約用データ抽出
- [sl.strategy.OptimizationStrategy](../execution_and_evaluation/strategies.md)：acquisitionを戦略のスコアリング{term}`フロー <flow>`に配置します

## 参照

- {py:class}`sl.acquisition.AcquisitionFunction`
- {py:class}`sl.acquisition.PointwiseAcquisition`
- {py:class}`sl.acquisition.MeanPrediction`
- {py:class}`sl.acquisition.ExpectedImprovement`
- {py:class}`sl.acquisition.BatchExpectedImprovement`
- {py:class}`sl.acquisition.LowerConfidenceBound`
- {py:class}`sl.acquisition.MaxUncertainty`
- {py:class}`saealib.acquisition.EHVI`
- {py:class}`saealib.acquisition.SMSEGO`
- {py:class}`saealib.acquisition.ParEGO`
- {py:class}`sl.acquisition.ProbabilityOfFeasibility`
- {py:class}`sl.acquisition.ProductOfFeasibility`
- {py:func}`saealib.gp_ucb_beta_schedule`
