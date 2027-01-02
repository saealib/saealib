---
primary_layer: layer2
related_layers: []
page_type: concept
---

# ES（進化戦略）

進化戦略は、親の組を組み替えてガウス変異を加え、刻み幅で変異の大きさを決め、生き残りを選択する探索アルゴリズムです。
`sl.algorithm.ES`は一般的な変種を差し替え可能な部品から組み立て、`sl.algorithm.CMAES`は重み付き組み換え・累積刻み幅適応・共分散適応を加えた特化です。

## 概要

{term}`evolution strategy`は`mu`個の親行を保持し、1世代ごとに`lam`個の子を生成します。
各子は`rho`行の親の組から組み替えた出発点に、{term}`step size`で大きさを決めたガウス乱数を加えて作ります。
共分散部品がある場合はガウス乱数を変換してから加え、生存選択で次の世代に残す`mu`行を選びます。

この系統は7つの構成を含みます。1/5成功則を使う`(1+1)` ES、カンマ選択の`(mu, lambda)` ES、プラス選択の`(mu + lambda)` ES、複数親の組み換えを使う`(mu/rho, lambda)` ES、CSA-ES、sep-CMA-ES、CMA-ESです。
組み換え、対数正規自己適応、1/5則はBeyerとSchwefelの解説に従います{cite}`beyer2002essurvey`。
CMA-ESはHansenとOstermeierの累積刻み幅適応と共分散適応{cite}`hansen2001cmaes`、およびHansenのチュートリアルの定式化{cite}`hansen2016cmaes`を使います。
`sl.algorithm.ES`と`sl.algorithm.CMAES`は単一目的だけを最適化し、多目的問題は実行前に拒否されます。

## 擬似コード

```{prf:algorithm} ES
:label: alg-es

**Inputs** 目的関数、親の数 $\mu$、子の数 $\lambda$、組み換えに使う親の数 $\rho$、初期刻み幅
**Output** 最終世代の個体群

1. 初期化の部品で親行を作って評価する。`step_size`列は無いかNaNのことがあり、最初の世代で`initial_step`または範囲幅の平均の$0.3$倍から埋める。実行には評価済みの親行が$\rho$個以上必要で、親をすべて使う想定なら$\mu$行以上を用意する
2. $\lambda$個の子を生成する。子ごとに$\rho$個の親の組を選んで座標と刻み幅を組み替え、子の刻み幅を提案し、共分散部品で変換したガウス変異を加える
3. 設定した評価戦略で子を評価する
4. 親を先、子を後に並べて選択プールを作る。カンマ選択は子だけ、プラス選択はまとめたプール全体を順位付けする
5. 有効な比較器で$\mu$個の生存個体を選び、行のIDと刻み幅の列を保つ
6. 選ばれたステップまたは成功率から刻み幅部品を更新し、選ばれた正規化ステップから共分散部品を更新する。全体の刻み幅を生存行に書き戻す
7. 終了条件に達するまで2から繰り返す
```

## フローチャート

```{mermaid}
flowchart TD
    INIT["初期化<br/>親行をサンプルして評価する。刻み幅は初回のaskで<br/>無ければ解決する<br/>(L1)"] --> GEN
    subgraph GEN["1世代 (Runtime.step)"]
        direction TB
        ASK["ES.ask()<br/>親を順位付けし、rho個の親の組を作り、<br/>組み換えてガウス乱数の子をサンプルする<br/>(L2)"] --> EVAL["評価<br/>直接評価またはサロゲート支援の戦略<br/>(L3)"]
        EVAL --> TELL["ES.tell()<br/>プールを作り、mu個の生存個体を選ぶ<br/>(L4-L5)"]
        TELL --> ADAPT["step_size.learn()とcovariance.learn()<br/>適応状態を更新する<br/>(L6)"]
    end
    GEN --> TERM{"終了条件に<br/>達したか?"}
    TERM -- "まだ (L7)" --> GEN
    TERM -- "到達" --> RESULT(["最終世代の個体群"])
```

## saealibでの構成

| 役割 | saealibでの実装 | 対応ステップ |
|---|---|---|
| 探索アルゴリズム本体 | 一般の系統は`sl.algorithm.ES`、CMA-ESの特化は`sl.algorithm.CMAES` | L2、L4〜6 |
| 組み換え | `sl.algorithm.es.IntermediateRecombination`、`sl.algorithm.es.WeightedRecombination`、`sl.algorithm.es.DominantRecombination` | L2 |
| 刻み幅 | `sl.algorithm.es.SelfAdaptationStepSize`、`sl.algorithm.es.OneFifthStepSize`、`sl.algorithm.es.CSAStepSize` | L2、L6 |
| 共分散部品 | 等方サンプリングなら`None`、それ以外は`sl.algorithm.es.DiagonalCovariance`または`sl.algorithm.es.FullCovariance` | L2、L6 |
| 生存選択 | カンマ選択は`sl.survivor_selection.OffspringTruncation`、プラス選択は`sl.survivor_selection.Truncation` | L4〜5 |
| 評価戦略 | すべての子を真に評価する`sl.strategy.Direct`、または`tell()`に行を届けるサロゲート支援の戦略。`sl.strategy.SteadyState`は並行askを要求するため使えない | L3 |
| 比較器 | 有効な比較器が親・子・生存個体を順位付けする。制約と最大化はその規則に従う | L5〜6 |

次の例は7つの変種をすべて、固定シードと小さな評価予算で実行します。
`sl.strategy.Direct`を使うため、生成したすべての子を真の目的関数で評価します。

```python
import numpy as np
import saealib as sl

problem = sl.Problem(
    lambda x: float(np.sum((np.asarray(x) - 0.4) ** 2)),
    dim=3,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-2.0] * 3,
    ub=[2.0] * 3,
)

results = {}


def run_variant(label, algorithm, max_fe=120):
    optimizer = sl.Optimizer(
        problem,
        strategy=sl.strategy.Direct(algorithm=algorithm),
        initializer=sl.initializer.LHS(10, 6),
        termination=sl.max_fe(max_fe),
    )
    with optimizer.create_runtime(seed=11) as runtime:
        runtime.run()
        result = runtime.result()
        placed = runtime.optimizer.strategy.algorithm
    results[label] = result
    extra = ""
    if isinstance(placed, sl.algorithm.CMAES):
        extra = (
            f" lam={placed.lam} mu={placed.mu}"
            f" covariance={type(placed.covariance).__name__}"
        )
    print(
        f"{label:20s} fe={result.fe:3d} "
        f"f={float(np.ravel(result.f)[0]):.6f}{extra}"
    )


run_variant(
    "(1+1) one-fifth",
    sl.algorithm.ES(
        1,
        1,
        survivor_selection=sl.survivor_selection.Truncation(),
        step_size=sl.algorithm.es.OneFifthStepSize(),
    ),
    80,
)
run_variant(
    "(3,9) comma",
    sl.algorithm.ES(
        3,
        9,
        survivor_selection=sl.survivor_selection.OffspringTruncation(),
        recombination=sl.algorithm.es.IntermediateRecombination(),
        step_size=sl.algorithm.es.SelfAdaptationStepSize(),
    ),
)
run_variant(
    "(3+9) plus",
    sl.algorithm.ES(
        3,
        9,
        survivor_selection=sl.survivor_selection.Truncation(),
        recombination=sl.algorithm.es.DominantRecombination(),
        step_size=sl.algorithm.es.SelfAdaptationStepSize(),
    ),
)
run_variant(
    "(4/2,10)",
    sl.algorithm.ES(
        4,
        10,
        rho=2,
        recombination=sl.algorithm.es.IntermediateRecombination(),
    ),
)
run_variant(
    "(4/4,10) CSA",
    sl.algorithm.ES(
        4,
        10,
        rho=4,
        recombination=sl.algorithm.es.WeightedRecombination(),
        step_size=sl.algorithm.es.CSAStepSize(),
    ),
)
run_variant(
    "sep-CMA-ES",
    sl.algorithm.CMAES(
        lam=10,
        covariance=sl.algorithm.es.DiagonalCovariance(),
    ),
)
run_variant(
    "CMA-ES",
    sl.algorithm.CMAES(
        covariance=sl.algorithm.es.FullCovariance(),
    ),
)
```

## 原法との差分

- **乱数と親個体群**：saealib版は評価済みの親個体群に対するask/tell部品として実装しており、初期中心は親行から作ります。単一の`x0`ベクトルを明示する形ではありません。`initial_step`の既定値は範囲幅の平均の`0.3`倍ですが、pycmaでは初期標準偏差を明示して設定します。
- **変数の尺度**：`initial_step`の既定値は範囲幅の平均から作る1つのスカラーで、初期共分散は単位行列です。Hansenのチュートリアルは、変数ごとに範囲幅が違う場合に初期共分散の対角成分へ反映できること、何桁も異なる場合は変数の尺度を揃えることを述べています。範囲が桁違いに異なるときは、スカラーの既定値に頼らず、変数の尺度を揃えるか変換するか、適切な`initial_step`と共分散適応を与えてください。
- **範囲と変数型**：`sl.algorithm.ES`と`sl.algorithm.CMAES`は共分散空間での範囲変換を行いません。候補はask出口で`Optimizer`が修復・射影し、整数変数はそこで丸められ、カテゴリ問題は拒否されます。そのため、pycmaの既定の`BoundTransform`とsaealibの射影経路は異なります。ESやCMA-ESでは、境界や角の近くで`sl.repair.BoundReinit`を使わないでください。範囲外の点を無作為に置き直すことで大きな移動が生じ、学習した刻み幅が膨らみます。切り詰めや`sl.repair.BoundReflect`では起きません。
- **共分散適応**：共分散更新はパッシブ更新で、active CMAの負の重みは実装していません。pycmaは既定でactive共分散適応を有効にするため、パッシブ更新に合わせるときは無効にする必要があります。`CSAStepSize`と組むときは、`DiagonalCovariance`と`FullCovariance`の両方でHansenの`h_sigma`ゲートを共分散経路の更新に適用し、共分散の減衰に`delta(h_sigma) = (1 - h_sigma) c_c (2 - c_c)`の補償を加えます。他の刻み幅部品には累積進化経路がないため、ゲートは開いたままです。再開、IPOP/BIPOP、`(1+1)`-CMA-ES、MO-CMA-ES、FEPはこの系統に含みません。
- **累積刻み幅の定数**：`sl.algorithm.es.CSAStepSize`はHansenのチュートリアルの式に従います。`c = (mu_eff + 2) / (dim + mu_eff + 5)`、減衰`1 + 2 * max(0, sqrt((mu_eff - 1) / (dim + 1)) - 1) + c`、期待ノルムの近似`sqrt(dim) * (1 - 1 / (4 * dim) + 1 / (21 * dim**2))`です。pycma 4.4.4は`cs`の分母とガンマ関数による厳密なノルムが異なるため、平均と共分散経路が一致しても1ステップの刻み幅が少し異なることがあります。
- **分離可能な対角共分散**：`sl.algorithm.es.DiagonalCovariance`は、`FullCovariance`と同じCMA-ESの経路・ランク1・ランクμ更新を対角に制限して適用します。学習率はfull CMA-ESと同じであり、次元に応じて学習率を調整する専用のsep-CMA-ESより高次元で遅くなる場合があります。pycma 4.4.4の`CMA_diagonal=True`が使う別の定数や対角スケールの表現は使わず、独自に調整されたsep-CMA-ESの定数と厳密に一致するとは主張しません。`root()`と`inverse()`は密な対角行列を返すため、サンプリング変換は密なままです。対角専用の高速経路はこの実装に含みません。
- **重み**：`sl.algorithm.CMAES`は既定の`WeightedRecombination`に正規化したHansenの順位重み`log((lam + 1) / 2) - log(i)`を使います。単独の`sl.algorithm.es.WeightedRecombination`の既定値は親数に基づく`log(count + 0.5) - log(i)`のままで、`weights=`を明示すると常にそちらを優先します。
- **評価と選択**：世代は設定した戦略で評価し、有効な比較器で順位付けするため、制約付き問題と最大化問題はES専用の比較規則ではなく、saealibの通常の比較器の意味に従います。フィードバック行は真の評価、予測、`feedback.ComparatorWorstFallback()`による補完のいずれでもよく、そのすべてが`tell()`の要求する`min(mu, lam)`行に数えられます。選ばれた予測行や補完行は評価行と同じように順位付けと適応に参加し、アーカイブには`objective_source`が残ります。プラス選択で`lam < mu`のときは親行も選択プールで競うため、最小行数は`lam`です。
- **部品ごとの適応状態**：刻み幅部品と共分散部品は、`start()`が実行されると自分が開始済みであることを記録します。組み込みの部品、自作のサブクラス、`Transition`の中で初期化した部品のすべてに当てはまり、次の`ask()`が`start()`を再度呼んで移した状態を上書きすることはなく、自作のサブクラスが`is_started`を上書きする必要もありません。そのため、複製やpickleでも学習済みの`sigma`、進化経路、共分散が保持されます。`Transition`なしで`covariance`を差し替えると、新しい共分散部品は単位行列から始まり、学習済みの全体の`sigma`はそのまま残ります。`Transition`なしで`step_size`を差し替えると、集団の行にある現在の全体の刻み幅を使い、なければ`initial_step`から受信側を開始します。`ES`または`CMAES`のアルゴリズムごとを、明示した`initial_step`を持つものに差し替えると、その値は`CMAES`と、刻み幅を部品自身が保持する刻み幅部品（`CSAStepSize`、`OneFifthStepSize`）に適用され、前の集団の行は使いません。`SelfAdaptationStepSize`は集団の行に保存された刻み幅から続け、`initial_step`を使いません。`initial_step`が`None`の場合は、現在の集団の行があればそこから続け、なければ範囲幅の平均の`0.3`倍を使います。実行中に`initial_step`を変更しても、学習中の刻み幅は変わりません。`Transition`で自作の刻み幅や共分散の状態を移すときは、受信側の部品で`start()`を呼んで開始済みとして記録してください。`start()`を呼ばずに状態の属性だけを代入すると、部品は未開始のままで、次の`ask()`がその状態を上書きします。独自の状態や既定以外の内部状態を移すときは`Transition`を使ってください。
- **外からの集団変更**：`ES`と`CMAES`は何もしない`on_population_change(population, removed, added)`を実装します。行の注入や移住では学習済みの刻み幅・経路・共分散をそのまま保持し、変更後の集団から適応状態を作り直しません。`step_size`列のない注入行は次のaskで`initial_step`を使います。

## パラメータと変種

### 組み込みの変種

| 変種 | 構成 | 補足 |
|---|---|---|
| `(1+1)` 1/5則 | `ES(1, 1, survivor_selection=Truncation(), step_size=OneFifthStepSize())` | 既定のカンマ選択は`mu >= lam`を拒否するためプラス選択が必要。成功の集計期間は`dim`世代、係数`0.85`、目標成功率`1/5` |
| `(mu, lambda)` カンマ | `ES(mu=3, lam=9)` | 既定は`OffspringTruncation`、`IntermediateRecombination`、`SelfAdaptationStepSize(per_variable=False)` |
| `(mu + lambda)` プラス | `ES(mu=3, lam=9, survivor_selection=Truncation(), recombination=DominantRecombination())` | 親と子をまとめて順位付けする |
| `(mu/rho, lambda)` | `ES(mu=4, lam=10, rho=2, recombination=IntermediateRecombination())` | 子ごとに`rho`個の異なる親行を組み替える |
| CSA-ES | `ES(mu=4, lam=10, rho=4, recombination=WeightedRecombination(), step_size=CSAStepSize())` | 累積刻み幅適応は`rho == mu`が必要 |
| sep-CMA-ES | `CMAES(lam=10, covariance=DiagonalCovariance())` | `CMAES`の特化で対角共分散を適応する |
| CMA-ES | `CMAES(covariance=FullCovariance())`または`CMAES()` | CMA-ESの既定で全共分散を適応する |

### ESとCMA-ESの既定値

`sl.algorithm.ES(mu, lam, rho=1, *, survivor_selection=None, recombination=None, step_size=None, covariance=None, initial_step=None)`は正の整数`mu`、`lam`、`rho`を受け取ります。
省略時は`survivor_selection`が`OffspringTruncation()`、`recombination`が`IntermediateRecombination()`、`step_size`が`SelfAdaptationStepSize()`、`covariance`が`None`で、等方サンプリングを使います。
`initial_step`は正の有限数で、省略時は決定変数ごとの`ub - lb`の平均の`0.3`倍です。
`mu`と`lam`は実行中パラメータです。変更時は構築時と同じ組み合わせの規則を検査し、`rho == mu`の間は`mu`の変更を拒否します。有効な変更では新しい有効親数から刻み幅部品と共分散部品の定数を更新し、学習済みの刻み幅・経路・共分散は保持します。適用できないパラメータ値や部品の差し替えは原子的に拒否され、公開中の設定と状態はそのまま使えます。

`sl.algorithm.CMAES(lam=None, *, mu=None, survivor_selection=None, recombination=None, step_size=None, covariance=None, initial_step=None)`は`ES`の薄い特化です。
`lam`を省略すると、最初のaskまたはtellで問題の次元から`lam = 4 + floor(3 * ln(dim))`、`mu = floor(lam / 2)`、`rho = mu`を導きます。
雛形は`lam=None`を保ち、そのまま保存します。実行中の写しは解決した整数を保持します。`mu`を明示するには`lam`が必要です。`rho`は常に`mu`で、構築時の引数としては受け付けません。
`lam`を明示する場合、`mu`を省略すると`floor(lam / 2)`になり（`mu`を省略するときは`lam`が2以上必要）、`rho`は常に`mu`です。
既定の部品は`WeightedRecombination()`、`CSAStepSize()`、`OffspringTruncation()`、`FullCovariance()`です。
`CMAES`は共分散部品を必要とし、常に`rho == mu`なので、`mu`は実行中に変更できず、実行前に`lam`または`mu`で設定します。`lam`は`2 * mu`以上の間は変更でき、選ばれるパッシブ重みがすべて厳密に正になります。有効なサイズや組み換え重みの変更では新しい有効親数から刻み幅と共分散の定数を更新し、学習済みの刻み幅・経路・共分散は保持します。構築時の設定と実行中のサイズ・部品の変更は、レジストリのspecとプリセットを往復しても保持されます。

### 組み換え・刻み幅・共分散の部品

- `IntermediateRecombination()`は親の組の重心を返します。
- `WeightedRecombination(weights=None)`は長さ`rho`の明示した正規化重み、または`count`個の親に対する既定の重み`log(count + 0.5) - log(i)`を使います。`CMAES`は`lam`に基づく独自の既定値を渡します。
- `DominantRecombination()`は座標ごとに一様に選んだ親の値をコピーします。
- `SelfAdaptationStepSize(per_variable=False)`は各個体の刻み幅に`exp(tau * N(0, 1))`（`tau = 1 / sqrt(dim)`）を掛けます。`per_variable=True`では座標ごとに`exp(tau_0 * N_0(0, 1) + tau * N_i(0, 1))`を使い、`tau_0 = 1 / sqrt(2 * dim)`、`tau = 1 / sqrt(2 * sqrt(dim))`です。
- `OneFifthStepSize()`は全体の刻み幅を1つ持ち、`dim`世代の期間で成功を集計し、成功率が`1/5`より低いか高いかに応じて刻み幅を`0.85`倍または`0.85`で割ります。BeyerとSchwefelはこの期間を30次元以上で妥当な選択としています。
- `CSAStepSize()`は全体の刻み幅と進化経路を持ち、経路を`sqrt(c * (2 - c) * mu_eff)`で更新し、刻み幅を`exp((c / damping) * (||path|| / chi - 1))`で更新します。共分散部品が使うゲート係数`h_sigma`を公開します。
- `DiagonalCovariance()`は座標ごとに1つの分散を適応し、密な対角の平方根変換と逆平方根変換を返します。`learn`は現在の`mu_eff`を受け取って定数を更新し、経路のゲートと減衰補償のための`h_sigma`も受け取ります。
- `FullCovariance()`は対称な共分散行列全体を適応し、更新ごとに対称化して固有値を`1e-20`で下限を付け、対称な平方根変換と逆平方根変換を返します。同じ`mu_eff`の更新と`h_sigma`ゲートを受け取ります。
- `CSAStepSize`や共分散部品と組む自作の`Recombination`サブクラスは、`weights_for(count)`が`combine()`の混ぜ方と一致するように実装する必要があります。アルゴリズムは`weights_for()`から`mu_eff`と共分散のランクμ重みを求めます。

### 検査と制限

- `OffspringTruncation`はカンマ選択を実装し`mu < lam`が必要です。`Truncation`はプラス選択になります。
- `rho`は`mu`を超えてはいけません。
- `CSAStepSize`は`rho == mu`、`OneFifthStepSize`は`mu == 1`かつ`lam == 1`が必要です。
- 共分散部品は`rho == mu`が必要で、`DominantRecombination`と組み合わせられません。どちらもすべての子が同じ中心から始まることを前提としますが、優勢組み換えは子ごとに座標ごとへ別の親を無作為に選びます。これらの組は構築時に`ConfigurationError`で拒否されます。実行中のパラメータ変更や差し替えで拒否されるときは、`on_rejection="stop"`なら`ReplacementRejectedError`を送出し、既定の`on_rejection="continue"`なら`RuntimeWarning`を出します。公開中の設定と適応状態はそのまま使えます。
- `CMAES`は共分散部品が必要です。構築時に`covariance=None`を渡すと`FullCovariance()`を選び、実行中に共分散を`None`へ代入または差し替える操作は拒否されます。共分散なしの等方サンプリングには`covariance=None`の`sl.algorithm.ES`を使ってください。
- `CSAStepSize`と`DominantRecombination`は組み合わせられません。CSAはすべての子が同じ中心から始まることを前提としますが、優勢組み換えは子ごとに座標ごとへ別の親を無作為に選びます。
- 明示した`WeightedRecombination.weights`の長さは`rho`と一致する必要があります。重みは有限の非負数（真偽値は不可）で、和を取る前に最大値で割って正規化し、パッシブなCMA-ESの既定順位重みは選ばれる順位すべてで厳密に正でなければなりません。
- 必要な`rho`が現在の集団の行数を超える実行中の差し替えは、公開前に拒否され、公開中のアルゴリズムと適応状態はそのまま使えます。
- `tell()`は評価済み・予測済み・フォールバック補完済みを問わず、少なくとも`min(mu, lam)`個の子行が必要です。それより少ない部分世代では、個数と対処法を示す`ValidationError`を送出します。カンマ選択はさらに、`mu`個の生存個体を選べるだけの子行を必要とします。プラス選択で`lam < mu`のときは最小行数が`lam`です。
- 多目的問題（`n_obj != 1`）は実行前に拒否されます。ESとCMA-ESは単一目的を最適化します。
- カテゴリ問題は実行前に拒否されます。整数変数は使用でき、ask出口で丸められます。
- アルゴリズムは`lam`を子の数とするため、戦略の`n_offspring`を無視して`lam`個の候補を要求します。`SteadyState`は並行askを要求するため使えません。
- CMA-ESと共分散の変種は、active共分散、再開、複数領域の変種、チェックポイントの保存と再開を実装しません。

### 計算量

次元を$d$、子の数を$\lambda$とします。親の組の選択は$\rho = 1$または$\rho = \mu$なら$O(\lambda)$、それ以外は乱数列のソートで$O(\lambda \mu \log \mu)$です。
組み換えそのものは$O(\lambda \rho d)$です。
共分散なしのサンプリングは$O(\lambda d)$、共分散部品がある場合は`root()`と`inverse()`が密な$d \times d$変換を返すため、サンプリングと変換の構成に$O(\lambda d^2)$、メモリに$O(d^2)$が必要で、`DiagonalCovariance`でも同じです。
選択の計算量は有効な比較器と、`mu + lambda`または`lambda`のプールの大きさに依存します。
`DiagonalCovariance`は分散を$O(\mu d)$の演算で更新し、密な対角変換を$O(d^2)$で作ります。`FullCovariance`はランクμ更新に$O(\mu d^2)$、固有値分解に$O(d^3)$を使います。

## 関連

- [文献リファレンス](../references.md)：ESとCMA-ESの出典の完全な書誌情報
- [sl.algorithm.Algorithm](../concepts/search_algorithms/algorithm.md)：`sl.algorithm.ES`と`sl.algorithm.CMAES`が実装するask/tellの契約
- [sl.survivor_selection.SurvivorSelection](../concepts/search_algorithms/survivor_selection.md)：`sl.survivor_selection.OffspringTruncation`によるカンマ選択と`sl.survivor_selection.Truncation`によるプラス選択
- [sl.strategy.OptimizationStrategy](../concepts/execution_and_evaluation/strategies.md)：どの子を真に評価するかを決める評価戦略
- [sl.comparator.Comparator](../concepts/problem_and_ranking/comparators.md)：親選択、生存選択、1/5則の成功判定に使う順位付け
- [用語集](../glossary.md)：{term}`evolution strategy`、{term}`recombination`、{term}`step size`、{term}`covariance component`の定義

## 参照

- {py:class}`saealib.algorithm.ES`
- {py:class}`saealib.algorithm.CMAES`
- {py:class}`saealib.algorithm.es.Recombination`
- {py:class}`saealib.algorithm.es.IntermediateRecombination`
- {py:class}`saealib.algorithm.es.WeightedRecombination`
- {py:class}`saealib.algorithm.es.DominantRecombination`
- {py:class}`saealib.algorithm.es.StepSize`
- {py:class}`saealib.algorithm.es.SelfAdaptationStepSize`
- {py:class}`saealib.algorithm.es.OneFifthStepSize`
- {py:class}`saealib.algorithm.es.CSAStepSize`
- {py:class}`saealib.algorithm.es.Covariance`
- {py:class}`saealib.algorithm.es.DiagonalCovariance`
- {py:class}`saealib.algorithm.es.FullCovariance`
- {py:class}`saealib.survivor_selection.OffspringTruncation`
- {py:class}`saealib.survivor_selection.Truncation`
