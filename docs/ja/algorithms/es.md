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

## 擬似コード

```{prf:algorithm} ES
:label: alg-es

**Inputs** 目的関数、親の数 $\mu$、子の数 $\lambda$、組み換えに使う親の数 $\rho$、初期刻み幅
**Output** 最終世代の個体群

1. $\mu$個の親行を刻み幅付きで初期化して評価する。初期刻み幅は`initial_step`、省略時は範囲幅の平均の$0.3$倍とする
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
    INIT["Initializer<br/>Sample parent rows and assign initial step sizes<br/>(L1)"] --> GEN
    subgraph GEN["One generation (sl.algorithm.ES.step)"]
        direction TB
        ASK["ES.ask()<br/>Rank parents, form rho-parent families,<br/>recombine and sample Gaussian children<br/>(L2)"] --> EVAL["Evaluation<br/>Direct or surrogate-assisted strategy<br/>(L3)"]
        EVAL --> TELL["ES.tell()<br/>Build pool and select mu survivors<br/>(L4-L5)"]
        TELL --> ADAPT["step_size.learn() and covariance.learn()<br/>update adaptation state<br/>(L6)"]
    end
    GEN --> TERM{"Termination condition<br/>reached?"}
    TERM -- "Not yet (L7)" --> GEN
    TERM -- "Reached" --> RESULT(["Population of the final generation"])
```

## saealibでの構成

| 役割 | saealibでの実装 | 対応ステップ |
|---|---|---|
| 探索アルゴリズム本体 | 一般の系統は`sl.algorithm.ES`、CMA-ESの特化は`sl.algorithm.CMAES` | L2、L4〜6 |
| 組み換え | `sl.algorithm.es.IntermediateRecombination`、`sl.algorithm.es.WeightedRecombination`、`sl.algorithm.es.DominantRecombination` | L2 |
| 刻み幅 | `sl.algorithm.es.SelfAdaptationStepSize`、`sl.algorithm.es.OneFifthStepSize`、`sl.algorithm.es.CSAStepSize` | L2、L6 |
| 共分散部品 | 等方サンプリングなら`None`、それ以外は`sl.algorithm.es.DiagonalCovariance`または`sl.algorithm.es.FullCovariance` | L2、L6 |
| 生存選択 | カンマ選択は`sl.survivor_selection.OffspringTruncation`、プラス選択は`sl.survivor_selection.Truncation` | L4〜5 |
| 評価戦略 | すべての子を真に評価する`sl.strategy.Direct`、またはサロゲート支援の戦略 | L3 |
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
- **範囲と変数型**：`sl.algorithm.ES`と`sl.algorithm.CMAES`は共分散空間での範囲変換を行いません。候補はask出口で`Optimizer`が修復・射影し、整数変数はそこで丸められ、カテゴリ問題は拒否されます。そのため、pycmaの既定の`BoundTransform`とsaealibの射影経路は異なります。
- **共分散適応**：共分散更新はパッシブ更新で、active CMAの負の重みは実装していません。pycmaは既定でactive共分散適応を有効にするため、パッシブ更新に合わせるときは無効にする必要があります。再開、IPOP/BIPOP、`(1+1)`-CMA-ES、MO-CMA-ES、FEPはこの系統に含みません。
- **累積刻み幅の定数**：`sl.algorithm.es.CSAStepSize`はHansenのチュートリアルの式に従います。`c = (mu_eff + 2) / (dim + mu_eff + 5)`、減衰`1 + 2 * max(0, sqrt((mu_eff - 1) / (dim + 1)) - 1) + c`、期待ノルムの近似`sqrt(dim) * (1 - 1 / (4 * dim) + 1 / (21 * dim**2))`です。pycma 4.4.4は`cs`の分母とガンマ関数による厳密なノルムが異なるため、平均と共分散経路が一致しても1ステップの刻み幅が少し異なることがあります。
- **分離可能な対角共分散**：`sl.algorithm.es.DiagonalCovariance`は、`FullCovariance`と同じCMA-ESの経路・ランク1・ランクμ更新を対角に制限して適用します。pycma 4.4.4の`CMA_diagonal=True`が使う別の定数や対角スケールの表現は使わず、独自に調整されたsep-CMA-ESの定数と厳密に一致するとは主張しません。
- **重み**：`sl.algorithm.CMAES`は既定の`WeightedRecombination`に正規化したHansenの順位重み`log((lam + 1) / 2) - log(i)`を使います。単独の`sl.algorithm.es.WeightedRecombination`の既定値は親数に基づく`log(count + 0.5) - log(i)`のままで、`weights=`を明示すると常にそちらを優先します。
- **評価と選択**：世代は設定した戦略で評価し、有効な比較器で順位付けするため、制約付き問題と最大化問題はES専用の比較規則ではなく、saealibの通常の比較器の意味に従います。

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
`mu`と`lam`は実行中パラメータです。変更時は構築時と同じ組み合わせの規則を検査し、`rho == mu`の間は`mu`の変更を拒否します。

`sl.algorithm.CMAES(lam=None, *, covariance=None, initial_step=None)`は`ES`の薄い特化です。
`lam`を省略すると、最初のaskまたはtellで問題の次元から`lam = 4 + floor(3 * ln(dim))`、`mu = floor(lam / 2)`、`rho = mu`を導きます。
雛形は`lam=None`を保ち、そのまま保存します。実行中の写しは解決した整数を保持します。
`lam`を明示する場合は`2`以上の整数で、`mu = floor(lam / 2)`と`rho = mu`をすぐに設定します。
既定の部品は`WeightedRecombination()`、`CSAStepSize()`、`OffspringTruncation()`、`FullCovariance()`です。
`rho == mu`なので実行中に`mu`は変更できません。`lam`は`mu`より大きい間は変更できます。

### 組み換え・刻み幅・共分散の部品

- `IntermediateRecombination()`は親の組の重心を返します。
- `WeightedRecombination(weights=None)`は長さ`rho`の明示した正規化重み、または`count`個の親に対する既定の重み`log(count + 0.5) - log(i)`を使います。`CMAES`は`lam`に基づく独自の既定値を渡します。
- `DominantRecombination()`は座標ごとに一様に選んだ親の値をコピーします。
- `SelfAdaptationStepSize(per_variable=False)`は各個体の刻み幅に`exp(tau * N(0, 1))`（`tau = 1 / sqrt(dim)`）を掛けます。`per_variable=True`では座標ごとに`exp(tau_0 * N_0(0, 1) + tau * N_i(0, 1))`を使い、`tau_0 = 1 / sqrt(2 * dim)`、`tau = 1 / sqrt(2 * sqrt(dim))`です。
- `OneFifthStepSize()`は全体の刻み幅を1つ持ち、`dim`世代の期間で成功を集計し、成功率が`1/5`より低いか高いかに応じて刻み幅を`0.85`倍または`0.85`で割ります。
- `CSAStepSize()`は全体の刻み幅と進化経路を持ち、経路を`sqrt(c * (2 - c) * mu_eff)`で更新し、刻み幅を`exp((c / damping) * (||path|| / chi - 1))`で更新します。
- `DiagonalCovariance()`は座標ごとに1つの分散を適応し、対角の平方根変換と逆平方根変換を返します。
- `FullCovariance()`は対称な共分散行列全体を適応し、更新ごとに対称化して固有値を`1e-20`で下限を付け、対称な平方根変換と逆平方根変換を返します。

### 検査と制限

- `OffspringTruncation`はカンマ選択を実装し`mu < lam`が必要です。`Truncation`はプラス選択になります。
- `rho`は`mu`を超えてはいけません。
- `CSAStepSize`は`rho == mu`、`OneFifthStepSize`は`mu == 1`かつ`lam == 1`が必要です。
- 明示した`WeightedRecombination.weights`の長さは`rho`と一致する必要があります。
- `tell()`は少なくとも`min(mu, lam)`個の評価済みの子が必要です。それより少ない部分世代では、個数と対処法を示す`ValidationError`を送出します。カンマ選択はさらに、`mu`個の生存個体を選べるだけの子行を必要とします。
- カテゴリ問題は実行前に拒否されます。整数変数は使用でき、ask出口で丸められます。
- アルゴリズムは`lam`を子の数とするため、戦略の`n_offspring`を無視して`lam`個の候補を要求します。
- CMA-ESと共分散の変種は、active共分散、再開、複数領域の変種、チェックポイントの保存と再開を実装しません。

### 計算量

次元を$d$とすると、サンプリングと組み換えは$O(\lambda \rho d)$です。
選択の計算量は有効な比較器と、`mu + lambda`または`lambda`のプールの大きさに依存します。
共分散の更新は`DiagonalCovariance`で$O(d^2)$、`FullCovariance`の固有値分解で$O(d^3)$です。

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
