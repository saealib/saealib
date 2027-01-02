---
primary_layer: layer2
related_layers: []
page_type: concept
---

# 差分進化（DE）

差分進化（DE）は、集団内の個体間の重み付き差分からドナー・ベクトルを作り、それをターゲット・ベクトルと交叉させ、比較規則を通して試料を残す探索手法です。
saealibでは`sl.algorithm.DE`がドナー方針、交叉、パラメータ制御、置き換え、生存選択の部品をまとめるコンテナであり、jDE、JADE、SHADE、L-SHADE、CoDE、SaDEは別々のアルゴリズムクラスではなく、これらの部品の組み合わせとして組み立てます。
多目的のGDE3構成は[GDE3](gde3.md)で説明します。

## 概要

DEはベクトルの集団と目標集団サイズ$N$を保ちます。各ターゲット・ベクトルについて、基底の方針が基底ベクトルと重み付き差分対からドナー・ベクトル$v_i$を作ります。必要なら交叉の前に局所的なドナー修復を行い、交叉がターゲットとドナーから試料の子$u_i$を作ります。子をまとめて評価し、ターゲットと比較して、受け入れられた行から次の集団を作ります。中心となるドナー、交叉、貪欲な置き換えの出典は{cite}`storn1997de`です。

`sl.algorithm.GA`と違い、`sl.algorithm.DE`には親選択や突然変異の段がありません。変異はドナー方針とDE用交叉から作ります。`sl.algorithm.DE`は各ターゲット行について1つの子を作ります。`sl.algorithm.EnsembleDE`は評価と置き換えの仕組みを共有しますが、子の割り当てを配分部品へ委ね、空でない変種リストを使い、1つのターゲットに対する複数の子を比較器で比べて最良の1つだけを残します。

系統ごとの構成は次のとおりです。

- **jDE**は、各ターゲット行が持つ`F`と`CR`を継承し、固定確率で引き直す状態を持たない`JDEControl`を使います。更新は{cite}`tanabe2013shade`にあるjDEのまとめに従います。
- **JADE**は`CurrentToPBestBase`、`JADEControl`、置き換え親アーカイブを組み合わせます{cite}`zhang2009jade`。
- **SHADE**は`CurrentToPBestBase`、`SHADEControl`、任意の候補ごとのランダム`p`、任意の中点ドナー修復、置き換え親アーカイブを組み合わせます{cite}`tanabe2013shade`。L-SHADEは`SHADEControl`の終端交叉率メモリ指定を使い、`sl.controller.ParameterSchedule`で集団サイズの線形縮小を加えます{cite}`tanabe2014lshade`。
- **CoDE・SaDE型の混成**は`sl.algorithm.EnsembleDE`に`sl.algorithm.de.Variant`のレシピを渡し、`CoDEAllocation`または`SaDEAllocation`で割り当てます{cite}`wang2011code` {cite}`qin2009sade`。

## 擬似コード

```{prf:algorithm} Differential Evolution
:label: alg-differential-evolution

**Inputs** 目的関数と制約、初期集団$P_0$、目標サイズ$N$、基底の方針、交叉、倍率$F$と交叉率$CR$（またはパラメータ制御）
**Output** 終了条件を満たしたときの集団

1. 初期集団を評価し、実行の比較器で行を順位付けする
2. 各世代で、$N$、現在の行数、明示的な`n_offspring`からターゲット行数を決める
3. 各ターゲット行について、固定値または制御部品から子ごとの$F$と$CR$を得る
4. 基底の方針で各ターゲットのドナー・ベクトルを作る。方針が読む場合は順位と置き換え親アーカイブも使う
5. 設定されていれば交叉の前に`mutant_repair`を各ドナーへ適用する
6. 1子交叉で各ターゲットとドナーを組み合わせ、試料の子を得る
7. 試料の子を評価し、評価済みの行を`tell()`へ渡す
8. 置き換え方針（`OneToOneReplacement`または`DominanceReplacement`）で子をターゲットと比較する
9. 厳密に改善した置き換え親を置き換え親アーカイブへ記録し、容量に合わせて削る
10. 置き換え後の行数が目標サイズを超える場合、`survivor_selection`で生存者を選ぶ
11. 各制御部品が受け入れられた子とメタデータから学習する。終了条件まで繰り返す
```

## フローチャート

```{mermaid}
flowchart TD
    INIT["Initializer<br/>Generate and evaluate initial population P0<br/>(L1)"] --> GEN
    subgraph GEN["One generation (sl.strategy.Direct.step)"]
        direction TB
        ASK["DE.ask()<br/>Sample F and CR -> base donor -> optional mutant repair -> crossover<br/>(L2-L6)"] --> EVAL["True evaluation of trial children<br/>(L7)"]
        EVAL --> TELL["DE.tell()<br/>Replacement -> archive update -> overflow survivor selection -> control learn<br/>(L8-L11)"]
    end
    GEN --> TERM{"Termination condition<br/>reached?"}
    TERM -- "Not yet (L11)" --> GEN
    TERM -- "Reached" --> RESULT(["Final population and result"])
```

## saealibでの構成

| 役割 | saealibでの実装 | 対応ステップ |
|---|---|---|
| 探索アルゴリズム本体 | `sl.algorithm.DE`（`ask()`で子を作り、`tell()`で置き換え、アーカイブ更新、切り詰め、学習を行う） | L2-L11 |
| 基底の方針 | `sl.algorithm.de.RandomBase()`、`BestBase()`、`CurrentToBestBase()`、`CurrentToPBestBase(p=0.1)`、`RandomToBestBase()`、`CurrentToRandomBase()` | L4 |
| 交叉 | `sl.crossover.Binomial(rate=0.9)`、`sl.crossover.Exponential(rate=0.9)`、`sl.crossover.NoCrossover()` | L6 |
| パラメータ制御 | `sl.algorithm.de.JDEControl()`、`JADEControl()`、`SHADEControl()`、`CoDEControl()`、`SaDEControl()`。固定`F`と交叉率を使う場合は`None` | L3, L11 |
| 置き換え | `sl.algorithm.de.OneToOneReplacement()`（既定）または`DominanceReplacement()` | L8 |
| ドナー修復 | `sl.algorithm.de.MidpointToParentMutantRepair()`または任意の`sl.repair.Repair`部品。既定は`None` | L5 |
| 置き換え親アーカイブ | `sl.algorithm.DE`の`replaced_archive=`割合。基底の方針へ独立したコピーを渡す | L9 |
| 生存選択 | `sl.survivor_selection.Truncation()`（既定）または別の`SurvivorSelection` | L10 |
| 評価戦略 | `sl.strategy.Direct`（サロゲートを使わず、生成したすべての子を評価する） | L7 |

```python
import saealib as sl

problem = sl.benchmarks.sphere(n_var=4)
de = sl.algorithm.DE(
    sl.algorithm.de.RandomBase(),
    n_differences=1,
    crossover=sl.crossover.Binomial(rate=0.9),
    F=0.5,
)
optimizer = sl.Optimizer(
    problem,
    strategy=sl.strategy.Direct(algorithm=de),
    initializer=sl.initializer.LHS(8, 8),
    termination=sl.max_fe(48),
)
with optimizer.create_runtime(seed=0) as runtime:
    runtime.run()
    result = runtime.result()
print(result.fe, result.f[0])
```

`sl.algorithm.de.RandomBase()`、`n_differences=1`、`sl.crossover.Binomial`の組み合わせが標準の`DE/rand/1/bin`です。初期集団はInitializerが作り、`population_size`をアルゴリズムに指定すると以降の世代のサイズを制御します。

## 原法との差分

- **比較器に基づく受け入れと制約**：`OneToOneReplacement`は、比較器がターゲットと同等以上と判定した子を受け入れます。同点も置き換えます。最大化と制約付き問題は、目的値だけの比較ではなく実行の比較器と制約規則で判定します。
- **多目的問題の置き換え**：`DE`と`EnsembleDE`は、多目的問題（`n_obj > 1`）で`replacement`が`OneToOneReplacement`の構成を拒否します。`DominanceReplacement()`（`EnsembleDE(..., replacement=DominanceReplacement())`でも指定可能）または`DominanceReplacement`を固定する`GDE3`を使います。
- **置き換え親アーカイブ**：受け入れられた子がターゲットより厳密に良い場合だけ、置き換えられた親をアーカイブへ入れます。同点の子は貪欲な置き換えでターゲットを置き換えてもアーカイブには入りません。容量は`floor(replaced_archive * target_size)`行で、1世代で厳密に改善した置き換え親をすべて集めてから、実行の乱数ストリームでアーカイブ全体を一様に1回で容量まで削ります。`population_size`が縮小した場合も同じです。
- **ドナー抽出**：どの基底の方針でも、ドナー行はターゲットとも互いとも異なる行にします。`CurrentToPBestBase`は第1差分行を集団から、第2差分行を集団と置き換え親アーカイブの和から抽出します。アーカイブが空のときは集団だけを使う経路になります。
- **交叉の境界**：`Binomial`は一様乱数が交叉率以下のときにドナー座標をコピーし、必ず1座標をドナーから強制します。`Exponential`はランダムな開始座標を必ずコピーし、一様乱数が交叉率より厳密に小さい間だけ巡回するドナー区間を延ばします。`Exponential`の厳密な`<`は現在の明示的な選択です。
- **組み込みの反射なし**：交叉の後で範囲外の試料座標を反射する処理はありません。`MidpointToParentMutantRepair`で交叉前のドナーを中点へ移せますし、残りの座標は最適化のask出口の修復と最終的な切り詰め・丸めが処理します。
- **適応型の変種は組み合わせ**：jDE、JADE、SHADE、L-SHADEは`sl.algorithm.DE`と制御、基底、アーカイブ、修復、コントローラの部品から作ります。`EnsembleDE`は多目的でも1つのターゲットの子のうち比較器で最良の1つだけを残し、`DominanceReplacement`のように非優越な子を追加しません。
- **完全バッチのフィードバック**：`DE`、`EnsembleDE`、`GDE3`は各試料世代について完全なフィードバック・バッチを要求するため、戦略の`completion="partial_allowed"`は準備時に拒否されます。組み込みの4戦略（`Direct`、`IndividualBased`、`PreSelection`、`GenerationBased`）は既定の`complete_batch`でそのまま動きます。
- **1子交叉と自作の交叉**：`DE`と`EnsembleDE`は親2・子1の交叉だけを受け付けます。子を2つ作るGAの交叉（`SBX`、`Uniform`、`OnePoint`、`TwoPoint`、`BLXAlpha`）は組み立て時に拒否されます。`control`と組み合わせる自作の交叉は、公開メソッド`crossover_batch_with_rate(parents_batch, rates, bounds=None, rng=None)`を実装し、形状`(n_pair, 1, dim)`を返す必要があります。このメソッドは親ペアごとの交叉率を1つずつ受け取ります。組み込みのDE交叉のサブクラスが`crossover_batch`だけを上書きし、`crossover_batch_with_rate`を上書きしない場合は、`control`と組み合わせると拒否されます。
- **整数・カテゴリ変数**：整数変数は連続値として変化させ、ask出口で丸めます。カテゴリ変数を含む問題は`DE`、`EnsembleDE`、`GDE3`が拒否します。

## パラメータと変種

### 基本パラメータ

| パラメータ | 既定値・受け付ける値 | 動作 |
|---|---|---|
| `base` | `DE`では必須 | `base`ロールを持つドナー方針 |
| `n_differences` | `DE`では必須の正の整数 | ドナー式の差分対の数$y$ |
| `crossover` | `DE`では必須 | 親2・子1の`sl.crossover.Crossover`。制御を使うときは子ごとの交叉率を受け付ける必要がある |
| `F` | `None`（制御なしでは`0.5`になる） | 有限で非負の固定倍率。`control`を指定するときは省略する |
| `control` | `None` | 子ごとの`F`と`CR`を供給し、受け入れられた子から学習する。固定`F`や`rate`を設定した交叉とは併用できない |
| `replacement` | `OneToOneReplacement()` | 親と評価済みの子から生存選択前のプールを作る |
| `survivor_selection` | `Truncation()` | 置き換え後のプールが目標サイズを超えたときに切り詰める |
| `mutant_repair` | `None` | 交叉前にドナーへ適用する`MutantRepair`または`sl.repair.Repair` |
| `replaced_archive` | `0` | 厳密に置き換えられた親を保つ目標集団に対する非負の割合 |
| `population_size` | `None` | 省略可能な正の整数の実行中パラメータ。`None`は現在の行数に従う |

`F`は有限かつ非負か検査し、交叉率は`[0, 1]`です。`Binomial()`と`Exponential()`は`rate=None`のとき既定率`0.9`を使います。制御部品を指定したときに`F`や固定の交叉率`rate`も指定した構成は、`DE`の組み立て時に拒否されます。制御部品が両方の値を供給します。`F`とDE交叉の`rate`はコミットポイントで検査する実行中パラメータです。不正な`SetParameter`値は`on_rejection`に従って拒否されます（既定では警告して公開済みの値を保ち、`on_rejection="stop"`では`ReplacementRejectedError`を送出します）。

### 基底の方針

$y$を`n_differences`、$x_i$をターゲット行、`ranking[0]`を最良行と書きます。

| 方針 | ドナー式 | 必要なドナー行 |
|---|---|---|
| `RandomBase(first_scale_random=False)` | $x_{r_0} + F \sum_{k=1}^{y}(x_{r_{2k-1}} - x_{r_{2k}})$ | ターゲットを除く$2y+1$行の異なるドナー行。集団は$2y+2$行以上必要。`first_scale_random=True`では第1差分対だけ独立な$U[0,1]$倍率を使う |
| `BestBase()` | $x_{\text{best}} + F \sum_{k=1}^{y}(x_{r_{2k-1}} - x_{r_{2k}})$ | ターゲットを除く$2y$行の異なるドナー行。集団は$2y+1$行以上必要 |
| `CurrentToBestBase()` | $x_i + F(x_{\text{best}} - x_i + \sum_{k=1}^{y}(x_{r_{2k-1}} - x_{r_{2k}}))$ | `BestBase`と同じドナー行が必要 |
| `CurrentToPBestBase(p=0.1, random_p=False)` | $x_i + F(x_{\text{pbest}} - x_i + \sum_{k=1}^{y}(x_{r_{2k-1}} - x_{r_{2k}}))$ | 第1差分行は集団から、第2差分行は集団とアーカイブの和から取り、ターゲットと第1行のどちらとも異なる行にする。$N \ge y+1$かつ$N + \lvert A \rvert \ge 2y+1$行が必要。アーカイブが空なら集団だけの経路で$2y+1$行必要 |
| `RandomToBestBase()` | $x_{r_0} + F(x_{\text{best}} - x_{r_0} + \sum_{k=1}^{y}(x_{r_{2k-1}} - x_{r_{2k}}))$ | ターゲットを除く$2y+1$行の異なるドナー行。集団は$2y+2$行以上必要 |
| `CurrentToRandomBase()` | $x_i + K(x_{r_1} - x_i) + F(x_{r_2} - x_{r_3})$、$K \sim U[0,1]$ | 差分対はちょうど1。ターゲットを除く3行の異なるドナー行。集団は4行以上必要。`NoCrossover()`と組み合わせる |

`CurrentToPBestBase`は`random_p=False`のとき、上位`max(1, int(p * N))`行から`x_pbest`を選びます。`random_p=True`ではターゲットごとに$p$を`[min(2/N, 0.2), 0.2]`から抽選し、上位2行以上を候補に残します。集団が10行未満のときは区間が空にならないよう下限を`0.2`で止めます。

自作の`sl.algorithm.de.Base`サブクラスは`minimum_population(self, n_differences: int) -> int`を上書きして、必要な最小集団サイズを宣言できます。基底クラスの既定は`1`で、組み込みの方針は表の必要行数を返します。`DE`と各`EnsembleDE`変種はこの宣言を構築時と`check_problem`で使うため、実行不可能な集団サイズや縮小は後続の`ask()`に届く前に拒否されます。

### 交叉と置き換え

`sl.crossover.Binomial`、`sl.crossover.Exponential`、`sl.crossover.NoCrossover`はいずれも親2・子1です。第1親がターゲット、第2親がドナーです。`NoCrossover`はドナーをそのまま返し、乱数を消費せず、自身の既定率も制御が供給する率も無視します。`OneToOneReplacement`は親の順序を保ち、比較器でターゲットと同等以上の子を受け入れます。`DominanceReplacement`はまず実現可能性の段を比較し、その後に厳密なパレート支配を適用します。厳密に良い子はターゲットを置き換え、支配された子は捨て、同等または比較不能な子は親の位置の後ろへ追加します。プールが溢れた場合は`first_child=None`で`survivor_selection`に渡します。

親2・子1の要件により、子を2つ作るGAの交叉`SBX`、`Uniform`、`OnePoint`、`TwoPoint`、`BLXAlpha`は`DE`と`EnsembleDE`では拒否されます。`control`と組み合わせる自作の交叉は、公開メソッド`crossover_batch_with_rate(parents_batch, rates, bounds=None, rng=None)`を実装して形状`(n_pair, 1, dim)`を返す必要があります。組み込みのDE交叉のサブクラスが`crossover_batch`だけを上書きする場合は、この率メソッドも上書きしなければ拒否されます。

### 修復の順序

修復は次の順序で働きます。

1. 基底の方針が集団とアーカイブからドナーを作る。
2. `mutant_repair`が設定されていれば、交叉の前に各ドナーへ適用する。`MidpointToParentMutantRepair`は違反した有限境界と切り詰めたターゲット親の中点へ座標を移し、範囲内の座標は変えない。`sl.repair.Repair`部品もここで受け付け、最適化の問題の制約、境界、候補を受け取る。
3. 交叉がターゲットとドナーを組み合わせる。組み込みのDE交叉は値を切り詰めたり反射したりしない。
4. いちばん外側の`ask()`の出口で、実行側が最適化の`repair=`部品を返された各候補へ1回適用し、その後に境界への切り詰めと整数変数の丸めを行う。すでに`f`を持つ行は飛ばし、内側の`ask()`は二重に修復せず、`standalone`の`ask()`にも最終投影が掛かる。

ask出口の修復部品は設定どおり常に実行されます。組み込みの境界修復部品は範囲内の値を変えませんが、独自の修復や勾配修復は作用することがあります。`DE`自身がドナー作成と交叉の間で最適化の修復を呼ぶことはありません。

### 集団サイズとスケジュール

`population_size`は`DE`、`EnsembleDE`、`GDE3`の正の整数の実行中パラメータで、`None`または正の整数を受け付け、構築時とコミットポイントで検査します。`DE`では設定時に`ask()`が`population_size`個の子を要求し、`tell()`が`population_size`行を残します。`EnsembleDE`では、割り当て方針が1ターゲット1子（`SaDEAllocation`）または1ターゲット1変種1子（`CoDEAllocation`）を作るため、子の数は変種の規則で決まりますが、ターゲット行数は`population_size`に従います。

`DE`、`EnsembleDE`、`GDE3`は完全なフィードバック・バッチを要求するため、`completion="partial_allowed"`は準備時に拒否されます。現在の行数より大きい`population_size`や`n_offspring`を要求すると`ValidationError`で拒否します。これらの集団サイズに制限されたアルゴリズムで、`PreSelection`は`n_candidates`を利用可能な目標サイズの最小値と比べます。実行中は`algorithm.population_size`が正の整数なら`min(現在の行数, algorithm.population_size)`、初期集団が存在しない準備時点では設定されていれば`algorithm.population_size`、それ以外は現在の行数です。`population_size`を`n_candidates`より小さくする実行中の変更はコミットポイントで拒否され（既定では警告して公開済みの値を保ち、`on_rejection="stop"`では`ReplacementRejectedError`）、`algorithm.population_size < n_candidates`の構成は実行前の準備時に拒否されます。実行中の`population_size`の増加はコミットポイントで拒否され、既定の`on_rejection="continue"`では警告して公開済みの構成を残し、`on_rejection="stop"`では`ReplacementRejectedError`を送出します。縮小は次の世代から有効になり、`ask()`が新しいターゲット数の子を作り、`tell()`が置き換え後のプールを`survivor_selection`で新しいサイズへ切り詰めます。置き換え後のプールがすでに目標サイズ以下なら生存選択は呼ばれません。すでに削除された行を`population_size`の引き上げだけで戻すことはできません。設定済みの集団サイズと提案された集団サイズは、組み込みの基底の方針と各混成変種が必要とする最小行数に対して検査されるため、実行不可能な縮小は後続の`ask()`を詰まらせる前に拒否されます。現在の集団より小さい部分バッチはターゲット行を集団全体にわたって回転させ、実際のターゲット添字を保持します。

`max_fe`はステップ間で判定するソフトな終了条件なので、上限を越えた世代は完了し、上限を超えることがあります。問題の`hard_max_fe`は計画後に検査し、残りのハード予算を超える計画の世代は評価せず、`tell()`へ値を返しません。

### GAとDEの部品の違い

2つのアルゴリズムは種類のモジュールを共有しますが、組み立て時に受け付けるロールが異なります。別のロールの部品を渡すと`ConfigurationError`になります。

| 部品 | `sl.algorithm.GA` | `sl.algorithm.DE` / `EnsembleDE` |
|---|---|---|
| `sl.crossover.Binomial`、`Exponential`、`NoCrossover` | 1ペア1子の設定で通常の`Crossover`として利用できる | 親2・子1の形が必須 |
| `sl.mutation.*` | `mutation=`で必須 | DEの部品ではない。DEのスロットが拒否する |
| `sl.parent_selection.*` | `parent_selection=`で必須 | DEの部品ではない |
| `sl.algorithm.de.Base`の方針 | 受け付けない | `DE`本体と各`Variant`の`base=`で必須 |
| `sl.algorithm.de.Control`の方針 | 受け付けない | `control=`で任意に指定 |
| `sl.algorithm.de.Replacement` | 受け付けない | `DE`と`EnsembleDE`の`replacement=` |
| `sl.algorithm.de.MutantRepair` | 受け付けない | 交叉前の任意の`mutant_repair=` |
| `sl.algorithm.de.Allocation`と`Variant` | 受け付けない | `EnsembleDE`の組み立て引数 |
| `sl.algorithm.DuplicateElimination` | GAの任意部品 | DEは受け付けない |
| `sl.survivor_selection.Truncation` | 毎回の親子結合プールに適用し、`first_child=n_parents`を渡す | 溢れたときだけ適用し、`first_child=None`を渡す |
| `sl.repair.Repair`部品 | `Optimizer(repair=...)`で適用 | ask出口の`Optimizer(repair=...)`に加え、交叉前の`mutant_repair`としても指定できる |
| `population_size`実行中パラメータ | 対応し、スケジュールできる | `DE`、`EnsembleDE`、`GDE3`で対応し、`ParameterSchedule`でスケジュールできる |

### jDE

```python
import saealib as sl

jde = sl.algorithm.DE(
    sl.algorithm.de.RandomBase(),
    1,
    sl.crossover.Binomial(),
    control=sl.algorithm.de.JDEControl(tau_f=0.1, tau_cr=0.1),
)
result = sl.minimize(
    sl.benchmarks.sphere(n_var=4),
    strategy=sl.strategy.Direct(algorithm=jde),
    max_fe=48,
    pop_size=8,
    seed=0,
)
print(result.f[0])
```

`JDEControl`は状態を持ちません。各ターゲットは行の`F`と`CR`を読み、行に値がなければ`0.5`と`0.9`を使います。ターゲットごとに独立して、`tau_f`未満の一様乱数なら`F`を`U[0.1, 1.0]`から引き直し、`tau_cr`未満の一様乱数なら`CR`を`U[0, 1]`から引き直します。抽選値は子の行に載るため、受け入れられた子は抽選値を保持し、拒否された子は親の行の値を変えません。

### JADE

```python
import saealib as sl

jade = sl.algorithm.DE(
    sl.algorithm.de.CurrentToPBestBase(p=0.1),
    1,
    sl.crossover.Binomial(),
    control=sl.algorithm.de.JADEControl(c=0.1),
    replaced_archive=1.0,
)
result = sl.minimize(
    sl.benchmarks.sphere(n_var=4),
    strategy=sl.strategy.Direct(algorithm=jade),
    max_fe=48,
    pop_size=8,
    seed=0,
)
print(result.f[0])
```

`JADEControl(c=0.1)`は`mu_f = mu_cr = 0.5`から始まります。`CR`を`Normal(mu_cr, 0.1)`から`[0, 1]`へ切り詰めて抽選し、`F`を`Cauchy(mu_f, 0.1)`から抽選して`1`を超える値を切り詰め、非正の値を引き直します。比較器の下で受け入れられた子のうち、ターゲットより厳密に良い子だけを成功として数えます。`mu_cr`は成功した交叉率の算術平均、`mu_f`は成功した倍率のLehmer平均で、学習率`c`を使って更新します。同点や拒否された子は平均を更新しません。`CurrentToPBestBase`がJADEのドナーを作り、`replaced_archive=1.0`で第2差分行にアーカイブを使います。

上のJADEの例は原法の実験設定そのままではなく調整したレシピです。例は`p=0.1`で`mutant_repair`なしを使いますが、JADE論文の実験では`p=0.05`と範囲外の値への中点修復を使います。

### SHADE

```python
import saealib as sl

shade = sl.algorithm.DE(
    sl.algorithm.de.CurrentToPBestBase(p=0.1, random_p=True),
    1,
    sl.crossover.Binomial(),
    control=sl.algorithm.de.SHADEControl(memory_size=6),
    mutant_repair=sl.algorithm.de.MidpointToParentMutantRepair(),
    replaced_archive=1.0,
)
result = sl.minimize(
    sl.benchmarks.sphere(n_var=4),
    strategy=sl.strategy.Direct(algorithm=shade),
    max_fe=48,
    pop_size=8,
    seed=0,
)
print(result.f[0])
```

`SHADEControl(memory_size=100, terminal_cr=False)`は、`memory_size`個の`F`と`CR`の組を`0.5`で初期化し、巡回するメモリ添字を持ちます。各子はメモリのスロットを一様に選び、`CR`を`Normal(M_CR, 0.1)`から`[0, 1]`へ切り詰めて抽選し、`F`を`Cauchy(M_F, 0.1)`から抽選して`1`を超える値を切り詰め、非正の値を同じスロットから引き直します。既定の`terminal_cr=False`では、厳密に改善した受け入れ子がある世代が、次のスロットを`CR`は改善量で重み付けた算術平均、`F`は重み付きLehmer平均で更新します。成功のない世代はメモリも添字も変えません。`terminal_cr=True`では`CR`も`F`も重み付きLehmer平均を使い、選んだスロットがすでに終端（`CR`が`NaN`）またはその世代の成功した交叉率がすべて0なら、スロットを終端にします。終端スロットを選んだ子は正規乱数を消費せず`CR = 0`を受け取ります。成功した子がある世代では、`CR`の更新が終端の分岐に入っても`F`のメモリセルを重み付きLehmer平均で更新し、メモリ添字も進みます。

`CurrentToPBestBase(p=0.1, random_p=True)`は候補ごとの`p`抽選を有効にします。固定`p`が既定です。`MidpointToParentMutantRepair`はレシピ側の明示的な選択で、`SHADEControl`の既定ではありません。既定のメモリ更新はSHADE 2013の規則で、`terminal_cr=True`がSHADE 1.1/L-SHADEの終端規則を選びます。

### L-SHADE

```python
import saealib as sl


def lpsr_after_generation(state, *, n_init=8, n_min=4, max_fe=48):
    if state.fe <= n_init:
        return n_init
    ratio = min(1.0, max(0.0, float(state.fe) / float(max_fe)))
    return max(n_min, round(n_init + (n_min - n_init) * ratio))


lshade = sl.algorithm.DE(
    sl.algorithm.de.CurrentToPBestBase(p=0.11),
    1,
    sl.crossover.Binomial(),
    control=sl.algorithm.de.SHADEControl(memory_size=6, terminal_cr=True),
    mutant_repair=sl.algorithm.de.MidpointToParentMutantRepair(),
    replaced_archive=2.6,
    population_size=8,
)
optimizer = sl.Optimizer(
    sl.benchmarks.sphere(n_var=4),
    strategy=sl.strategy.Direct(algorithm=lshade),
    initializer=sl.initializer.LHS(8, 8),
    termination=sl.max_fe(48),
)
with optimizer.create_runtime(seed=0) as runtime:
    runtime.add_controller(
        sl.controller.ParameterSchedule(
            "strategy.algorithm",
            "population_size",
            lpsr_after_generation,
        )
    )
    runtime.run()
    result = runtime.result()
print(result.fe, result.f[0])
```

L-SHADEはsaealibの独立クラスではありません。上のレシピが`SHADEControl(terminal_cr=True)`、チューニング済みの固定`p=0.11`の`CurrentToPBestBase`、中点ドナー修復、現在の目標集団の2.6倍のアーカイブ容量、`strategy.algorithm.population_size`を書く`ParameterSchedule`を組み合わせます。スケジュールを`max_fe=`省略形なしで作ると観測を受け取り、`state.fe <= n_init`の間は`n_init`を返し、その後の現在評価数から線形に縮小した整数サイズを計算します。そのため第1世代は初期サイズで実行されます。

現在のコミットポイントの時点では、スケジュールがステップの開始時に次のサイズを書き、`DE.ask()`がまだ大きい集団の回転させた`new_size`個のターゲット行について子を作り、`DE.tell()`がそのステップの終わりに生存者を切り詰めます。したがって最悪の行は、次の世代の試料を作る前にではなく、次の世代の試料を作った後に削除されます。アーカイブ容量は縮小する目標サイズに従います。原法のスケジュールとの第2の差分として、縮小に伴う生存選択で後から除去された厳密改善の子も置き換え親をアーカイブへ入れますが、`SHADEControl`は最終的な生存者のマスクで学習するため、その除去された子を成功として数えません。

### L-SHADEとPreSelection

`PreSelection(n_candidates, n_select, algorithm=lshade)`は、`ParameterSchedule`で`population_size`を縮小するL-SHADEの`DE`レシピと組み合わせて使えます。`PreSelection.check_problem`は、実行中は`n_candidates`を`min(現在の行数, algorithm.population_size)`と、行数がまだ分からない準備時は`algorithm.population_size`と比べるため、`n_candidates`はスケジュールの最小目標集団サイズを超えてはいけません。`population_size`を`n_candidates`より小さくするスケジュールの変更はコミットポイントで通常の拒否方針に従って拒否され（既定では警告して公開済みの値を保ち、`on_rejection="stop"`では`ReplacementRejectedError`）、`population_size < n_candidates`の構成は評価前の準備時に拒否されます。`n_candidates`をスケジュールの最小集団サイズ以下に保つか、より大きい`n_min`を使ってください。

### CoDE型の混成

```python
import saealib as sl

code = sl.algorithm.EnsembleDE(
    variants=[
        sl.algorithm.de.Variant(
            sl.algorithm.de.RandomBase(),
            1,
            sl.crossover.Binomial(),
            control=sl.algorithm.de.CoDEControl(),
        ),
        sl.algorithm.de.Variant(
            sl.algorithm.de.RandomBase(first_scale_random=True),
            2,
            sl.crossover.Binomial(),
            control=sl.algorithm.de.CoDEControl(),
        ),
        sl.algorithm.de.Variant(
            sl.algorithm.de.CurrentToRandomBase(),
            1,
            sl.crossover.NoCrossover(),
            control=sl.algorithm.de.CoDEControl(),
        ),
    ],
    allocation=sl.algorithm.de.CoDEAllocation(),
)
result = sl.minimize(
    sl.benchmarks.sphere(n_var=4),
    strategy=sl.strategy.Direct(algorithm=code),
    max_fe=48,
    pop_size=8,
    seed=0,
)
print(result.f[0])
```

`CoDEAllocation`は変種優先の順序で、すべての親にすべての設定済み変種を試すので、親`n`個と変種`k`個から`n * k`個の子を作ります。`learn`は何もしません。`CoDEControl`は固定のパラメータ組`(F=1.0, CR=0.1)`、`(F=1.0, CR=0.9)`、`(F=0.8, CR=0.2)`から子ごとに一様に1組を選びます。各変種に別の`CoDEControl`を付けると、それぞれの方針が独立に設定を抽選します。`RandomBase(first_scale_random=True)`は第1差分対を独立な一様乱数で拡大し、`CurrentToRandomBase`と`NoCrossover`が二項交叉なしのcurrent-to-random試料を作ります。

`EnsembleDE`は1つのターゲットの子をすべて比較器で比べ、最良の1つだけを共有の置き換えへ渡します。多目的のターゲットに比較不能な子が複数あっても、`DominanceReplacement`のようにそれらを追加せず1つだけ残します。CoDEは試料の事後反射ではなくask出口の切り詰めを使い、`mutant_repair`を設定した場合は交叉前のドナーにだけ作用します。CoDEの1世代は`n * k`個の子を作るため、ソフトな`max_fe`上限はその世代全体の分だけ超えることがあります。

### SaDE型の混成

```python
import saealib as sl

lpa = 5
sade = sl.algorithm.EnsembleDE(
    variants=[
        sl.algorithm.de.Variant(
            sl.algorithm.de.RandomBase(),
            1,
            sl.crossover.Binomial(),
            control=sl.algorithm.de.SaDEControl(learning_period=lpa),
        ),
        sl.algorithm.de.Variant(
            sl.algorithm.de.CurrentToBestBase(),
            2,
            sl.crossover.Binomial(),
            control=sl.algorithm.de.SaDEControl(learning_period=lpa),
        ),
        sl.algorithm.de.Variant(
            sl.algorithm.de.RandomBase(),
            2,
            sl.crossover.Binomial(),
            control=sl.algorithm.de.SaDEControl(learning_period=lpa),
        ),
        sl.algorithm.de.Variant(
            sl.algorithm.de.CurrentToRandomBase(),
            1,
            sl.crossover.NoCrossover(),
            control=sl.algorithm.de.SaDEControl(learning_period=lpa),
        ),
    ],
    allocation=sl.algorithm.de.SaDEAllocation(learning_period=lpa),
)
result = sl.minimize(
    sl.benchmarks.sphere(n_var=4),
    strategy=sl.strategy.Direct(algorithm=sade),
    max_fe=48,
    pop_size=8,
    seed=0,
)
print(result.f[0])
```

`SaDEAllocation(learning_period=50)`は各親に1つの変種を割り当てます。最初の`learning_period`世代の確率は一様で、ウィンドウが埋まった後は直近`learning_period`世代の変種ごとの成功数と失敗数から成功率を計算し、各率に`0.01`の下限を足して正規化します。返された集団に残った子を受け入れられた子として数えます。変種の割り当てには1世代に1つの一様ポインタを使う確率比例系統抽出を用います。

各変種にはそれぞれ別の`SaDEControl(learning_period=50)`が必要です。`F`を`Normal(0.5, 0.3)`から`[0, 1]`へ切り詰めて抽選し、`CR`を`Normal(median_cr, 0.1)`から`[0, 1]`へ切り詰めて抽選します。`median_cr`は`0.5`から始まります。受け入れられた子の`CR`値を活動した世代ごとに記録します。`learning_period`が数えるのは、その変種に試料が割り当てられた活動世代であり、試料のない実時間の世代はウィンドウに入りません。学習期間のウィンドウが埋まると、そのウィンドウの成功した交叉率の中央値を`median_cr`にします。成功した子がないウィンドウでは前の中央値を保ちます。拒否された子や受け入れられなかった子は記録しません。ある世代で子を1つも受け取らなかった変種は、その世代の学習を呼ばれず、ウィンドウも進みません。

代表的な4変種のレシピは`DE/rand/1/bin`、`DE/rand-to-best/2/bin`（`CurrentToBestBase`と`n_differences=2`）、`DE/rand/2/bin`、`DE/current-to-rand/1`（`CurrentToRandomBase`と`NoCrossover`）です。原法との差分と明示的な制限は次のとおりです。Qinら(2009)は範囲外の`CR`だけを引き直し（Table II）、`F`は正規分布の値をそのまま使います。一方、saealibの`SaDEControl`は`CR`を引き直さず、`F`と`CR`を`[0, 1]`へ切り詰めます。範囲外の試料解はランダムな再初期化ではなく、最適化の修復部品とask出口の切り詰めで処理します。またcurrent-to-random変種は、`NoCrossover`が無視する`CR`も抽選して記録します。`EnsembleDE`はターゲットごとに最良の1子だけを置き換えへ渡すため、多目的のターゲットが比較不能な複数の子を追加することはありません。利用者が渡した変種は、基底、交叉、固定パラメータ、制御をそのまま保ちます。変種ごとの中央値学習を使うのは`SaDEControl`を渡した変種だけです。

## 関連

- [APIリファレンス：アルゴリズム](../api/algorithms.md)
- [APIリファレンス：演算子](../api/operators.md)
- [APIリファレンス：コントローラ](../api/controller.md)
- [GDE3](gde3.md)：支配置き換えを使う多目的差分進化
- [sl.algorithm.Algorithm](../concepts/search_algorithms/algorithm.md)：`ask()`/`tell()`ロールと共通の修復・サイズ契約
- [sl.crossover.Crossover](../concepts/search_algorithms/crossover.md)：親2の交叉規則と共有の1子DE交叉
- [sl.survivor_selection.SurvivorSelection](../concepts/search_algorithms/survivor_selection.md)：生存選択ロールとGA・DEでのプールの扱い
- [Comparator](../concepts/problem_and_ranking/comparators.md)：方向、制約規則、多目的順位付け
- [制約と違反の集約](../concepts/problem_and_ranking/constraints.md)：修復部品と`cv`を導く違反集約
- [sl.strategy.OptimizationStrategy](../concepts/execution_and_evaluation/strategies.md)：`Direct`を含むDEの子を評価する戦略

## 参照

- {py:class}`sl.algorithm.DE`
- {py:class}`sl.algorithm.EnsembleDE`
- {py:class}`sl.algorithm.de.Base`
- {py:class}`sl.algorithm.de.RandomBase`
- {py:class}`sl.algorithm.de.BestBase`
- {py:class}`sl.algorithm.de.CurrentToBestBase`
- {py:class}`sl.algorithm.de.CurrentToPBestBase`
- {py:class}`sl.algorithm.de.RandomToBestBase`
- {py:class}`sl.algorithm.de.CurrentToRandomBase`
- {py:class}`sl.algorithm.de.Control`
- {py:class}`sl.algorithm.de.JDEControl`
- {py:class}`sl.algorithm.de.JADEControl`
- {py:class}`sl.algorithm.de.SHADEControl`
- {py:class}`sl.algorithm.de.CoDEControl`
- {py:class}`sl.algorithm.de.SaDEControl`
- {py:class}`sl.algorithm.de.Replacement`
- {py:class}`sl.algorithm.de.OneToOneReplacement`
- {py:class}`sl.algorithm.de.DominanceReplacement`
- {py:class}`sl.algorithm.de.MutantRepair`
- {py:class}`sl.algorithm.de.MidpointToParentMutantRepair`
- {py:class}`sl.algorithm.de.Allocation`
- {py:class}`sl.algorithm.de.CoDEAllocation`
- {py:class}`sl.algorithm.de.SaDEAllocation`
- {py:class}`sl.algorithm.de.Variant`
- {py:class}`sl.crossover.Binomial`
- {py:class}`sl.crossover.Exponential`
- {py:class}`sl.crossover.NoCrossover`
- [文献リファレンス](../references.md)
