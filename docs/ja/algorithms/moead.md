---
primary_layer: layer2
related_layers: []
page_type: concept
---

# MOEA/D（Multi-Objective Evolutionary Algorithm Based on Decomposition）

MOEA/Dは、多目的問題を重みベクトルで定義される複数のスカラー最適化subproblemへ分解し、各subproblemの近似解を近傍のsubproblemと情報を共有しながら進化させます。
このページでは、`sl.algorithm.MOEAD`が重み表、分解、variation部品、実行ライフサイクルをどう組み合わせるかを示します。

## 概要

多目的最適化では、1つの最適解ではなくトレードオフ解の集合を求めます。
MOEA/D {cite}`zhang2007moead`はこの課題を$N$個のスカラー最適化subproblemに変換します。
各subproblem $i$は非負の重みベクトル$\lambda^i = (\lambda^i_1, \ldots, \lambda^i_m)$を持ち、目的ベクトル$f(x)$を1つのスコアへ写すスカラー化関数を持ちます。
組み込みの分解は、重み付き和$g^{ws}(x \mid \lambda) = \sum_j \lambda_j f_j(x)$、Tchebycheff関数$g^{te}(x \mid \lambda, z^*) = \max_j \{\lambda_j |f_j(x) - z^*_j|\}$、ペナルティベース境界交差（PBI）のスコア$d_1 + \theta d_2$です。

subproblem同士は近傍$B(i)$で結ばれます。$B(i)$は重みベクトル$\lambda^i$にユークリッド距離で最も近い$T$個のsubproblem（$i$自身を含む）です。
各subproblemは近傍の親から子を生成し、改善した子は近くのsubproblemの現行解を置き換えられます。
共有される参照点は**ideal point** $z$で、各目的でこれまでに見つかった最良値です。
MOEA/Dの多様性は、支配ランクによる多様性維持ではなく、重みベクトルの固定された分布と近傍制限から生まれます。

## 擬似コード

```{prf:algorithm} MOEA/D
:label: alg-moead

**Inputs** 目的関数群、重み表 $\lambda^1, \ldots, \lambda^N$、近傍サイズ $T$、初期個体群 $x^1, \ldots, x^N$
**Output** 各subproblemの現行解と累積非劣解アーカイブ

1. subproblemの重み表を作り、各subproblem $i$について近い$T$個の重みベクトルからなる近傍$B(i)$を計算する。初期個体群$x^1, \ldots, x^N$を用意し、有限な実行可能行からideal point $z$を追跡する
2. 各subproblem $i$について親プールを選ぶ（確率`neighbor_mating_prob`で近傍$B(i)$、それ以外は全subproblem）。プールから異なる2親を引き、設定したvariation部品で子$y$を1つ生成する
3. 目的値を最小化フレーム$-f \cdot \text{direction}$へ変換し、有限な行でideal pointを更新する。制約付き問題では実行可能な行だけが寄与し、最初の実行可能行が現れるまでideal pointは未設定のままにする
4. 子ごとにその近傍（全体交配時は全subproblemのランダム順）を走査し、実行可能性優先ルールで優れていれば現行解を置き換える。置換数は子あたり`max_replaced`個まで（`max_replaced=None`なら無制限）で、同値なら現行解を置き換える
5. subproblemから解への対応と、累積非劣解履歴を保持する実行側アーカイブを更新する
6. 終了条件を満たしたら停止し、そうでなければ手順2へ戻る
```

## フローチャート

```{mermaid}
flowchart TD
    INIT["InitializerとMOEADの構築<br/>重み、近傍B(i)、<br/>初期個体群、ideal pointの追跡"] --> GEN
    subgraph GEN["1世代（Runtime.stepとDirect）"]
        direction TB
        ASK["MOEAD.ask()<br/>neighbor_mating_probが局所または全体プールを選択 →<br/>Variation.makeが異なる2親を抽出 →<br/>subproblemごとに子を1つ生成"] --> EVAL["真の評価<br/>（または設定したfeedback戦略）"]
        EVAL --> TELL["MOEAD.tell()<br/>最小化フレーム -f * direction →<br/>有限な実行可能行からideal pointを更新 →<br/>max_replaced上限付きの実行可能性優先置換 →<br/>subproblemから解への対応を更新"]
    end
    GEN --> TERM{"終了条件に<br/>到達したか？"}
    TERM -- "未到達" --> GEN
    TERM -- "到達" --> RESULT(["result.populationの重複しない残存行<br/>と累積result.pareto_archive"])
```

## saealibでの構成

| 役割 | saealibでの実装 | 対応ステップ |
|---|---|---|
| 重み表と近傍 | `sl.algorithm.MOEAD`に渡す`weights`、$T$を決める`n_neighbors`。自分自身を優先した二乗ユークリッド距離と安定順序で$B(i)$を作る（浮動小数点の丸めにより、距離が完全に等しい場合の判定が変わることがあります） | 準備: 重み表と近傍 |
| 初期化 | `sl.initializer.LHS(n_init_archive=n_weights, n_init_population=n_weights)`（重み1行につき初期行1行） | 準備: 初期個体群とideal point |
| 探索アルゴリズム本体 | `sl.algorithm.MOEAD`（`ask()`が選ばれたsubproblemごとに子を作り — `batch_size=None`なら全subproblem、整数なら無作為順のスイープから`batch_size`個ずつ — `tell()`がideal point、subproblem対応、置換を更新する） | 生成・評価・更新 |
| Variation | `sl.algorithm.moead.GeneticVariation(crossover, mutation)`または`sl.algorithm.moead.DifferentialVariation(mutation=None, *, F=0.5, CR=1.0)` | 生成: 子のvariation |
| 分解 | `sl.decomposition.Tchebycheff()`（既定）、`sl.decomposition.WeightedSum()`、`sl.decomposition.PBI(theta=5.0)` | 更新: ideal pointと置換 |
| 評価戦略 | `sl.strategy.Direct(algorithm=algorithm)`。`sl.strategy.IndividualBased`や`sl.strategy.PreSelection`のようなサロゲート戦略も部分評価フィードバックを`tell()`へ渡せる | 生成と評価 |

元のMOEA/Dの構成は、遺伝的variationと置換数上限なしを使います。

```python
import numpy as np
import saealib as sl


def build_optimizer():
    problem = sl.benchmarks.zdt1(n_var=4)
    n_weights = 12
    weights = np.column_stack(
        [np.linspace(0.0, 1.0, n_weights), np.linspace(1.0, 0.0, n_weights)]
    )
    variation = sl.algorithm.moead.GeneticVariation(
        sl.crossover.SBX(prob=0.9, eta=15.0),
        sl.mutation.Polynomial(eta=20.0, prob_var=0.3),
    )
    algorithm = sl.algorithm.MOEAD(
        weights,
        variation,
        decomposition=sl.decomposition.Tchebycheff(),
        n_neighbors=min(20, n_weights),
        neighbor_mating_prob=1.0,
        max_replaced=None,
    )
    return sl.Optimizer(
        problem,
        strategy=sl.strategy.Direct(algorithm=algorithm),
        initializer=sl.initializer.LHS(
            n_init_archive=n_weights, n_init_population=n_weights
        ),
        termination=sl.max_fe(240),
    )


if __name__ == "__main__":
    with build_optimizer().create_runtime(seed=0) as runtime:
        runtime.run()
        result = runtime.result()
    _, pareto_f = result.front()
    print(result.fe, len(pareto_f))
```

MOEA/D-DEと呼ばれる差分進化の構成は、`DifferentialVariation`に`n_neighbors=20`、`neighbor_mating_prob=0.9`、`max_replaced=2`を組み合わせます。

```python
import numpy as np
import saealib as sl


def build_differential_optimizer():
    problem = sl.benchmarks.zdt1(n_var=4)
    n_weights = 20
    weights = np.column_stack(
        [np.linspace(0.0, 1.0, n_weights), np.linspace(1.0, 0.0, n_weights)]
    )
    variation = sl.algorithm.moead.DifferentialVariation(
        sl.mutation.Polynomial(eta=20.0, prob_var=0.3),
        F=0.5,
        CR=1.0,
    )
    algorithm = sl.algorithm.MOEAD(
        weights,
        variation,
        decomposition=sl.decomposition.Tchebycheff(),
        n_neighbors=20,
        neighbor_mating_prob=0.9,
        max_replaced=2,
    )
    return sl.Optimizer(
        problem,
        strategy=sl.strategy.Direct(algorithm=algorithm),
        initializer=sl.initializer.LHS(
            n_init_archive=n_weights, n_init_population=n_weights
        ),
        termination=sl.max_fe(120),
    )
```

### 重みベクトルの生成

2目的では、一様な分布は2つの軸方向の間の線形補間になります。
より多くの目的では、シンプレックス格子として、各成分が$1/H$の倍数で和が1になるベクトルを使います。論文では解像度$H$でこのような重み表を説明しています {cite}`zhang2007moead`。
各行は有限かつ非負で、行数・列数は2以上、行のノルムは正でなければなりません。`MOEAD`は表を読み取り専用で保持します。
初期解は適応度順ではなく、作成順（行IDの昇順）でsubproblemに割り当てられます。

```python
import saealib as sl


weights = sl.uniform_weight_vectors(n_obj=3, n_divisions=2)
```

### 最大化と実行可能性優先の制約

最大化問題では、`Problem(direction=...)`の最大化目的を`+1.0`に設定します。
MOEA/Dは全行を最小化フレーム`-f * direction`へ変換するため、ideal pointは常にこのフレームでの各目的の最小値になり、置換も小さいスカラー化値を好みます。
既定の`IndividualBased`と`GenerationBased`では予測値もideal pointに入り、元には戻りません。
制約付き問題では、有限で実行可能な行（`cv <= 0`）だけがideal pointを更新します。実行不可能な行はideal pointを変えず、実行可能行が現れるまでideal pointは未設定です。
置換は実行可能性優先です。実行可能な子は実行不可能な現行解に勝ち、実行不可能同士は小さい`cv`で比べ、実行可能同士はスカラー化スコアで比べて同値なら現行解を置き換えます。
行の比較は`comparator`引数を使わず、`MOEAD`がこのルールを直接実装します。

### 実行時のガードとライフサイクル

- **完全バッチと`SteadyState`の拒否**：`MOEAD`は`_allows_concurrent_asks = False`と`_requires_complete_batch = True`を設定します。`sl.strategy.SteadyState`は拒否され、`completion="partial_allowed"`の戦略もランタイム作成時に拒否されます。`IndividualBased`や`PreSelection`のような戦略からの部分評価フィードバックは、子が`subproblem`列を持つため受け付けます。
- **`on_population_change`**：ステップ外で行が変わった場合（島の移住や個体群編集など）、`on_population_change(population, removed, added)`がsubproblemから解への対応を再構築し、ideal pointを保ち、削除された対応先IDを追加されたIDまたは残存IDへ付け替えます。対応が未初期化なら、個体群の行数が重み数と一致するときに作成されます。
- **実行中の分解変更**：`decomposition`は実行中パラメータで、`ReplaceComponent`ではなく`SetParameter`で更新します。変更しても近傍、ideal point、subproblem対応は保たれ、無効な分解は確定点で原子的に拒否されます。

```python
import saealib as sl


def switch_decomposition(runtime):
    runtime.request(
        sl.SetParameter(
            "strategy.algorithm",
            "decomposition",
            sl.decomposition.PBI(theta=4.0),
        )
    )
```

- **独自分解をプリセットへ保存**：独自の`sl.decomposition.Decomposition`サブクラスは、`sl.save_preset()`が名前を書き出し`sl.load_preset()`が再構築できるよう、事前に`@sl.register(...)`で登録します。

```python
import numpy as np
import saealib as sl


@sl.register("decomposition.SquaredDeviation")
class SquaredDeviation(sl.decomposition.Decomposition):
    def aggregate(self, f, weights, ideal_point):
        f = np.asarray(f, dtype=float)
        w = np.asarray(weights, dtype=float)
        z = np.asarray(ideal_point, dtype=float)
        return ((f - z) ** 2) @ w


def save_custom_decomposition(path):
    problem = sl.benchmarks.zdt1(n_var=3)
    weights = np.array([[0.2, 0.8], [0.5, 0.5], [0.8, 0.2]])
    algorithm = sl.algorithm.MOEAD(
        weights,
        sl.algorithm.moead.GeneticVariation(
            sl.crossover.SBX(prob=0.9, eta=15.0),
            sl.mutation.Polynomial(eta=20.0, prob_var=0.3),
        ),
        decomposition=SquaredDeviation(),
        n_neighbors=3,
    )
    optimizer = sl.Optimizer(
        problem,
        strategy=sl.strategy.Direct(algorithm=algorithm),
        initializer=sl.initializer.LHS(3, 3),
        termination=sl.max_fe(36),
    )
    sl.save_preset(optimizer, path)
```

## 原法との差分

- **実行構造**：saealibは初期化と評価を実行側のステップモデルへ畳み込みます。既定（`batch_size=None`）では`MOEAD.ask()`が全subproblemの子を1世代分まとめて作り、`MOEAD.tell()`が評価後のバッチフィードバックを消費するため、新しい解は次の世代まで親になれません。`batch_size`に`[1, n_weights]`の整数を指定すると、全subproblemを無作為な順に1周するスイープを`ask()`ごとに最大`batch_size`個ずつ進め（スイープ末尾のバッチが残りを持ちます）、更新された現行解が次のバッチから親になれます。`batch_size=1`が論文の1subproblemずつの更新にあたります。初期解は適応度順ではなく、作成順（行IDの昇順）でsubproblemに割り当てられます。アルゴリズムはsubproblemから解IDへの対応を保持するため、複数のsubproblemが1つの個体群行を共有でき、個体群は各解を1回だけ持ちます。
- **参照点と実行可能性**：原論文は参照点を問題固有の方法で初期化し、Step 2.3で新しい解からだけ更新します。saealibは置換前に親子を合わせたプールの有限な実行可能行からideal pointを更新し、単調に保ちます。制約付き問題では実行不可能行を除外します。実行可能性優先の置換は制約向けのsaealib拡張です。
- **修復と改善**：原論文のStep 2.2は問題固有の修復・改善ヒューリスティックを適用します。saealibは問題固有の修復を`Optimizer(repair=...)`に任せ、ask出口で切り詰めと丸めを行い、`DifferentialVariation`に省略可能なmutation部品を用意します。`GeneticVariation`は交叉の子0を採用してから突然変異を適用します。
- **外部集団**：原論文はStep 2.5で外部集団`EP`を維持します。`MOEAD`は`EP`を持たず、実行側のアーカイブと`result.pareto_archive`が累積非劣解履歴を提供します。
- **交配と置換の制御**：`neighbor_mating_prob`と`max_replaced`はStep 2.1/2.4を一般化します。`neighbor_mating_prob=1.0`かつ`max_replaced=None`では交配が近傍内に留まり、改善する近傍の現行解をすべて置き換えられるため、元のMOEA/Dの構成に沿います。ただし、論文とは異なり世代ごとにバッチ更新します。`n_neighbors=20`、`neighbor_mating_prob=0.9`、`max_replaced=2`の構成は文書化された差分レシピであり、ここで差分レシピについて原典との等価性は主張しません。`max_replaced`を使う場合、近傍は無作為順ではなく近い順に走査されます。共有行により`len(population) < len(weights)`になった後は、別の`MOEAD`への置換や`n_neighbors`の変更は実行時に拒否されます。
- **近傍の境界条件**：近傍に異なるsubproblemが1つしかない場合、`ask()`は2親を引けるまで異なるsubproblemを親プールへ追加します。小さな近傍サイズでも二親variationを動かすための実装です。
- **目的の正規化**：組み込みの分解は呼び出し側の問題directionと目的スケールを前提とし、`MOEAD`自身は適応的正規化を実装しません。

## パラメータと変種

`weights`は形状`(n_weights, n_obj)`で、`n_weights >= 2`、`n_obj >= 2`、有限な非負要素、正の行ノルムを持ちます。`weights.shape[1]`は問題の目的数と一致しなければなりません。`n_neighbors`は`[1, n_weights]`の整数（既定`20`）なので、重みが20未満のときは明示的に小さい値を渡します。`neighbor_mating_prob`は`(0, 1]`（既定`1.0`）です。`max_replaced`は`None`（無制限、既定）または正の整数で、MOEA/D-DEレシピは`2`を使います。`batch_size`は`None`（1回の`ask()`で全subproblem、既定）または`[1, n_weights]`の整数で、全subproblemを無作為順に1周するスイープを進め、実行中に`SetParameter`で変更できます。小さいバッチにすると新しい解が早く親になれる一方、トレードオフがあります。`max_gen`の1世代が短くなり、サロゲート戦略はより頻繁に学習をやり直し、また`batch_size`は1ステップで並列に評価できる解の上限にもなります。

`GeneticVariation(crossover, mutation)`は2つの子が`crossover`ロールと`mutation`ロールを持つことを検査し、二親交叉（`n_parents == 2`）を要求します。subproblemごとに`crossover.prob`と比較する一様ゲートを1つ引き、ゲートされた行だけをバッチで交叉して子0を採用し、ゲートされなかった行は交叉演算子を呼ばずに親0を複製します。その後に全子へ突然変異を適用します。`DifferentialVariation(mutation=None, *, F=0.5, CR=1.0)`はプールから異なる2親`a`、`b`を引き、`x_subproblem + F * (x_a - x_b)`を作り、強制座標`j_rand`付きの二項交叉を適用し、範囲で切り詰めてから必要なら`mutation`を適用します。`F`と`CR`は検証される実行中パラメータです（`F >= 0`の有限値、`CR`は`[0, 1]`）。

小さな目的行列で試すと分解と置換ルールを素早く確認できます。ZDT1で収束したパレートフロントを得るには、より大きな重み表と評価予算を使ってください。既定の`n_neighbors=20`は重みが20個未満だとsubproblem数を超えるため、`n_neighbors=min(20, n_weights)`かそれより小さい値を渡します。

## 関連

- [文献リファレンス](../references.md)：出典と関連文献の完全な書誌情報
- [sl.decomposition.Decomposition](../concepts/problem_and_ranking/decomposition.md)：分解のインターフェースと組み込みスカラー化
- [sl.crossover.Crossover](../concepts/search_algorithms/crossover.md)：`GeneticVariation`用の交叉演算子
- [sl.mutation.Mutation](../concepts/search_algorithms/mutation.md)：両variation部品用の突然変異演算子
- [sl.strategy.Direct](../concepts/execution_and_evaluation/strategies.md)：評価戦略と完了規則
- [sl.initializer.Initializer](../concepts/execution_and_evaluation/initialization.md)：初期化子と初期個体群サイズ

## 参照

- {py:class}`sl.algorithm.MOEAD`
- {py:class}`sl.algorithm.moead.Variation`
- {py:class}`sl.algorithm.moead.GeneticVariation`
- {py:class}`sl.algorithm.moead.DifferentialVariation`
- {py:class}`sl.decomposition.Decomposition`
- {py:class}`sl.decomposition.Tchebycheff`
- {py:class}`sl.decomposition.WeightedSum`
- {py:class}`sl.decomposition.PBI`
- {cite}`zhang2007moead`
