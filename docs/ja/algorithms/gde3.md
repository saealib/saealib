---
primary_layer: layer2
related_layers: []
page_type: concept
---

# GDE3（Generalized Differential Evolution 3）

GDE3は、貪欲な1対1の置き換えをパレート支配による置き換えに変え、非優越な追加の子を生存選択が集団を切り詰めるまで残す多目的の差分進化構成です。
saealibでは`sl.algorithm.GDE3`が`sl.algorithm.DE`の薄いサブクラスで、支配置き換えを固定し、通常のDE/rand/1/binのドナーと交叉の既定値を用意します。

## 概要

GDE3の各世代は、各ターゲット・ベクトルについてDE/rand/1/binの試料の子を1つ作ります。試料の子は、比較器の実現可能性の段の下でターゲットをパレート支配するときだけターゲットを置き換え、支配された子は捨てます。子とターゲットが互いに非優越、つまり目的値が等しい場合も含めて非優越なら、両方の行をプールに残し、追加の子を親の位置の後ろに置きます。プールが目標集団サイズより大きい場合、生存選択が切り詰めます。既定の多目的比較器（`n_obj > 1`では`sl.comparator.NSGA2`）では、`sl.survivor_selection.Truncation`が非優越ランクと混雑度距離で選びます{cite}`deb2002nsga2`。

## 擬似コード

```{prf:algorithm} GDE3
:label: alg-gde3

**Inputs** 目的関数と制約、初期集団$P_0$、目標サイズ$N$、倍率$F$、交叉率$CR$
**Output** 終了条件を満たしたときの集団

1. 初期集団を評価し、実行の比較器で行を順位付けする
2. 各世代で、各ターゲット行についてDE/rand/1/binの試料の子を1つ作る
3. すべての試料の子を評価する
4. 各ターゲットと子の組について、実現可能性の段、次に厳密なパレート支配を比較する
5. 子が支配するならターゲットを置き換え、ターゲットが支配するなら子を捨て、どちらも支配しなければ両方の行を残す
6. 置き換え後のプールが$N$行より多ければ、`survivor_selection`で$N$個の生存者を選ぶ
7. 終了条件まで繰り返す
```

## フローチャート

```{mermaid}
flowchart TD
    INIT["Initializer<br/>Generate and evaluate initial population P0<br/>(L1)"] --> GEN
    subgraph GEN["One generation (sl.strategy.Direct.step)"]
        direction TB
        ASK["GDE3.ask()<br/>RandomBase -> Midpoint repair if configured -> Binomial crossover<br/>(L2)"] --> EVAL["True evaluation of trial children<br/>(L3)"]
        EVAL --> TELL["GDE3.tell()<br/>DominanceReplacement -> archive update -> overflow Truncation<br/>(L4-L6)"]
    end
    GEN --> TERM{"Termination condition<br/>reached?"}
    TERM -- "Not yet (L7)" --> GEN
    TERM -- "Reached" --> RESULT(["Final population and Pareto front"])
```

## saealibでの構成

| 役割 | saealibでの実装 | 対応ステップ |
|---|---|---|
| 探索アルゴリズム本体 | `sl.algorithm.GDE3`（`ask()`でDE/rand/1/binの子を作り、`tell()`で支配置き換えと溢れ時の選択を行う） | L2-L6 |
| 基底の方針 | 既定は`sl.algorithm.de.RandomBase()`。別の`Base`を`base=`で渡せる | L2 |
| 交叉 | 既定は`sl.crossover.Binomial(rate=0.9)`。別の親2・子1の交叉を`crossover=`で渡せる | L2 |
| パラメータ制御 | `control=`に`JDEControl`、`JADEControl`、`SHADEControl`、`CoDEControl`、`SaDEControl`。`None`なら固定`F`と交叉率を使う | L2 |
| 置き換え | `GDE3`が`sl.algorithm.de.DominanceReplacement()`に固定する | L4-L5 |
| 生存選択 | 既定は`sl.survivor_selection.Truncation()`。プールが目標サイズを超えたときだけ適用する | L6 |
| ドナー修復 | 交叉前の任意の`mutant_repair=` | L2 |
| 評価戦略 | `sl.strategy.Direct`（サロゲートを使わない） | L3 |

```python
import saealib as sl

problem = sl.benchmarks.zdt1(n_var=4)
gde3 = sl.algorithm.GDE3(
    F=0.5,
    crossover=sl.crossover.Binomial(rate=0.9),
)
result = sl.minimize(
    problem,
    strategy=sl.strategy.Direct(algorithm=gde3),
    max_fe=48,
    pop_size=8,
    seed=0,
)
_, pareto_f = result.front()
print(result.fe, len(pareto_f))
```

多目的問題の既定比較器は`sl.comparator.NSGA2`なので、生存選択は追加の比較器引数なしで非優越ランクと混雑度距離を使います。

## 原法との差分

- **厳密なパレート支配の置き換え**：子は、比較器の実現可能性の段の中でターゲットを厳密にパレート支配するときだけターゲットを置き換えます。目的値が等しい場合は互いに非優越なので両方の行をプールに残し、超過分は生存選択が解決します。支配された子は捨てます。
- **実現可能性の段を先に比較**：実行不可能な下位の段の行は、パレート判定で実行可能なターゲットを置き換えません。制約と最大化は、生の目的値ではなく実行の比較器と制約規則で判定します。
- **溢れたときだけの生存選択**：`GDE3`は残るターゲットの親位置を保ち、非優越な追加の子をその後ろへ追加します。`survivor_selection`は結果のプールが目標サイズより大きいときだけ呼ばれ、プールが親子の固定レイアウトではなく置き換え結果なので`first_child=None`を渡します。
- **GDE3固有の引数**：`GDE3`は`replacement=DominanceReplacement()`を固定します。`parent_selection`、`mutation`、`replacement`引数はなく、ほかのキーワード引数は`DE`と同じです。
- **整数・カテゴリ変数**：整数変数は連続値として変化させてask出口で丸め、カテゴリ変数を含む問題は拒否します。

## パラメータと変種

`sl.algorithm.GDE3(base=None, n_differences=1, crossover=None, *, F=None, control=None, survivor_selection=None, mutant_repair=None, replaced_archive=0, population_size=None)`。

| パラメータ | 既定値 | 動作 |
|---|---|---|
| `base` | `RandomBase()` | ドナー方針。既定が`DE/rand/1`の部分になる |
| `n_differences` | `1` | 差分対の数 |
| `crossover` | `Binomial()` | 親2・子1の交叉。既定が`bin`の部分になる |
| `F` | `None`（制御なしでは`0.5`になる） | 有限で非負の固定倍率。`control`と一緒には指定しない |
| `control` | `None` | 適応パラメータ制御。固定`F`や固定の交叉率`rate`とは併用できない |
| `survivor_selection` | `Truncation()` | 支配置き換えのプールが目標サイズを超えたときに切り詰める |
| `mutant_repair` | `None` | 交叉前にドナーへ適用する`MutantRepair`または`sl.repair.Repair` |
| `replaced_archive` | `0` | 置き換え親として保つ非負の割合。厳密な改善と容量の規則は`DE`と同じ |
| `population_size` | `None` | 省略可能な正の整数の実行中集団サイズ。増加はコミットポイントで拒否し（既定は警告、`on_rejection="stop"`は送出）、実行不可能な縮小も拒否し、残る行は`tell()`で切り詰める |

修復は[差分進化](differential_evolution.md)と同じ順序です。基底のドナー、交叉前の任意の`mutant_repair`、交叉、そして最外の`ask()`出口で1回だけの最適化の`repair=`部品と最終的な切り詰め・丸めの順です。`GDE3`は置き換え方針を`DominanceReplacement`に固定します。支配置き換えを独自の割り当てや変種と混ぜる場合は`sl.algorithm.EnsembleDE(..., replacement=sl.algorithm.de.DominanceReplacement())`を構成しますが、`EnsembleDE`はターゲットごとに最良の1子だけを残し、非優越な子をすべて残すわけではありません。

## 関連

- [APIリファレンス：アルゴリズム](../api/algorithms.md)
- [差分進化（DE）](differential_evolution.md)：共有のDE部品、ドナー方針、交叉、修復順序、サイズ、GAとDEの部品の違い
- [sl.algorithm.Algorithm](../concepts/search_algorithms/algorithm.md)：`ask()`/`tell()`ロールと共通の修復・サイズ契約
- [Comparator](../concepts/problem_and_ranking/comparators.md)：`sl.comparator.NSGA2`、`sl.comparator.Pareto`、制約規則
- [NonDominatedSorting](../concepts/problem_and_ranking/nondominated_sorting.md)：既定の比較器が使う非優越ランキング
- [sl.survivor_selection.SurvivorSelection](../concepts/search_algorithms/survivor_selection.md)：溢れ時の選択と`first_child`の扱い
- [sl.crossover.Crossover](../concepts/search_algorithms/crossover.md)：`sl.crossover.Binomial`とほかの1子交叉

## 参照

- {py:class}`sl.algorithm.GDE3`
- {py:class}`sl.algorithm.de.DominanceReplacement`
- {py:class}`sl.algorithm.de.OneToOneReplacement`
- {py:class}`sl.algorithm.de.RandomBase`
- {py:class}`sl.crossover.Binomial`
- {py:class}`sl.survivor_selection.Truncation`
- [文献リファレンス](../references.md)
