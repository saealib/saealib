---
primary_layer: layer2
related_layers: [layer3]
page_type: concept
---

# Initializer

実行の開始時に、`Optimizer`は初期候補行の提案を`Initializer`へ委譲します。
サンプリング方法を変える場合は、`Optimizer(problem, initializer=...)`に別のInitializerを渡します。

## Initializerの役割

`Initializer`の実装境界は次のとおりです。

```python
initial_candidates(
    population,
    archive,
    *,
    progress,
    limit,
) -> Population
```

Initializerは候補行を返すだけです。評価や評価回数の計上は行いません。Runtimeがステップ0で目的値を持たない行を1つの計画で評価し、解決済みの比較器でArchiveを順位付けして、その先頭を初期Populationとして保持します。
`limit`はステップがハード評価予算に追加できる行数、ハード予算がなければ`None`です。組み込みInitializerは最大`min(n_init_archive, limit)`件の候補を生成します。

`progress`はステップ0のカウンターを`Progress`として渡します。

## 組み込みInitializer

| クラス | サンプリング方法 |
|---|---|
| `GenomeInitializer` | `Problem.space.sample()`でGenomeを生成し検証する |
| `LHSInitializer` | ベクトル`x`形式で`scipy.stats.qmc.LatinHypercube`を使う |
| `RandomInitializer` | ベクトル`x`形式で`rng.uniform`を使う |
| `SobolInitializer` | ベクトル`x`形式で`scipy.stats.qmc.Sobol(scramble=True)`を使う |

4クラスともコンストラクタ`(n_init_archive, n_init_population, seed=None)`を共有します。
ベクトル用Initializerは候補をPopulationの`x`列に書き込み、`GenomeInitializer`は問題の`SearchSpace`を通じて`genome`に書き込みます。
ランキング後のArchiveとPopulationのサイズはRuntimeが適用し、上位候補を残すために`n_init_population`を使います。

## 独自Initializerの実装方法

独自のサンプリング方式を追加する場合は、`Initializer`を継承して`initial_candidates()`を実装します。
引数の`population`と同じスキーマの`Population`を返します。例えば`population.empty_like(capacity=...)`を作り、`extend({"x": rows})`します。

```python
import numpy as np
from saealib import Initializer


class StoredSolutions(Initializer):
    """Start a run from stored decision vectors."""

    def __init__(self, x: np.ndarray) -> None:
        self.x = np.array(x, dtype=np.float64, copy=True)

    def initial_candidates(self, population, archive, *, progress, limit):
        rows = self.x if limit is None else self.x[:limit]
        candidates = population.empty_like(capacity=len(rows))
        candidates.extend({"x": rows})
        return candidates
```

返す行はRuntimeが評価するため、再度評価してはならない候補はあらかじめ目的値を持たせられます。その場合Runtimeは評価を計上せずにArchiveへ記録します。

初期評価の開始と終了は`CallbackManager`の`InitialEvaluationStartEvent`と`InitialEvaluationEndEvent`で観測できます。
ベクトルでないGenomeを`x`配列へ変換せず、初期提案を通じて候補IDとGenomeを保ちます。

Initializerは`Optimizer`コンストラクタで選択します。

```python
from saealib import LHSInitializer, Optimizer, Problem, max_fe

problem = Problem(
    lambda x: float(sum(v * v for v in x)),
    dim=2,
    n_obj=1,
    direction=[-1.0],
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
)
optimizer = Optimizer(
    problem,
    initializer=LHSInitializer(8, 4),
    termination=max_fe(16),
)
```

## 関連コンポーネント

- [OptimizationState](../observation_and_state/optimization_state.md)：各ステップ後に公開される状態
- [Population](../observation_and_state/population.md)：`Population`/`Archive`/`ParetoArchive`のコレクション
- [Evaluator](evaluation.md)：初期候補を評価します
- [CallbackManager](../observation_and_state/callbacks.md)：`InitialEvaluationStartEvent`/`InitialEvaluationEndEvent`の観測
- [Comparator](../problem_and_ranking/comparators.md)：初期Archiveを順位付けします

## 参照

- {py:class}`saealib.Initializer`
- {py:class}`saealib.GenomeInitializer`
- {py:class}`saealib.LHSInitializer`
- {py:class}`saealib.RandomInitializer`
- {py:class}`saealib.SobolInitializer`
