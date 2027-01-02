---
primary_layer: layer2
related_layers: [layer3]
page_type: concept
---

# Initializer

実行の開始時に、`Optimizer`は初期候補行の{term}`提案 <propose>`を`sl.initializer.Initializer`へ委譲します。
サンプリング方法を変える場合は、`Optimizer(problem, initializer=...)`に別のInitializerを渡します。

## Initializerの役割

`sl.initializer.Initializer`の実装境界は次のとおりです。

```python
initial_candidates(
    population,
    archive,
    *,
    limit,
) -> Population
```

Initializerは候補行を返すだけです。評価や評価回数の計上は行いません。Runtimeがステップ0で目的値を持たない行を修復し、1つの計画で評価します。その後、解決済みの比較器でArchiveを順位付けして、その先頭を初期Populationとして保持します。
`limit`はステップがハード評価予算に追加できる行数、ハード予算がなければ`None`です。組み込みInitializerは最大`min(n_init_archive, limit)`件の候補を生成します。
戦略のプランナーが`sl.evaluation_planner.Repeated(k)`なら、初期候補も1件につき`k`回評価します。このとき`limit`は予算を`k`で割った値になり、`k * n_init_population`に満たないハード予算は実行の開始前にエラーになります。

コンポーネントはステップ0のカウンターを`self.progress`として読みます。

## 組み込みInitializer

| クラス | サンプリング方法 |
|---|---|
| `sl.initializer.Genome` | `Problem.space.sample()`で{term}`Genome <genome>`を生成し検証する |
| `sl.initializer.LHS` | ベクトル`x`形式で`scipy.stats.qmc.LatinHypercube`を使う |
| `sl.initializer.Random` | ベクトル`x`形式で`rng.uniform`を使う |
| `sl.initializer.Sobol` | ベクトル`x`形式で`scipy.stats.qmc.Sobol(scramble=True)`を使う |

4クラスともコンストラクタ`(n_init_archive, n_init_population, seed=None)`を共有します。
ベクトル用の3クラスは境界の間をサンプリングするため、有限の境界が必要です。有限でない下限または上限を持つ変数があると、最初の評価前に`ValidationError`を送出します。`sl.initializer.Genome`が有限の境界を必要とするのは、空間の`sample()`が境界の間を引く場合だけです。有限の境界を与えるか、境界の間をサンプリングしない独自の初期化子を使ってください。
ベクトル用Initializerは候補をPopulationの`x`列に書き込み、`sl.initializer.Genome`は問題の`SearchSpace`を通じて`genome`に書き込みます。
ランキング後のArchiveとPopulationのサイズはRuntimeが適用し、上位候補を残すために`n_init_population`を使います。
小さい離散空間では、丸めた結果、複数の候補が同じ行になることがあります。Archiveはその行を1つだけ保存し、評価済みの重複した候補が`n_init_population`に届くまで初期Populationを埋めます。
`n_init_archive`と`n_init_population`は初期化ステップの数だけを決めます。それ以降の世代はアルゴリズム自身の実行中パラメータ`population_size`（`sl.algorithm.GA`では省略可能な正の整数で、`SetParameter`または`sl.controller.ParameterSchedule`で変更できます）に従うため、初期の行数と実行中の大きさは別々に設定できます。

## Runtimeによる初期行の扱い

目的値を持たない行は、評価の前に修復されます。`Optimizer(repair=...)`の部品を1回適用した後、境界へ切り詰め、整数変数とカテゴリ変数を丸めます。
`InitialEvaluationStartEvent.candidates_x`には修復後の値が入ります。ベクトルでないGenomeは変更しません。

`f`を持つ行は評価せず、そのまま保存します。Runtimeはこれらの行を先に検査します。検査の内容は、`initial_candidates()`が返した行でも、`archive`へ直接書き込んだ行でも同じです。`archive`へ書き込んだ行が初期Populationに入るのは、`initial_candidates()`が1行以上を返した場合だけです。

| 保存済みの行 | 結果 |
|---|---|
| 境界の外にある | `in_bounds`を`False`にしてArchiveに残し、該当する行数を`RuntimeWarning`で1回知らせる |
| 整数変数が小数、カテゴリ変数が未知のコード、または値がNaNか無限大 | 評価の前に`ValidationError` |
| 制約付き問題で`g`がない、または`g`にNaNがある | 評価の前に`ValidationError` |
| すべての行が境界の外にあり、評価する行も残っていない | `ValidationError`。`f`のない候補を加えるか、境界を広げる。`n_init_population=0`の場合はエラーにならず、これらの行だけで実行を始める |

### `in_bounds`列

Runtimeは、メインのArchiveに入るすべての行について真偽値の列`in_bounds`を計算します。コンポーネントはこの列を読めますが、宣言はできません。戦略やInitializerを呼び出すたびにRuntimeが列を計算し直すため、コンポーネントが値を書き込んでも反映されません。
サロゲートモデルはArchiveのすべての行で学習します。`in_bounds`が`False`の行は初期PopulationにもParetoアーカイブにも入らず、`Result`、履歴の`best_f`、組み込みの獲得関数が使う最良値の対象にもなりません。
`ask()`が返した候補は評価の前に実行側が修復して切り詰めるため、通常はアルゴリズムの提案から境界外の行は入りません。移住や独自戦略などから境界外の行が実行中に入った場合は同じ印が付き、実行ごとに1回だけ警告します。
最良の行を探す獲得関数や学習データを自作する場合は、`archive.get_array("in_bounds")`で行を絞ってください。

## 独自Initializerの実装方法

独自のサンプリング方式を追加する場合は、`sl.initializer.Initializer`を継承して`initial_candidates()`を実装します。
引数の`population`と同じスキーマの`Population`を返します。例えば`population.empty_like(capacity=...)`を作り、`extend({"x": rows})`します。
削除された0.1.0の`initialize(provider, problem)`フックだけを定義したサブクラスは、組み込みInitializerのサブクラスも含め、実行が初期候補を求めるときに`initial_candidates(population, archive, *, limit)`を案内する`NotImplementedError`を送出します。
他の引数の`initialize()`ヘルパーは継承した`initial_candidates()`を置き換えず、`initial_candidates()`を実装したサブクラスは削除されたフックも定義している場合でもその実装を使います。

```python
import numpy as np
import saealib as sl


class StoredSolutions(sl.initializer.Initializer):
    """Start a run from stored decision vectors."""

    def __init__(self, x: np.ndarray) -> None:
        self.x = np.array(x, dtype=np.float64, copy=True)

    def initial_candidates(self, population, archive, *, limit):
        rows = self.x if limit is None else self.x[:limit]
        candidates = population.empty_like(capacity=len(rows))
        candidates.extend({"x": rows})
        return candidates
```

評価済みの解を再利用するには、目的値を`f`として渡します。制約付き問題では、生の制約値も`g`として渡します。

```python
import numpy as np
import saealib as sl


class EvaluatedSolutions(sl.initializer.Initializer):
    """Start a run from solutions with known values."""

    def __init__(self, x: np.ndarray, f: np.ndarray) -> None:
        self.x = np.array(x, dtype=np.float64)
        self.f = np.array(f, dtype=np.float64).reshape(len(self.x), -1)

    def initial_candidates(self, population, archive, *, limit):
        columns = {"x": self.x, "f": self.f}
        if self.problem.n_constraints:
            evaluate = self.problem.evaluate_constraints
            columns["g"] = np.array([evaluate(row) for row in self.x])
        candidates = population.empty_like(capacity=len(self.x))
        candidates.extend(columns)
        return candidates
```

保存済みの行と新しい行を混ぜるには、これから評価する行の`f`をNaNにします。
`g`の渡し忘れを検出できるのは、`population.empty_like()`で作った`Population`です。独自のスキーマで`g`の既定値を`0`などにした`Population`では、渡し忘れと本当の値を区別できず、エラーになりません。

初期評価の開始と終了は`CallbackManager`の`InitialEvaluationStartEvent`と`InitialEvaluationEndEvent`で観測できます。
ベクトルでないGenomeを`x`配列へ変換せず、初期提案を通じて候補IDとGenomeを保ちます。

Initializerは`Optimizer`コンストラクタで選択します。

```python
import saealib as sl

problem = sl.Problem(
    lambda x: float(sum(v * v for v in x)),
    dim=2,
    n_obj=1,
    direction=[-1.0],
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
)
optimizer = sl.Optimizer(
    problem,
    initializer=sl.initializer.LHS(8, 4),
    termination=sl.max_fe(16),
)
```

## 関連コンポーネント

- [OptimizationState](../observation_and_state/optimization_state.md)：各ステップ後に{term}`公開 <publication>`される状態
- [Population](../observation_and_state/population.md)：`Population`/`Archive`/`ParetoArchive`の{term}`コレクション <collection>`
- [sl.evaluator.Evaluator](evaluation.md)：初期候補を評価します
- [CallbackManager](../observation_and_state/callbacks.md)：`InitialEvaluationStartEvent`/`InitialEvaluationEndEvent`の{term}`観測 <observation>`
- [sl.comparator.Comparator](../problem_and_ranking/comparators.md)：初期Archiveを順位付けします

## 参照

- {py:class}`sl.initializer.Initializer`
- {py:class}`saealib.initializer.Genome`
- {py:class}`saealib.initializer.LHS`
- {py:class}`saealib.initializer.Random`
- {py:class}`saealib.initializer.Sobol`
