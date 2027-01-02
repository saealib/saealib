---
primary_layer: cross
related_layers: [layer1, layer2, layer3, layer4]
page_type: guide
---

# 移行ガイド

このページは、saealib 0.1.0から0.2.0b1へ移行するための手引きです。以前の0.2.0開発スナップショットで使われた名前の対応表も末尾に残しています。

新しい環境では、まずこのベータをバージョン固定でインストールします。バージョンを固定すれば`--pre`なしで入ります：`pip install "saealib==0.2.0b1"`。既存の0.1.0インストールは`pip install --upgrade "saealib==0.2.0b1"`でアップグレードします。バージョンを固定しない`pip install --pre saealib`と`pip install --upgrade --pre saealib`は最新の対象プレリリースを追いますが、`--pre`は依存関係のプレリリースも許可します。執筆時点では安定版の`scipy 1.18.1`ではなく`scipy 2.0.0rc1`が選ばれました。0.1.0がすでに入っている環境で`--upgrade`を付けずに`pip install --pre saealib`を実行すると、要件をすでに満たす0.1.0が残ることもあります。

0.2.0ではPython 3.10のサポートを終了します（Python 3.10は2026年10月にEOL）。0.2.0はPython 3.11から3.15までをサポートするため、Python 3.10の利用者は0.1.0にとどまってください。

0.2.0b1は破壊的な変更を含むリリースです。0.1.0のパイプラインとステージによる組み立てを、コンポーネントの役割、コンストラクターで構成する`Optimizer`、コミットポイントで変更を反映する`Runtime`に置き換えます。コンポーネントはルートパッケージから種類別モジュールに移り、`import saealib as sl`を使って参照します。たとえば`sl.GA`は`sl.algorithm.GA`に、`sl.CrossoverSBX`は`sl.crossover.SBX`に、`sl.RBFSurrogate`は`sl.surrogate.RBF`になります。入口、イベント、コマンド、問題定義、終了条件、例外はルートに残ります。共有フレームワーク型は`saealib.core`（例：`sl.core.OptimizationState`）、評価器のインターフェース型は`saealib.evaluator`（例：`sl.evaluator.EvaluationResult`）、トランジション型は`saealib.transition`にあります。廃止されたPython名に動作するエイリアスはありません。

## 高レベルAPIから始める

通常の問題では`minimize()`と`maximize()`の呼び出し方は変わりません。0.1.0のREADMEクイックスタートは0.2.0b1でもそのまま実行できますが、同じシードの結果は変わります。[エラーにならずに変わること](#changes-without-error)を参照してください。

```python
import numpy as np
from saealib import minimize


def sphere(x):
    return np.sum(x**2)


result = minimize(
    sphere,
    dim=5,
    lb=[-5.0] * 5,
    ub=[5.0] * 5,
    max_fe=500,
    seed=0,
)

print(result.x, result.f)
```

`history_channels=`は`record=`に置き換えます。`max_fe`はステップの合間に確認する緩い上限で、始まったステップはそれを超えることがあり、初期候補が`max_fe`より多い場合もすべての初期候補を評価します。決して超えない厳密な上限には`Problem.hard_max_fe`を設定します。0.1.0では`saealib.FidelityEvaluation`と`saealib.FidelityPromotion`がルートと`saealib.policies`から公開されていました。現在は`sl.evaluation_planner.Fidelity`と`sl.evaluation_planner.FidelityPromotion`で、importはできますが、それらを含む構成は実行前に`ConfigurationError`（`fidelity_planner_unavailable`）で拒否されます。置き換えまでは独自の`sl.evaluation_planner.EvaluationPlanner`を使います。

## OptimizerとRuntime

`Optimizer`はコンポーネントをコンストラクター引数で受け取り、`create_runtime()`が実行の設定を受け取ります。これらをオプティマイザーに設定していた0.1.0のメソッドは削除されました。`strategy`、`algorithm`、`surrogate`、`acquisition`、`initializer`、`termination`、`comparator`、`repair`、`violation_aggregator`、`shared`を`Optimizer(...)`に渡し、`create_runtime(seed=..., evaluator=..., record=...)`でRuntimeを作り、`runtime.result()`で結果を読みます。保存済みプリセットの書き出しには`saealib.save_preset(optimizer, path)`を使います。読み込みは`sl.load_preset(preset)`で得た引数を`Optimizer(...)`に渡し、問題ファイルには`Optimizer.from_problem_file(path, preset=...)`を使います。次の表は削除された0.1.0の各メソッドを対応付けます。

| 0.1.0のメソッド | 0.2.0b1での置き換え |
|---|---|
| `set_algorithm()`、`set_surrogate_manager()`、`set_acquisition()`、`set_strategy()`、`set_initializer()`、`set_termination()` | コンポーネントを`Optimizer(...)`に渡します：`strategy=`、`algorithm=`、`surrogate=`、`acquisition=`、`initializer=`、`termination=` |
| `set_surrogate(surrogate, n_neighbors=50)` | `Optimizer(..., surrogate=sl.surrogate.manager.Local(surrogate, training_set=sl.surrogate.training_set.KNNObjective(n_neighbors=n_neighbors)), acquisition=sl.acquisition.MeanPrediction())`。0.1.0ではこのメソッドが`LocalSurrogateManager`と`MeanPrediction`の両方を設定していました。 |
| `set_evaluation_planner(planner)` | 戦略のコンストラクターに`evaluation_planner=planner`を渡します |
| `set_feedback_builder(builder)` | 戦略のコンストラクターに`feedback=builder`を渡します |
| `set_seed(seed)` | `optimizer.create_runtime(seed=seed)` |
| `set_evaluator(evaluator)` | `optimizer.create_runtime(evaluator=evaluator)` |
| `set_history(tables)` | `optimizer.create_runtime(record=tables)` |
| `set_async_evaluation_scheduler(scheduler)` | 補充対応の戦略と`sl.evaluator.Async`を使います。例：`Optimizer(problem, strategy=sl.strategy.SteadyState(...)).create_runtime(evaluator=sl.evaluator.Async(sl.evaluator.Serial(), max_workers=..., max_pending=...))`。補充対応の`sl.strategy.SteadyState`は、保留中のaskが1つしかないアルゴリズムや作業中の個体群の全行を更新するアルゴリズム（`PSO`など）を拒否します。拒否の文は、提案を待ってそのようなアルゴリズムを実行できる`sl.strategy.Direct()`を示します。`sl.strategy.Direct()`と`sl.evaluator.Async(...)`を組み合わせます |
| `set_preset(preset)` | `sl.load_preset(preset)`は`Optimizer(...)`のキーワード引数（トップレベルのoptimizerプリセットでは`{"optimizer": ...}`）を返します。問題ファイルには`Optimizer.from_problem_file(path, preset=...)`を使います |
| `save_preset()` | `saealib.save_preset(optimizer, path)` |
| `set_instance_name(name)` | 削除。置き換えはありません |
| `run()`、`iterate()` | `create_runtime()`で作ったRuntimeの`runtime.run()`、`runtime.iterate()`、`runtime.step()` |
| `run_from()`、`iterate_from()` | チェックポイントの保存と再開とともに削除。新しい実行は`runtime.run()`または`runtime.iterate()`で始めます |
| `resolve_defaults()` | 削除。`create_runtime()`が既定値を埋めて構成を準備し、`Optimizer.validate()`と`diagnose()`が結果を報告します |

たとえば`optimizer.create_runtime(seed=0, evaluator=sl.evaluator.Serial(), record=["summary", "evaluation"])`が`set_seed(0)`、`set_evaluator(SerialEvaluator())`、`set_history(["summary", "evaluation"])`を置き換えます。

変更前（0.1.0）:

```python
import numpy as np
from saealib import (
    GA,
    IndividualBasedStrategy,
    MeanPrediction,
    Optimizer,
    Problem,
    Termination,
    max_fe,
)
from saealib.operators import (
    CrossoverBLXAlpha,
    MutationUniform,
    SequentialSelection,
    TruncationSelection,
)
from saealib.surrogate import GaussianKernel, LocalSurrogateManager, RBFSurrogate

problem = Problem(
    lambda x: np.sum(x**2),
    dim=3,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-5.0] * 3,
    ub=[5.0] * 3,
)
optimizer = (
    Optimizer(problem, seed=0)
    .set_algorithm(
        GA(
            crossover=CrossoverBLXAlpha(0.7, 0.4),
            mutation=MutationUniform(0.3),
            parent_selection=SequentialSelection(),
            survivor_selection=TruncationSelection(),
        )
    )
    .set_surrogate_manager(
        LocalSurrogateManager(RBFSurrogate(kernel=GaussianKernel()))
    )
    .set_acquisition(MeanPrediction())
    .set_strategy(IndividualBasedStrategy(evaluation_ratio=0.1))
    .set_termination(Termination(max_fe(500)))
)
state = optimizer.run()
```

変更後（0.2.0b1）:

```python
import numpy as np
import saealib as sl

problem = sl.Problem(
    lambda x: np.sum(x**2),
    dim=3,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-5.0] * 3,
    ub=[5.0] * 3,
)
optimizer = sl.Optimizer(
    problem,
    algorithm=sl.algorithm.GA(
        crossover=sl.crossover.BLXAlpha(prob=0.7, alpha=0.4),
        mutation=sl.mutation.Uniform(prob=0.3),
        parent_selection=sl.parent_selection.Sequential(),
        survivor_selection=sl.survivor_selection.Truncation(),
    ),
    surrogate=sl.surrogate.manager.Local(
        sl.surrogate.RBF(kernel=sl.surrogate.rbf_kernel.Gaussian())
    ),
    acquisition=sl.acquisition.MeanPrediction(),
    strategy=sl.strategy.IndividualBased(evaluation_ratio=0.1),
    termination=sl.Termination(sl.max_fe(500)),
)
with optimizer.create_runtime(seed=0) as runtime:
    state = runtime.run()
    result = runtime.result()
print(result.fe, result.x, result.f)
```

`runtime.run()`は最後の観測を返し、`runtime.iterate()`は進行する各観測を順に返し、`runtime.step()`は1ステップ進めます。コンポーネントやパラメータの変更は`runtime.request(...)`、`runtime.optimizer.pending`、または`runtime.add_controller(...)`で登録したコントローラーで行い、次のコミットポイントで反映されます。

## 0.1.0のモジュールパス

次の0.1.0のパスは変更または削除されました。モジュールが残ると書いた行以外は、0.2.0b1ではimportできません。4つの0.1.0の親パス`saealib.operators`、`saealib.policies`、`saealib.execution.initializer`、`saealib.execution.evaluator`はimport finderに登録されているため、保存済みプリセットが使う61個の0.1.0クラスパスを含め、これらの下のパスをimportすると現在の公開移動先を示す`ModuleNotFoundError`になります。表にあるその他の0.1.0だけのモジュールパスは登録されておらず、移動先を示さない通常の`ModuleNotFoundError`になります。表の現在のパスを使ってください。このページの後半の表は、`saealib.acquisition`、`saealib.callback`、`saealib.surrogate`、`saealib.comparators`、`saealib.strategies`、`saealib.operators`の中の0.1.0の名前も扱います。

| 0.1.0のパス | 現在のパス |
|---|---|
| `saealib.optimizer` | `saealib.Optimizer`、`saealib.execution.optimizer` |
| `saealib.policies` | `saealib.evaluation_planner`、`saealib.feedback` |
| `saealib.policies.evaluation` | `saealib.evaluation_planner` |
| `saealib.policies.feedback` | `saealib.feedback` |
| `saealib.stages`、`saealib.pipeline` | 削除。コンポーネントの役割、戦略、コントローラー、トランジション、`Runtime`を使います |
| `saealib.context` | `saealib.core.OptimizationState`（`Result.ctx`もあります） |
| `saealib.defaults` | `saealib.load_preset`、`saealib.save_preset`。同梱プリセットは内部実装です |
| `saealib.operators` | `saealib.crossover`、`saealib.mutation`、`saealib.parent_selection`、`saealib.survivor_selection`、`saealib.algorithm`、`saealib.repair` |
| `saealib.operators.crossover`、`deap_crossover`、`pymoo_crossover` | `saealib.crossover` |
| `saealib.operators.mutation`、`deap_mutation`、`pymoo_mutation`、`representation` | `saealib.mutation` |
| `saealib.operators.selection` | `saealib.parent_selection`、`saealib.survivor_selection` |
| `saealib.operators.dedup` | `saealib.algorithm` |
| `saealib.operators.repair` | `saealib.repair` |
| `saealib.islands` | `saealib.execution.Islands`（`saealib.Islands`もあります） |
| `saealib.profiles`、`saealib.profiles.vector` | 削除。標準のベクトル動作は組み込みになりました |
| `saealib.utils.indicators` | `saealib.indicators`（`saealib.hypervolume`などのルート関数もあります） |
| `saealib.utils.weight_vectors` | `saealib.indicators`、`saealib.uniform_weight_vectors` |
| `saealib.core.contracts`、`saealib.core.compiler`、`saealib.core.state` | 公開をやめました。`saealib.component`の役割と`saealib.core`の共有型を使います |
| `saealib.checkpoint` | モジュールは残りますが、保存と再開には対応しません |

たとえば、`from saealib.operators import CrossoverSBX, MutationPolynomial, SequentialSelection, TruncationSelection`は、`sl.crossover.SBX`、`sl.mutation.Polynomial`、`sl.parent_selection.Sequential`、`sl.survivor_selection.Truncation`に置き換えます。

## 0.1.0からのその他のAPI変更

- `ConstraintHandler`、`StaticToleranceHandler`、`EpsilonConstraintHandler`、`GradientRepairHandler`は削除されました。`Problem`に`handler=`、`comparator=`、`eps_cv=`、`eps_obj=`を渡すと、置き換え先を示す`ValidationError`になります。構築後に同じ属性へ代入すること（`problem.comparator = ...`、`problem.eps_cv = ...`、`problem.handler = ...`、`problem.eps_obj = ...`）も`ValidationError`で拒否されます。代わりに`comparator=`、`repair=`、`violation_aggregator=`を`Optimizer(...)`または`minimize()`/`maximize()`へ渡し、`constraint_rule`と`eps_obj`はコンパレーターに設定します。

| 0.1.0 | 0.2.0b1 |
|---|---|
| `ConstraintHandler`、`StaticToleranceHandler` | ハンドラーは省略します。制約が各自の許容幅を持ち（`EqualityConstraint(tolerance=...)`の既定は`1e-4`、以前は`1e-6`）、コンパレーターの規則の`eps_cv`の既定は`0`、以前は`1e-6`です。追加設定は`Optimizer(repair=..., violation_aggregator=..., comparator=...)`で行います |
| `EpsilonConstraintHandler(schedule)` | コンパレーターの`constraint_rule`に`sl.comparator.constraint_rule.FeasibilityFirst(eps_cv=...)`を設定し、`runtime.add_controller()`で`sl.controller.EpsilonSchedule`を登録します。`linear_epsilon_schedule`と`exponential_epsilon_schedule`は残ります。以前の`|h|`と`g`の2乗の集約には、等式の許容幅を保ったまま生の`g`を読む`sl.problem.ViolationAggregator`を使います |
| `GradientRepairHandler()` | `Optimizer(repair=sl.repair.Gradient(...))` |
| `Problem(comparator=..., eps_cv=..., eps_obj=...)` | `Optimizer(comparator=...)`、`minimize(comparator=...)`、または`maximize(comparator=...)`。そのコンパレーターに`constraint_rule`と`eps_obj`を設定します |

- ステージ、パイプライン、グラフ拡張のAPI（`Stage`、`Pipeline`、`Branch`、`Loop`、`Repeat`、`Condition`、`stage_component`、各ステージクラス）は削除されました。`sl.component.Component`を継承し、役割のメソッドを実装します：`Algorithm.ask()`/`tell()`、`OptimizationStrategy.propose()`/`apply_results()`、`Initializer.initial_candidates()`、`Surrogate.fit()`/`predict()`、`AcquisitionFunction.prepare()`/`evaluate()`、`FeedbackBuilder.build()`、`EvaluationPlanner.plan()`、`Repair.repair()`。実行中の変更には`sl.transition`の型と`Runtime`へのリクエストを使います。0.1.0の古い`initialize(self, provider, problem)`フックだけを定義した独自の初期化器は動作しません。そのフックだけを定義している場合、`initialize()`と置き換え先`initial_candidates(population, archive, *, limit) -> Population`を示す`NotImplementedError`になります。`initial_candidates()`を実装してください。
- `IslandModel`は`sl.execution.Islands`（`sl.Islands`もあります）に改名されました。`ThreadPoolEvaluator`は削除されました。`sl.evaluator.Async(sl.evaluator.Serial())`か`sl.evaluator.Joblib`を使います。その他の評価器の名前は、後半の表のとおり`saealib.evaluator`に移ります。
- 評価器は生の`f`と`g`を返します。`EvaluationResult`は`cv`を持たなくなり、実行が`violation_aggregator`で`cv`を導出します。`Problem.evaluate()`は生の目的値を返し、`Problem.evaluate_constraints()`は生の`g`を返します。
- 方向は`Problem.direction`だけです。コンパレーター、獲得関数、`default_comparator`はコンストラクターで`direction`を受け取らなくなりました。実行外の直接呼び出しでは、`sort_population()`、`rank_population()`、`compare_population()`、`prepare()`、`evaluate()`に`direction=`を渡します。`weights`は目的の重要度で、非負です。`weights=[-2.0, 1.0]`は`weights=[2.0, 1.0]`に置き換え、方向は`Problem`に設定します。
- `sl.mutation.Uniform`、`sl.mutation.Gaussian`、`sl.mutation.Polynomial`、`sl.mutation.IntegerUniform`、`sl.mutation.Categorical`では、`prob`はキーワード専用で、`prob_var`は変数ごとの確率です。`MutationUniform(0.3)`は`sl.mutation.Uniform(prob=0.3)`に置き換え、各変数を選んだ確率で変更する場合は`prob_var=`を使います。`sl.mutation.Swap`と`sl.mutation.Sequence`は`prob`を位置指定で受け取り、`prob_var`キーワードを持ちません。
- `History(channels=)`、`History.channel()`、履歴メソッドの`channel=`は、`History(tables=)`、`History.table()`、`table=`になります。`history_channels=`と保存される実験のキーは`record`です。`Result.history_series(channel=)`と`plot_history(channel=)`は`table=`を取ります。
- 予測の`channels`は`quantities`、`PredictionChannel`は`PredictedQuantity`、`SurrogatePrediction.select_channel()`は`select_quantity()`です。戦略の引数`feedback_builder=`と位置`strategy.feedback_builder`は、`feedback=`と`strategy.feedback`です。
- 独自の学習セットは`target_kind`（`"objective"`、`"score"`、`"constraint"`）を宣言します。独自の獲得関数は`accepts`と`requires_uncertainty`を宣言し、`quantities`は読む予測量の名前を指定します（既定は`("objective",)`）。`predict()`を定義する独自のサロゲートマネージャーは`predicts`と`provides_uncertainty`を宣言します。独自のコンパレーターは`accepts_extra_values = True`で追加の制約値列を受け付けます。
- サロゲート、近傍学習セット、獲得関数は既定で境界によってスケールされた変数を読み、`sl.surrogate.SklearnGPR`と`sl.acquisition.ParEGO`はスケールされた目的値を読みます。問題の単位を保つには`with_transform(x=None, f=None)`または`minimize(transform={"x": None, "f": None})`を使います。
- 乱数ストリームはコンポーネントの位置から作られます。同じシードの既定の結果も0.1.0とは変わります。[エラーにならずに変わること](#changes-without-error)を参照してください。乱数を使う独自のフィードバックは、`strategy.feedback_builder`から`strategy.feedback`への移動により、同じシードでも異なる値を返すことがあります。コンポーネントの`seed`、コントローラーの`self.rng`、ラップしたpymooエンジンのseedはそれぞれ別のストリームに影響します。
- 0.2.0b1の新しい動作には、名前付きアーカイブ（`main`、`pareto`、`evaluations`、手法のアーカイブ）、コンポーネント間の共有値（`Optimizer(shared=...)`、`self.shared`）、読み取り専用のコンポーネントの`self.progress`カウンター、制約を考慮した獲得関数の参照、計算制約、`Result.feasible`、`Result.best()`/`front()`、失敗した役割呼び出しとステップのロールバックがあります。全体の一覧は`CHANGELOG.md`を参照してください。


(changes-without-error)=
## エラーにならずに変わること

次の変更は、エラーも警告も出さずに有効になります。値は同じコードと同じシードに対するものです。

| 変わること | 0.1.0 | 0.2.0b1 | 備考と再現方法 |
|---|---|---|---|
| 同じシードでのREADMEクイックスタートの結果 | `0.0049` | `0.0029` | 球関数で`dim=5`、`lb=[-5.0]*5`、`ub=[5.0]*5`、`max_fe=500`、`seed=0`のとき、`result.f`は0.1.0で`[0.00492286]`、0.2.0b1で`[0.00288361]`です。再現性はバージョン内のもので、同じバージョン同士で結果を比べます。 |
| `EqualityConstraint`の許容幅 | `1e-6` | `1e-4` | `sl.EqualityConstraint(lambda x: x[0] - 0.5).tolerance`は`0.0001`で、`violation_from_value(5e-5)`は`4.9e-5`から`0.0`に変わります。`sl.PymooProblem(..., eq_tolerance=...)`も同じ既定です。0.1.0の動作を保つには`tolerance=1e-6`または`eq_tolerance=1e-6`を渡します。 |
| 制約違反の許容幅`eps_cv` | `Problem.eps_cv = 1e-6` | `sl.comparator.constraint_rule.FeasibilityFirst(eps_cv=0.0)` | 値はコンパレーターの`constraint_rule`に移りました：`sl.comparator.constraint_rule.FeasibilityFirst().eps_cv == 0.0`。0.1.0の動作を保つには`sl.comparator.constraint_rule.FeasibilityFirst(eps_cv=1e-6)`を渡します。 |
| 整数だけの問題で関数に渡る配列 | `float64` | `int64` | すべての変数が`IntegerVariable`のとき、目的関数と制約関数は整数配列を受け取ります。`x[0] = x[0] + 0.5`は切り捨てられ、下の例は`x=[1., 0., 1.]`、`f=[2.]`を返します。同じ点を切り捨てずに評価すると`f=[3.25]`です。小数の計算が必要なら`x`を浮動小数にコピーするか、連続変数を使います。 |
| 制約付き問題の既定のサロゲート | 目的値だけを学習 | 目的値と制約値を学習 | 既定の`Optimizer`/`minimize`の管理部品は`targets=['f', 'g']`に解決されます。目的値だけを学習する明示的な`sl.surrogate.manager.Local(...)`はその設定どおりに動きますが、準備が`constraints_not_learned`を報告します。結果と計算時間が変わります。 |
| `EpsilonConstraintHandler`の集約の置き換え | 等式は`\|h\|`、不等式は`max(0, g - threshold)**2`を合計 | 制約ごとの違反量（`max(0, \|h\| - tolerance)`と`max(0, g - threshold)`）の合計 | 生の値`h=0.2`、`g=0.2`では、以前の集約は`0.24`、新しい既定の合計は許容幅`1e-4`で`0.3999`です。同じスケジュールは`comparator.constraint_rule.eps_cv`を書き換え、緩め方が変わります。以前の集約には生の`g`を読む`sl.problem.ViolationAggregator`を使います。例は[制約と違反の集約](concepts/problem_and_ranking/constraints.md)にあります。 |
| 明示した`length_scale`の単位 | 問題の変数の単位 | 変数の範囲を1にした単位 | `Gaussian(length_scale=2.0)`は新しいスケール単位で`f=[0.00051952]`になります。問題の単位（または`transform={"x": None, "f": None}`）では`f=[0.01039741]`です。幅10の変数では、スケール後の`length_scale=0.2`が以前の`2.0`に当たります。保存済みの0.1.0の値は変換されず新しい単位で読まれます。 |
| `f_target`と`stalled` | アーカイブの全行を見る | 実行可能な行だけを見る | 目的値の低い領域が実行不可能な制約付き問題では、`f_target(0.5) \| max_fe(100)`は0.1.0で実行不可能な行により`fe=10`で止まり、0.2.0b1では`fe=100`まで続きます。`stalled`は実行可能な行が現れるまでfalseを返し履歴を記録しません。どちらも`max_fe(...)`などの上限と組み合わせます。 |
| `RepeatedEvaluation(3)`の初期候補 | 1回ずつ評価 | 3回ずつ評価 | 初期候補4個と`max_fe(4)`では、`sl.evaluation_planner.Repeated(1)`は`fe=4`、`Repeated(3)`は`fe=12`を使います。0.1.0はどちらも`fe=4`でした。ハード上限が複製回数より小さい場合は拒否されます。 |
| 実行の外で`MeanPrediction().score()`を呼ぶ | `[1., 2., 3.]` | `[-1., -2., -3.]` | 方向のないコンポーネントの直接の`score()`はすべての目的を最小化として扱います：`SurrogatePrediction.objective(np.array([[1.], [2.], [3.]]))`のスコアは`[-1., -2., -3.]`です。実行内では問題の方向が使われ、直接呼び出しでは`evaluate(..., direction=...)`を使います。 |

2、4、7、10行目を再現します：

```python
import numpy as np
import saealib as sl

print(sl.EqualityConstraint(lambda x: x[0] - 0.5).tolerance)  # 0.0001


def g(x):
    x = x.copy()
    x[0] = x[0] + 0.5
    return float(np.sum(x**2))


problem = sl.Problem(
    g,
    dim=3,
    n_obj=1,
    direction=np.array([-1.0]),
    variables=[sl.IntegerVariable(0, 10)] * 3,
)
result = sl.minimize(problem, max_fe=40, seed=0)
print(result.x, result.f)  # [1. 0. 1.] [2.]


def run(length_scale, **options):
    problem = sl.Problem(
        lambda x: np.sum(x**2),
        dim=3,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0] * 3,
        ub=[5.0] * 3,
    )
    return sl.minimize(
        problem,
        max_fe=60,
        seed=0,
        surrogate=sl.surrogate.RBF(
            kernel=sl.surrogate.rbf_kernel.Gaussian(length_scale=length_scale)
        ),
        **options,
    ).f


print(run(2.0))  # [0.00051952]
print(run(2.0, transform={"x": None, "f": None}))  # [0.01039741]
print(run(0.2))  # [0.01039741]

prediction = sl.SurrogatePrediction.objective(np.array([[1.0], [2.0], [3.0]]))
print(sl.acquisition.MeanPrediction().score(prediction))  # [-1. -2. -3.]
```

8、9行目を再現します：

```python
import numpy as np
import saealib as sl

problem = sl.Problem(
    lambda x: float(np.sum(x**2)),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
    constraints=[sl.InequalityConstraint(lambda x: 1.0 - x[0])],
)
optimizer = sl.Optimizer(
    problem,
    initializer=sl.initializer.LHS(8, 4),
    termination=sl.f_target(0.5) | sl.max_fe(100),
)
with optimizer.create_runtime(seed=0) as runtime:
    runtime.run()
    print(runtime.result().fe)  # 100

for k in (1, 3):
    problem = sl.Problem(
        lambda x: float(np.sum(x**2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )
    optimizer = sl.Optimizer(
        problem,
        strategy=sl.strategy.Direct(
            evaluation_planner=sl.evaluation_planner.Repeated(k)
        ),
        initializer=sl.initializer.LHS(4, 2),
        termination=sl.max_fe(4),
    )
    with optimizer.create_runtime(seed=0) as runtime:
        runtime.run()
        print(k, runtime.result().fe)  # 1 4、続いて 3 12
```

## エラーになる変更

- 目的関数または制約関数が`NaN`を返すと、評価が`ValueError`で失敗し、設定されていれば`on_failure`と`retry_limit`に従います。0.1.0の`DirectStrategy`は最後まで進み、`nan`を返すことがありました。`NaN`の制約値は満たされたことにならなくなりました。無限大は有効なままです。

### 拒否される`Optimizer`と`Comparator`の代入

削除された`Optimizer`の属性`algorithm`、`evaluation_planner`、`feedback_builder`、`acquisition`、`surrogate_manager`、`evaluator`、`history_channels`、`async_evaluation_scheduler`、`cbmanager`、`instance_name`、`surrogate`へ代入すると、置き換え先を示す`ConfigurationError`（`unknown_declared_value`）になります。`Comparator`の`eps_cv`への代入も`ConfigurationError`（`unknown_declared_value`）になります。値を移す場所は次の表のとおりです。

| 拒否される代入 | 正しい設定場所 |
|---|---|
| `optimizer.algorithm = ...` | `Optimizer(problem, algorithm=...)`、または戦略の`algorithm=` |
| `optimizer.evaluation_planner = ...` | `Optimizer(problem, strategy=...(... evaluation_planner=...))`、または戦略のコンストラクターの`evaluation_planner=` |
| `optimizer.feedback_builder = ...` | `Optimizer(problem, strategy=...(... feedback=...))`、または戦略のコンストラクターの`feedback=` |
| `optimizer.acquisition = ...` | `Optimizer(problem, acquisition=...)`、またはその子を持つ戦略の`acquisition=` |
| `optimizer.surrogate_manager = ...` | `Optimizer(problem, surrogate=...)`、またはその子を持つ戦略の`surrogate_manager=` |
| `optimizer.evaluator = ...` | `optimizer.create_runtime(evaluator=...)`、または`minimize(..., evaluator=...)`/`maximize(..., evaluator=...)` |
| `optimizer.history_channels = ...` | `optimizer.create_runtime(record=...)`、または`minimize(..., record=...)`/`maximize(..., record=...)` |
| `optimizer.async_evaluation_scheduler = ...` | 補充対応の戦略と`optimizer.create_runtime(evaluator=sl.evaluator.Async(...))`（`sl.strategy.SteadyState`など）。補充対応の戦略が拒否するアルゴリズムには`sl.strategy.Direct()`を使います |
| `optimizer.cbmanager = ...` | `runtime.callbacks`と`runtime.callbacks.register(...)` |
| `optimizer.instance_name = ...` | 削除。実行にインスタンス名はなく、置き換えはありません |
| `optimizer.surrogate = ...` | `Optimizer(problem, surrogate=...)` |
| `comparator.eps_cv = ...` | `Optimizer(problem, comparator=sl.comparator.SingleObjective(constraint_rule=sl.comparator.constraint_rule.FeasibilityFirst(eps_cv=...)))`、または`sl.controller.EpsilonSchedule` / 実行中の`runtime.request(sl.SetParameter("comparator.constraint_rule", "eps_cv", ...))` |

`Optimizer`への`strategy`、`comparator`、`termination`、`initializer`の代入は引き続き許可され、新しいRuntimeを作るときに反映されます。実行中は、オプティマイザーや束縛済みコンポーネントへの直接代入が変わりない実行中の規則で拒否されます。`runtime.optimizer.pending`、`runtime.request(...)`、またはコントローラーを使います。特に、実行中のアルゴリズムは`runtime.request(sl.ReplaceComponent("strategy.algorithm", ...))`で置き換え、緩和は`runtime.request(sl.SetParameter("comparator.constraint_rule", "eps_cv", ...))`で変更します。#491が`Problem`で拒否する代入（`problem.comparator`、`problem.eps_cv`、`problem.eps_obj`、`problem.handler`）は上で説明したとおり`ValidationError`になります。

たとえば、次のように構築時とRuntime作成時に渡します：

```python
import numpy as np
import saealib as sl

problem = sl.Problem(
    lambda x: float(np.sum(x**2)),
    dim=3,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-5.0] * 3,
    ub=[5.0] * 3,
)
optimizer = sl.Optimizer(
    problem,
    strategy=sl.strategy.IndividualBased(
        evaluation_ratio=0.2,
        algorithm=sl.algorithm.PSO(),
        acquisition=sl.acquisition.MeanPrediction(),
        evaluation_planner=sl.evaluation_planner.EvaluateAll(),
        feedback=sl.feedback.TrueOnly(),
    ),
    surrogate=sl.surrogate.manager.Local(
        sl.surrogate.RBF(kernel=sl.surrogate.rbf_kernel.Gaussian())
    ),
    comparator=sl.comparator.SingleObjective(
        constraint_rule=sl.comparator.constraint_rule.FeasibilityFirst(eps_cv=1e-3)
    ),
    initializer=sl.initializer.LHS(4, 2),
    termination=sl.max_fe(8),
)
with optimizer.create_runtime(
    seed=0, evaluator=sl.evaluator.Serial(), record=["summary"]
) as runtime:
    runtime.callbacks.register(sl.callback.RunStartEvent, lambda event: None)
    runtime.run()
```

## 置き換えが必要なアクセス経路

次の一般的な0.1.0の書き方はエラーになります。代わりに置き換え先の経路を使います。

| 0.1.0の書き方 | 0.2.0b1のエラー | 置き換え |
|---|---|---|
| `optimizer.cbmanager.register(...)` | `'Optimizer' object has no attribute 'cbmanager'` | `runtime.callbacks.register(...)` |
| `optimizer.surrogate_manager.last_accuracy` | `'Optimizer' object has no attribute 'surrogate_manager'` | `sl.strategy.IndividualBased`などその子を持つ戦略では`runtime.optimizer.strategy.surrogate_manager.last_accuracy` |
| `rng`引数を直接使う独自の`Mutation`または`Crossover` | `'NoneType' object has no attribute 'random'` | 実行内では演算子のロールメソッドに`rng=None`が渡ります。`self.rng`、または`rng if rng is not None else self.rng`を使います |
| `IslandModel(...).run()` | `module 'saealib' has no attribute 'IslandModel'`、`'Islands' object has no attribute 'run'` | `islands = sl.Islands([...], problem=problem)`とし、各自が予算を持つ島ごとに`problem.derive()`を使います。`with islands.create_runtime(seed=0) as runtime: runtime.run()`で実行します |
| `problem.eps_cv`を読む | `Problem has no attribute 'eps_cv'; use comparator.constraint_rule.FeasibilityFirst(eps_cv=...) in the comparator rule of Optimizer(problem, comparator=...), or register controller.EpsilonSchedule with Runtime.add_controller()` | [制約のチュートリアル](tutorials/constraints.md)のように`result.feasible`または制約ごとの`violation_from_value()`で実行可能性を判定します。探索側の緩和は`comparator.constraint_rule.eps_cv`です |
| コールバックやコンポーネントで`ctx.lb`、`ctx.ub`、`ctx.dim`、`ctx.rng`、`ctx.history`を読む | `'OptimizationState' object has no attribute 'lb'`（および`ub`、`dim`、`rng`、`history`） | `state.problem.lb`、`state.problem.ub`、`state.problem.dim`、コンポーネントでは`self.rng`、履歴は`result.history`を使います。コールバックの`event.ctx`は同じ`OptimizationState`の観測で、ロールメソッドは`ctx`引数を受け取らなくなりました |
| コールバックで`event.archive.delete(...)` | `a published collection view has no attribute 'delete'` | 置き換えはありません。観測と公開されたコレクションは読み取り専用です。作業中のコレクションは公開前にコンポーネント、戦略、トランジション、`runtime.request(...)`、または`pending`で変更します |

各自が`max_fe`を持つ島には`problem.derive()`で作った問題のコピーが必要です。すべての島に同じ`problem`を渡すと`ConfigurationError`になります。

```python
import numpy as np
import saealib as sl

p = sl.Problem(
    lambda x: float(np.sum(x**2)),
    dim=3,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-5.0] * 3,
    ub=[5.0] * 3,
)


def island(q, i):
    return sl.Optimizer(
        q,
        strategy=sl.strategy.Direct(
            n_offspring=2, algorithm=sl.algorithm.PSO()
        ),
        initializer=sl.initializer.LHS(4, 4, i),
        termination=sl.max_fe(12),
    )


try:
    sl.Islands([island(p, i) for i in (0, 1)], problem=p).create_runtime(seed=0)
except sl.ConfigurationError:
    print("same problem refused")

with sl.Islands(
    [island(p.derive(), i) for i in (0, 1)], problem=p
).create_runtime(seed=0) as runtime:
    runtime.run()
    print(runtime.result().fe)
```

(role-method-arguments)=
## ロールメソッドの引数

表のシグネチャの多くは、クラス定義時に`ConfigurationError`（`role_signature_mismatch`）で拒否されます。一方、次のものは定義時には拒否されず、実行時に失敗するか無視されます：0.1.0の古い`initialize(self, provider, problem)`フックだけを定義した初期化器は、実行が初期候補を求めるときに`initial_candidates(population, archive, *, limit)`を案内する`NotImplementedError`を送出します。`step(self, ctx, provider)`だけを実装した独自の`OptimizationStrategy`は空の`NotImplementedError`になり、組み込みの戦略の派生クラスで`build_graph(provider)`を書き換えたものは黙って無視されます。`rng`引数を直接呼ぶ`Mutation`または`Crossover`は`'NoneType' object has no attribute ...`で失敗します（上記参照）。`Surrogate.post_fit`フックは`ctx.fe`を読むものはそのまま動き、`ctx.archive`を読むものは`'Progress' object has no attribute 'archive'`になります。`ctx.fe`を読む`TerminationCondition.__call__(self, ctx)`もそのまま動きます。`ctx`はロールメソッドから削除されました。代わりに`self.problem`、`self.rng`、`self.progress`、`self.shared`、`self.archives`を使います。次の表は0.1.0の基底クラスのシグネチャと0.2.0b1のシグネチャを比べます。末尾の任意引数は、[独自コンポーネント](tutorials/custom_components.md)に書くとおり省略するか`**kwargs`で受け取れます。

| ロールまたはメソッド | 0.1.0 | 0.2.0b1 |
|---|---|---|
| `Algorithm.ask` | `ask(self, request, state)` | `ask(self, population, archive, *, n_offspring, comparator)` |
| `Algorithm.tell` | `tell(self, feedback, state)` | `tell(self, population, offspring, feedback, *, comparator)` |
| `Initializer` | `initialize(self, provider, problem)` | `initial_candidates(self, population, archive, *, limit)` |
| `ParentSelection.select` | `select(self, ctx, population, n_pair, n_parents, rng=np.random.default_rng())` | `select(self, population, n_pair, n_parents, rng=None, *, comparator)` |
| `SurvivorSelection.select` | `select(self, ctx, pool, n_survivors)` | `select(self, pool, n_survivors, rng=None, *, first_child=None, comparator)` |
| `TrainingSet.build` | `build(self, archive, population, ctx, candidate_x=None)` | `build(self, archive, population, candidate_x=None, *, comparator=None, feature_encoder=None)` |
| `FeedbackBuilder.build` | `build(self, candidates, prediction, evaluation, evaluated_indices, ctx)` | `build(self, candidates, prediction, evaluation, evaluated_indices, problem=None, *, population, comparator)` |
| `EvaluationPlanner.plan` | `plan(self, candidates, acquisition, ctx)` | `plan(self, candidates, acquisition)` |
| `Comparator` | `compare(self, fa, cv_a, fb, cv_b)`、`compare_population(self, population, idx_a, idx_b)`、コンストラクターは`weights`、`eps_cv`、`eps_obj`と任意の`direction`を受け取る | `order(self, group)`、`compare(self, group, idx_a, idx_b)`、`compare_population(..., *, direction=None)`、`sort_population(..., *, direction=None)`、コンストラクターは`weights`、`eps_obj`とキーワード専用の`constraint_rule`を受け取り、`direction`と`eps_cv`を持たない |
| `OptimizationStrategy` | `step(self, ctx, provider)`、`build_pipeline(provider)`、`build_graph(provider)` | `propose(self, population, archive, *, limit, comparator=None)`、`apply_results(self, results, population, archive, *, comparator=None)` |
| `AcquisitionFunction` | `prepare(self, archive, ctx=None)`、`evaluate(self, candidates_x, prediction, archive, ctx=None, *, prepared=...)` | `prepare(self, archive, rng=None, *, direction=None)`、`evaluate(self, candidates_x, prediction, archive, rng=None, *, prepared=..., direction=None)`、宣言属性`accepts`、`requires_uncertainty`、`quantities` |
| `SurrogateManager` | `fit(self, archive, ctx=None)`、`predict(self, candidates_x, archive, ctx=None, *, refit=True)` | `fit(self, archive, *, population=None, comparator=None, feature_encoder=None)`、`predict(self, candidates_x, archive, *, refit=True, population=None, comparator=None, feature_encoder=None)` |
| `Surrogate.post_fit`フック | 3番目の引数は`OptimizationState`（`ctx`） | 3番目の引数は`self.progress`（`Progress`） |
| `Repair.repair` | `GradientRepairHandler`などのハンドラークラス | `repair(self, x, *, constraints, lb, ub)` |
| `TerminationCondition` | `__call__(self, ctx)` | `is_terminated(self, state)`。`condition(ctx)`はstateをそのまま渡す通常の入口として残る |
| `Mutation` / `Crossover`の`rng`引数 | 既定は新しい`np.random.default_rng()` | 既定は`None`で、演算子に結び付けられた`self.rng`から引く |

次の0.1.0の公開名は0.2.0b1で削除されました：`AsyncEvaluationScheduler`、`AskTellAlgorithm`、`Proposer`、`ProposalRequest`、`FeedbackConsumer`、`PollResult`、`RuntimeFactory`、`RuntimeRegistry`、`EvaluationPlanState`、`StatePatch`、`dump_preset`、`load_defaults`。非同期評価には補充対応の戦略と`sl.evaluator.Async`を（補充対応の戦略が拒否する`PSO`などのアルゴリズムには`sl.strategy.Direct()`を）使い、プリセットの書き出しには`saealib.save_preset(optimizer, path)`を使います。それ以外の名前には置き換えがなく、削除された基底クラスとプロトコルの名前は現在のロールメソッドが置き換えます。

## 保存ファイル、検索エラー、ログ

0.1.0の保存済みプリセット（`schema_version: 1`または省略）と、以前の0.2.0開発スナップショットのスキーマバージョン2および3は、`load_preset()`、`minimize()`、`maximize()`、`Optimizer.from_problem_file(..., preset=...)`が検証前に読み込み境界で一度だけ`schema_version: 4`に変換します。変換は下の表のコンポーネント名と、`saealib.operators`、`saealib.policies`、`saealib.execution.initializer`、`saealib.execution.evaluator`の下の61個すべての0.1.0クラスパス、および引数を改名した戦略のコンストラクターの移動した`feedback_builder`キーを扱います。通常の文字列、`$literal`のキーと素の文字列値、利用者のモジュールパス、`shared`の値は書かれたまま残ります。そのため、型付きの整数・カテゴリ演算子を使った0.1.0のGA実行が保存したプリセットも0.2.0b1で読み込め、`prob`などの引数の値も保たれます。学習セットに削除された`rng`引数を保存した0.1.0のプリセット（`PairwiseComparisonSet`など）は、`rng`を名指す検証エラーで失敗します。保存された引数を削除してください。修飾のない組み込み名は下に載る歴史的な短い登録名だけを変換し、登録した独自コンポーネントは自分の名前と引数を保ちます。保存時は`schema_version: 4`を書き、直すのは名前だけです。変更された引数や振る舞いは従来どおり通常のエラーになります。スキーマバージョン4の文書は書かれたまま使います。

`ExperimentConfig.from_yaml()`と`read_hdf5_trial()`は、読み込み境界で以前のトップレベルの`history_channels`キーを`record`に変換し、両方を含む文書は拒否します。実験から参照するプリセットは同じプリセット変換を通ります。新しい実験設定ファイル、試行の`meta.json`、HDF5メタデータは`record`を書き、ライブラリは既存の`meta.json`を読まず変換もしません。

`saealib.core.Configuration.to_spec()`と`saealib.registry.to_spec()`はスキーマバージョンを持たず、現在の公開パスまたは名前を使うspecを出力し、以前の名前を変換しません。`saealib.core.build_from_spec()`、`saealib.registry.build()`、`saealib.registry.get()`は以前の名前を変換せず、既知の以前の名前では現在の移動先を示す`ValidationError`を送出します。廃止された名前に動作するエイリアスはありません。下の生成表に載る以前の0.2.0開発スナップショットの名前では、廃止されたモジュールパスをimportしたり`importlib.util.find_spec()`で調べたりすると、新しい場所を示すか公開をやめたことを示す`ModuleNotFoundError`になり、廃止された属性やメソッドを読むと`AttributeError`になります。4つの0.1.0の親パス`saealib.operators`、`saealib.policies`、`saealib.execution.initializer`、`saealib.execution.evaluator`はimport finderで対応付けられ、現在の移動先を示す`ModuleNotFoundError`になります。前の表にあるその他の0.1.0のモジュールパスは対応付けられておらず、移動先を示さない通常の`ModuleNotFoundError`になります。組み込みコンポーネントの廃止された属性への代入や宣言は`ConfigurationError`、廃止されたコンストラクターや関数のキーワードは`TypeError`になります。移動先のない名前（以前の`saealib.space.representation`の名前など）は公開をやめたことを示します。`register()`は歴史的な短い組み込み名を拒否し、モジュール修飾された名前を示します。

組み込みのログメッセージは、公開モジュール名のロガー`saealib.surrogate`（サロゲートの数値警告とデバッグメッセージ）と`saealib.callback`（世代の進捗と警告メッセージ）を使います。これらのロガーを設定してください。`saealib.surrogate.rbf`または`saealib.callback.handlers`への設定は効果がありません。

## 0.2.0b1の制限

- `sl.evaluation_planner.Fidelity`と`sl.evaluation_planner.FidelityPromotion`（0.1.0のルート名`saealib.FidelityEvaluation`と`saealib.FidelityPromotion`から改名）は公開されていますが、それらを含む構成は実行前に`ConfigurationError`（`fidelity_planner_unavailable`）で拒否されます。置き換えまでは独自の`sl.evaluation_planner.EvaluationPlanner`を使います。
- 実行の保存と再開には対応していません。`CheckpointCallback`、`experiment.latest_checkpoint()`、`experiment.resume_trial()`、`ExperimentConfig`と`run_trial()`の`checkpoint_interval`オプションは`ConfigurationError`になります。削除された`OptimizationState.save()`/`load()`と`Optimizer.save_pickle()`/`load_pickle()`は存在せず、`AttributeError`になります。0.1.0のチェックポイントファイルは移行されません。`saealib --help`に表示されるのは`run`だけで、`saealib resume --run ...`を直接実行した場合は受理されたうえで、このバージョンのランタイムが保存と再開に対応していないという設定エラーで終了します。
- 公開名とAPIは0.2.0のベータリリース間で変わる可能性があります。
- `max_fe`はステップの合間に確認する緩い上限で、始まったステップが超えることがあります。`Problem.hard_max_fe`は決して超えない厳密な上限です。
- 実行時の追加コスト：5変数の球関数を`max_fe=100`（実際の真の評価回数は両バージョンとも101回）で計測した5回の中央値は、CPU時間が約1.3〜1.4秒で、0.1.0の約0.8秒に対して約1.7倍でした。目的関数が軽いほど相対的な追加コストは目立ちます。時間はマシンとPython環境によって変わります。

## 以前の0.2.0開発版の対応

下の生成表は、以前の0.2.0開発スナップショットの公開モジュール、名前、パス、レジストリ名、シグネチャ、メンバー、保存キー、削除された定数を現在のAPIに対応付けます。これらの変更で短縮または移動した0.1.0の名前も含みます。旧形式の例はこのページにだけ置いています。

以前の0.2.0開発スナップショットは`minimize()`と`maximize()`で`fidelity=`を受け付け、15個の文字列定数をルートから公開していました（下の生成表に載る定数です）。どちらも0.1.0にはありませんでした。0.1.0の高レベル関数は`fidelity=`を受け取らず、それらの定数も公開していませんでした。0.2.0b1では`minimize(..., fidelity=...)`と`maximize(..., fidelity=...)`は削除を示す`ValidationError`になり、それらの定数名は公開されません。表に載る文字列リテラルを使ってください。

変更前:

```python
from saealib import GA, CrossoverSBX, MutationPolynomial, SequentialSelection, TruncationSelection

algorithm = GA(
    crossover=CrossoverSBX(prob=0.9, eta=15),
    mutation=MutationPolynomial(eta=20, prob_var=0.3),
    parent_selection=SequentialSelection(),
    survivor_selection=TruncationSelection(),
)
```

変更後:

```python
import saealib as sl

algorithm = sl.algorithm.GA(
    crossover=sl.crossover.SBX(prob=0.9, eta=15),
    mutation=sl.mutation.Polynomial(eta=20, prob_var=0.3),
    parent_selection=sl.parent_selection.Sequential(),
    survivor_selection=sl.survivor_selection.Truncation(),
)
```

現在の公開層は[標準インポート](api/imports.md)を参照してください。

<!-- BEGIN GENERATED MIGRATION TABLES -->
## 公開モジュール

以前の公開モジュールパスのうち、現在は公開モジュールとして存在しないものと、その公開先です。

| 変更前 | 変更後 |
|---|---|
| `saealib.acquisition.archive_based` | `saealib.acquisition` |
| `saealib.acquisition.batch` | `saealib.acquisition` |
| `saealib.acquisition.ehvi` | `saealib.acquisition` |
| `saealib.acquisition.ei` | `saealib.acquisition` |
| `saealib.acquisition.lcb` | `saealib.acquisition` |
| `saealib.acquisition.mean` | `saealib.acquisition` |
| `saealib.acquisition.parego` | `saealib.acquisition` |
| `saealib.acquisition.pof` | `saealib.acquisition` |
| `saealib.acquisition.smsego` | `saealib.acquisition` |
| `saealib.acquisition.uncertainty` | `saealib.acquisition` |
| `saealib.acquisition.winrate` | `saealib.acquisition` |
| `saealib.algorithms` | `saealib.algorithm` |
| `saealib.algorithms.base` | `saealib.algorithm` |
| `saealib.algorithms.deap_algorithm` | `saealib.algorithm` |
| `saealib.algorithms.ga` | `saealib.algorithm` |
| `saealib.algorithms.genome_ga` | `saealib.algorithm` |
| `saealib.algorithms.pso` | `saealib.algorithm` |
| `saealib.algorithms.pymoo_algorithm` | `saealib.algorithm` |
| `saealib.benchmarks.dtlz` | `saealib.benchmarks` |
| `saealib.benchmarks.singleobj` | `saealib.benchmarks` |
| `saealib.benchmarks.zdt` | `saealib.benchmarks` |
| `saealib.callback.events` | `saealib.callback` |
| `saealib.callback.handlers` | `saealib.callback` |
| `saealib.callback.manager` | `saealib.callback` |
| `saealib.comparators` | `saealib.comparator`<br>`saealib.comparator.constraint_rule`<br>`saealib.comparator.dominator` |
| `saealib.comparators.comparators` | `saealib.comparator` |
| `saealib.comparators.dominance` | `saealib.comparator.dominator` |
| `saealib.comparators.nds` | `saealib.comparator` |
| `saealib.comparators.rules` | `saealib.comparator.constraint_rule` |
| `saealib.controllers` | `saealib.controller` |
| `saealib.crossover.crossover` | `saealib.crossover` |
| `saealib.crossover.deap_crossover` | `saealib.crossover` |
| `saealib.crossover.order` | `saealib.crossover` |
| `saealib.crossover.pymoo_crossover` | `saealib.crossover` |
| `saealib.evaluators` | `saealib.evaluator` |
| `saealib.execution.driving` | `saealib.execution.optimizer`<br>`saealib.execution.step_status`<br>`saealib.strategy` |
| `saealib.execution.transition` | `saealib.transition` |
| `saealib.identity` | `saealib.core` |
| `saealib.indicators.weight_vectors` | `saealib.indicators` |
| `saealib.initializers` | `saealib.initializer` |
| `saealib.initializers.base` | `saealib.initializer` |
| `saealib.initializers.initializer` | `saealib.initializer` |
| `saealib.mutation.deap_mutation` | `saealib.mutation` |
| `saealib.mutation.mutation` | `saealib.mutation` |
| `saealib.mutation.pymoo_mutation` | `saealib.mutation` |
| `saealib.mutation.representation` | `saealib.mutation` |
| `saealib.planning` | `saealib.evaluation_planner` |
| `saealib.population.archive` | `saealib.population`<br>`saealib.core` |
| `saealib.population.population` | `saealib.population` |
| `saealib.problem.problem` | `saealib.problem` |
| `saealib.problem.pymoo_problem` | `saealib.problem` |
| `saealib.problem.view` | `saealib.core` |
| `saealib.repair.repair` | `saealib.repair` |
| `saealib.selection` | `saealib.parent_selection`<br>`saealib.survivor_selection`<br>`saealib.algorithm` |
| `saealib.selection.dedup` | `saealib.algorithm` |
| `saealib.selection.selection` | `saealib.parent_selection`<br>`saealib.survivor_selection` |
| `saealib.space.object_space` | `saealib.space` |
| `saealib.space.permutation` | `saealib.space` |
| `saealib.space.representation` | 公開をやめた |
| `saealib.space.sequence` | `saealib.space` |
| `saealib.space.services` | `saealib.core`<br>`saealib.space` |
| `saealib.space.space` | `saealib.core`<br>`saealib.space` |
| `saealib.space.vector` | `saealib.space` |
| `saealib.strategies` | `saealib.strategy` |
| `saealib.strategies.base` | `saealib.strategy` |
| `saealib.strategies.direct` | `saealib.strategy` |
| `saealib.strategies.gb` | `saealib.strategy` |
| `saealib.strategies.ib` | `saealib.strategy` |
| `saealib.strategies.ps` | `saealib.strategy` |
| `saealib.surrogate.accuracy` | `saealib.surrogate.accuracy_evaluator`<br>`saealib.surrogate.metric` |
| `saealib.surrogate.learning` | `saealib.surrogate.fit_scope`<br>`saealib.surrogate.rows`<br>`saealib.surrogate.training_set` |
| `saealib.surrogate.per_objective` | `saealib.surrogate` |
| `saealib.surrogate.prediction` | `saealib.surrogate` |
| `saealib.surrogate.rbf` | `saealib.surrogate` |
| `saealib.surrogate.rbf_kernels` | `saealib.surrogate.rbf_kernel` |
| `saealib.surrogate.single` | `saealib.surrogate.manager` |
| `saealib.surrogate.sklearn_surrogate` | `saealib.surrogate` |
| `saealib.surrogate.switching` | `saealib.surrogate.switcher` |
| `saealib.surrogate.torch_surrogate` | `saealib.surrogate` |
| `saealib.transforms` | `saealib.transform` |

## 公開名

名前または置き場所が変わった公開名と、現在の公開パスです。

| 変更前 | 変更後 |
|---|---|
| `AccuracyBasedSurrogateSwitcher` | `saealib.surrogate.switcher.AccuracyBasedSurrogateSwitcher` |
| `AccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.AccuracyEvaluator` |
| `AcquisitionFunction` | `saealib.acquisition.AcquisitionFunction` |
| `Algorithm` | `saealib.algorithm.Algorithm` |
| `ArchiveMixin` | `saealib.core.ArchiveMixin` |
| `ArchiveObjectiveSet` | `saealib.surrogate.training_set.ArchiveObjective` |
| `AsyncEvaluator` | `saealib.evaluator.Async` |
| `BatchExpectedImprovement` | `saealib.acquisition.BatchExpectedImprovement` |
| `BoundReflect` | `saealib.repair.BoundReflect` |
| `BoundReinit` | `saealib.repair.BoundReinit` |
| `BoundsScaling` | `saealib.transform.BoundsScaling` |
| `CORSDistance` | `saealib.acquisition.CORSDistance` |
| `Chain` | `saealib.transition.Chain` |
| `Comparator` | `saealib.comparator.Comparator` |
| `ComparatorWorstFallback` | `saealib.feedback.ComparatorWorstFallback` |
| `ComparisonSurrogate` | `saealib.surrogate.ComparisonSurrogate` |
| `CompositeAcquisition` | `saealib.acquisition.Composite` |
| `CompositeSurrogateManager` | `saealib.surrogate.manager.Composite` |
| `ConstraintObjectiveSet` | `saealib.surrogate.training_set.ConstraintObjective` |
| `ConstraintRule` | `saealib.comparator.constraint_rule.ConstraintRule` |
| `Controller` | `saealib.controller.Controller` |
| `Crossover` | `saealib.crossover.Crossover` |
| `CrossoverBLXAlpha` | `saealib.crossover.BLXAlpha` |
| `CrossoverCategorical` | `saealib.crossover.Categorical` |
| `CrossoverIntegerSBX` | `saealib.crossover.IntegerSBX` |
| `CrossoverOnePoint` | `saealib.crossover.OnePoint` |
| `CrossoverSBX` | `saealib.crossover.SBX` |
| `CrossoverTwoPoint` | `saealib.crossover.TwoPoint` |
| `CrossoverUniform` | `saealib.crossover.Uniform` |
| `CubicKernel` | `saealib.surrogate.rbf_kernel.Cubic` |
| `DeapCrossover` | `saealib.crossover.Deap` |
| `DeapGenerateUpdateAlgorithm` | `saealib.algorithm.DeapGenerateUpdate` |
| `DeapMutation` | `saealib.mutation.Deap` |
| `Decomposition` | `saealib.decomposition.Decomposition` |
| `DecompositionComparator` | `saealib.comparator.Decomposition` |
| `DirectStrategy` | `saealib.strategy.Direct` |
| `Dominator` | `saealib.comparator.dominator.Dominator` |
| `DuplicateElimination` | `saealib.algorithm.DuplicateElimination` |
| `EHVIAcquisition` | `saealib.acquisition.EHVI` |
| `EpsilonDominanceComparator` | `saealib.comparator.EpsilonDominance` |
| `EpsilonDominator` | `saealib.comparator.dominator.Epsilon` |
| `EpsilonSchedule` | `saealib.controller.EpsilonSchedule` |
| `EvaluateAll` | `saealib.evaluation_planner.EvaluateAll` |
| `EvaluateRequest` | `saealib.transition.EvaluateRows` |
| `EvaluationAdapter` | `saealib.evaluator.EvaluationAdapter` |
| `EvaluationErrorInfo` | `saealib.evaluator.EvaluationErrorInfo` |
| `EvaluationHandle` | `saealib.evaluator.EvaluationHandle` |
| `EvaluationLimits` | `saealib.evaluator.EvaluationLimits` |
| `EvaluationOutcome` | `saealib.transition.EvaluatedRows` |
| `EvaluationPlan` | `saealib.evaluation_planner.EvaluationPlan` |
| `EvaluationPlanner` | `saealib.evaluation_planner.EvaluationPlanner` |
| `EvaluationQuery` | `saealib.evaluator.EvaluationQuery` |
| `EvaluationRequest` | `saealib.evaluator.EvaluationRequest` |
| `EvaluationResult` | `saealib.evaluator.EvaluationResult` |
| `EvaluationStatus` | `saealib.evaluator.EvaluationStatus` |
| `EvaluationUpdate` | `saealib.evaluator.EvaluationUpdate` |
| `Evaluator` | `saealib.evaluator.Evaluator` |
| `ExpectedImprovement` | `saealib.acquisition.ExpectedImprovement` |
| `FeasibilityClassificationSet` | `saealib.surrogate.training_set.FeasibilityClassification` |
| `FeasibilityFirst` | `saealib.comparator.constraint_rule.FeasibilityFirst` |
| `FeedbackBuilder` | `saealib.feedback.FeedbackBuilder` |
| `FidelityEvaluation` | `saealib.evaluation_planner.Fidelity` |
| `FidelityPromotion` | `saealib.evaluation_planner.FidelityPromotion` |
| `FixedSchedule` | `saealib.controller.FixedSchedule` |
| `GA` | `saealib.algorithm.GA` |
| `GaussianKernel` | `saealib.surrogate.rbf_kernel.Gaussian` |
| `GenCtrlSwitcher` | `saealib.surrogate.switcher.GenCtrl` |
| `GenerationBasedStrategy` | `saealib.strategy.GenerationBased` |
| `GenomeGA` | `saealib.algorithm.GenomeGA` |
| `GenomeInitializer` | `saealib.initializer.Genome` |
| `GlobalSurrogateManager` | `saealib.surrogate.manager.Global` |
| `GradientRepair` | `saealib.repair.Gradient` |
| `HeldOutAccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.HeldOut` |
| `HypervolumeComparator` | `saealib.comparator.Hypervolume` |
| `IndividualBasedStrategy` | `saealib.strategy.IndividualBased` |
| `Initializer` | `saealib.initializer.Initializer` |
| `InverseDensityAcquisition` | `saealib.acquisition.InverseDensity` |
| `JoblibEvaluator` | `saealib.evaluator.Joblib` |
| `KFoldAccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.KFold` |
| `KNNConstraintObjectiveSet` | `saealib.surrogate.training_set.KNNConstraintObjective` |
| `KNNObjectiveSet` | `saealib.surrogate.training_set.KNNObjective` |
| `LHSInitializer` | `saealib.initializer.LHS` |
| `LOOAccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.LOO` |
| `LevelBasedSet` | `saealib.surrogate.training_set.LevelBased` |
| `LinearKernel` | `saealib.surrogate.rbf_kernel.Linear` |
| `LinearRankSelection` | `saealib.parent_selection.LinearRank` |
| `LocalSurrogateManager` | `saealib.surrogate.manager.Local` |
| `LogTransform` | `saealib.transform.Log` |
| `LowerConfidenceBound` | `saealib.acquisition.LowerConfidenceBound` |
| `ManagerSwitcher` | `saealib.surrogate.switcher.Manager` |
| `MaternKernel` | `saealib.surrogate.rbf_kernel.Matern` |
| `MaxUncertainty` | `saealib.acquisition.MaxUncertainty` |
| `MaximinDistanceAcquisition` | `saealib.acquisition.MaximinDistance` |
| `MeanPrediction` | `saealib.acquisition.MeanPrediction` |
| `MixedFeedback` | `saealib.feedback.Mixed` |
| `MultiquadricKernel` | `saealib.surrogate.rbf_kernel.Multiquadric` |
| `Mutation` | `saealib.mutation.Mutation` |
| `MutationCategorical` | `saealib.mutation.Categorical` |
| `MutationGaussian` | `saealib.mutation.Gaussian` |
| `MutationIntegerUniform` | `saealib.mutation.IntegerUniform` |
| `MutationPolynomial` | `saealib.mutation.Polynomial` |
| `MutationUniform` | `saealib.mutation.Uniform` |
| `NSGA2Comparator` | `saealib.comparator.NSGA2` |
| `NSGA3Comparator` | `saealib.comparator.NSGA3` |
| `NearestRows` | `saealib.surrogate.rows.Nearest` |
| `NoFeedback` | `saealib.feedback.NoFeedback` |
| `NoveltyAcquisition` | `saealib.acquisition.Novelty` |
| `OptimizationState` | `saealib.core.OptimizationState` |
| `OptimizationStrategy` | `saealib.strategy.OptimizationStrategy` |
| `OrderCrossover` | `saealib.crossover.Order` |
| `PBIDecomposition` | `saealib.decomposition.PBI` |
| `PSO` | `saealib.algorithm.PSO` |
| `PairwiseComparisonSet` | `saealib.surrogate.training_set.PairwiseComparison` |
| `PairwiseSurrogateManager` | `saealib.surrogate.manager.Pairwise` |
| `ParEGOAcquisition` | `saealib.acquisition.ParEGO` |
| `ParameterSchedule` | `saealib.controller.ParameterSchedule` |
| `ParentSelection` | `saealib.parent_selection.ParentSelection` |
| `ParetoComparator` | `saealib.comparator.Pareto` |
| `ParetoDominator` | `saealib.comparator.dominator.Pareto` |
| `ParetoMixin` | `saealib.core.ParetoMixin` |
| `Penalty` | `saealib.comparator.constraint_rule.Penalty` |
| `PendingEvaluation` | `saealib.evaluator.PendingEvaluation` |
| `PerCandidate` | `saealib.surrogate.fit_scope.PerCandidate` |
| `PerObjectiveSurrogate` | `saealib.surrogate.PerObjective` |
| `PointwiseAcquisition` | `saealib.acquisition.PointwiseAcquisition` |
| `PostCrossover` | `saealib.crossover.Post` |
| `PostFitComparisonSurrogate` | `saealib.surrogate.PostFitComparison` |
| `PostFitSurrogate` | `saealib.surrogate.PostFitSurrogate` |
| `PostMutation` | `saealib.mutation.Post` |
| `PreSelectionStrategy` | `saealib.strategy.PreSelection` |
| `PredictedFeedback` | `saealib.feedback.Predicted` |
| `PredictionChannel` | `saealib.PredictedQuantity` |
| `ProbabilityOfFeasibility` | `saealib.acquisition.ProbabilityOfFeasibility` |
| `ProblemView` | `saealib.core.ProblemView` |
| `ProductOfFeasibility` | `saealib.acquisition.ProductOfFeasibility` |
| `PymooAlgorithm` | `saealib.algorithm.Pymoo` |
| `PymooCrossover` | `saealib.crossover.Pymoo` |
| `PymooMutation` | `saealib.mutation.Pymoo` |
| `R2Score` | `saealib.surrogate.metric.R2Score` |
| `RBFKernel` | `saealib.surrogate.rbf_kernel.RBFKernel` |
| `RBFSurrogate` | `saealib.surrogate.RBF` |
| `RMSE` | `saealib.surrogate.metric.RMSE` |
| `RNSGA2Comparator` | `saealib.comparator.RNSGA2` |
| `RandomInitializer` | `saealib.initializer.Random` |
| `RangeScaling` | `saealib.transform.RangeScaling` |
| `RatioEvaluation` | `saealib.evaluation_planner.Ratio` |
| `ReferencePointComparisonSet` | `saealib.surrogate.training_set.ReferencePointComparison` |
| `RegressionSurrogate` | `saealib.surrogate.RegressionSurrogate` |
| `Repair` | `saealib.repair.Repair` |
| `RepeatedEvaluation` | `saealib.evaluation_planner.Repeated` |
| `ReplicateSummary` | `saealib.evaluation_planner.ReplicateSummary` |
| `RoleCallEvent` | `saealib.core.RoleCallEvent` |
| `SMSEGOAcquisition` | `saealib.acquisition.SMSEGO` |
| `SPEA2Comparator` | `saealib.comparator.SPEA2` |
| `SequenceMutation` | `saealib.mutation.Sequence` |
| `SequentialSelection` | `saealib.parent_selection.Sequential` |
| `SerialEvaluator` | `saealib.evaluator.Serial` |
| `SingleObjectiveComparator` | `saealib.comparator.SingleObjective` |
| `SingleSurrogateManager` | `saealib.surrogate.manager.Single` |
| `SklearnClassificationSurrogate` | `saealib.surrogate.SklearnClassificationSurrogate` |
| `SklearnGPRSurrogate` | `saealib.surrogate.SklearnGPR` |
| `SklearnLGBMSurrogate` | `saealib.surrogate.SklearnLGBM` |
| `SklearnNNSurrogate` | `saealib.surrogate.SklearnNN` |
| `SklearnRFCClassificationSurrogate` | `saealib.surrogate.SklearnRFCClassification` |
| `SklearnRFRSurrogate` | `saealib.surrogate.SklearnRFR` |
| `SklearnSVCClassificationSurrogate` | `saealib.surrogate.SklearnSVCClassification` |
| `SklearnSVMSurrogate` | `saealib.surrogate.SklearnSVM` |
| `SklearnSurrogate` | `saealib.surrogate.SklearnSurrogate` |
| `SklearnXGBSurrogate` | `saealib.surrogate.SklearnXGB` |
| `SmoothedController` | `saealib.controller.Smoothed` |
| `SobolInitializer` | `saealib.initializer.Sobol` |
| `SpearmanCorrelation` | `saealib.surrogate.metric.SpearmanCorrelation` |
| `StagedColumns` | `saealib.transition.StagedColumns` |
| `StagnationController` | `saealib.controller.Stagnation` |
| `StandardScaling` | `saealib.transform.StandardScaling` |
| `SteadyStateStrategy` | `saealib.strategy.SteadyState` |
| `StochasticRanking` | `saealib.comparator.constraint_rule.StochasticRanking` |
| `StrategySwitcher` | `saealib.surrogate.switcher.Strategy` |
| `Surrogate` | `saealib.surrogate.Surrogate` |
| `SurrogateAccuracyMetric` | `saealib.surrogate.metric.SurrogateAccuracyMetric` |
| `SurrogateManager` | `saealib.surrogate.manager.SurrogateManager` |
| `SurvivorSelection` | `saealib.survivor_selection.SurvivorSelection` |
| `SwapMutation` | `saealib.mutation.Swap` |
| `TchebycheffDecomposition` | `saealib.decomposition.Tchebycheff` |
| `ThinPlateSplineKernel` | `saealib.surrogate.rbf_kernel.ThinPlateSpline` |
| `ThresholdController` | `saealib.controller.Threshold` |
| `TopKBipartitionSet` | `saealib.surrogate.training_set.TopKBipartition` |
| `TopKEvaluation` | `saealib.evaluation_planner.TopK` |
| `TorchSurrogate` | `saealib.surrogate.Torch` |
| `TournamentSelection` | `saealib.parent_selection.Tournament` |
| `TrainingSet` | `saealib.surrogate.training_set.TrainingSet` |
| `Transition` | `saealib.transition.Transition` |
| `TransitionContext` | `saealib.transition.TransitionContext` |
| `TrueOnlyFeedback` | `saealib.feedback.TrueOnly` |
| `TruncationSelection` | `saealib.survivor_selection.Truncation` |
| `ViolationAggregator` | `saealib.problem.ViolationAggregator` |
| `WeightedSumComparator` | `saealib.comparator.WeightedSum` |
| `WeightedSumDecomposition` | `saealib.decomposition.WeightedSum` |
| `WinRateAcquisition` | `saealib.acquisition.WinRate` |
| `aggregate_replicates` | `saealib.evaluation_planner.aggregate_replicates` |
| `chain` | `saealib.transition.chain` |

## 公開パス

ルートと公開モジュールにあった旧パスと、現在の公開パスです。

| 変更前 | 変更後 |
|---|---|
| `saealib.AccuracyBasedSurrogateSwitcher` | `saealib.surrogate.switcher.AccuracyBasedSurrogateSwitcher` |
| `saealib.AccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.AccuracyEvaluator` |
| `saealib.AcquisitionFunction` | `saealib.acquisition.AcquisitionFunction` |
| `saealib.Algorithm` | `saealib.algorithm.Algorithm` |
| `saealib.ArchiveMixin` | `saealib.core.ArchiveMixin` |
| `saealib.ArchiveObjectiveSet` | `saealib.surrogate.training_set.ArchiveObjective` |
| `saealib.AsyncEvaluator` | `saealib.evaluator.Async` |
| `saealib.BatchExpectedImprovement` | `saealib.acquisition.BatchExpectedImprovement` |
| `saealib.BoundReflect` | `saealib.repair.BoundReflect` |
| `saealib.BoundReinit` | `saealib.repair.BoundReinit` |
| `saealib.BoundsScaling` | `saealib.transform.BoundsScaling` |
| `saealib.CORSDistance` | `saealib.acquisition.CORSDistance` |
| `saealib.Chain` | `saealib.transition.Chain` |
| `saealib.Comparator` | `saealib.comparator.Comparator` |
| `saealib.ComparatorWorstFallback` | `saealib.feedback.ComparatorWorstFallback` |
| `saealib.ComparisonSurrogate` | `saealib.surrogate.ComparisonSurrogate` |
| `saealib.CompositeAcquisition` | `saealib.acquisition.Composite` |
| `saealib.CompositeSurrogateManager` | `saealib.surrogate.manager.Composite` |
| `saealib.ConstraintObjectiveSet` | `saealib.surrogate.training_set.ConstraintObjective` |
| `saealib.ConstraintRule` | `saealib.comparator.constraint_rule.ConstraintRule` |
| `saealib.Controller` | `saealib.controller.Controller` |
| `saealib.Crossover` | `saealib.crossover.Crossover` |
| `saealib.CrossoverBLXAlpha` | `saealib.crossover.BLXAlpha` |
| `saealib.CrossoverCategorical` | `saealib.crossover.Categorical` |
| `saealib.CrossoverIntegerSBX` | `saealib.crossover.IntegerSBX` |
| `saealib.CrossoverOnePoint` | `saealib.crossover.OnePoint` |
| `saealib.CrossoverSBX` | `saealib.crossover.SBX` |
| `saealib.CrossoverTwoPoint` | `saealib.crossover.TwoPoint` |
| `saealib.CrossoverUniform` | `saealib.crossover.Uniform` |
| `saealib.CubicKernel` | `saealib.surrogate.rbf_kernel.Cubic` |
| `saealib.Decomposition` | `saealib.decomposition.Decomposition` |
| `saealib.DecompositionComparator` | `saealib.comparator.Decomposition` |
| `saealib.DirectStrategy` | `saealib.strategy.Direct` |
| `saealib.Dominator` | `saealib.comparator.dominator.Dominator` |
| `saealib.DuplicateElimination` | `saealib.algorithm.DuplicateElimination` |
| `saealib.EHVIAcquisition` | `saealib.acquisition.EHVI` |
| `saealib.EpsilonDominanceComparator` | `saealib.comparator.EpsilonDominance` |
| `saealib.EpsilonDominator` | `saealib.comparator.dominator.Epsilon` |
| `saealib.EpsilonSchedule` | `saealib.controller.EpsilonSchedule` |
| `saealib.EvaluateAll` | `saealib.evaluation_planner.EvaluateAll` |
| `saealib.EvaluateRequest` | `saealib.transition.EvaluateRows` |
| `saealib.EvaluationAdapter` | `saealib.evaluator.EvaluationAdapter` |
| `saealib.EvaluationErrorInfo` | `saealib.evaluator.EvaluationErrorInfo` |
| `saealib.EvaluationHandle` | `saealib.evaluator.EvaluationHandle` |
| `saealib.EvaluationLimits` | `saealib.evaluator.EvaluationLimits` |
| `saealib.EvaluationOutcome` | `saealib.transition.EvaluatedRows` |
| `saealib.EvaluationPlan` | `saealib.evaluation_planner.EvaluationPlan` |
| `saealib.EvaluationPlanner` | `saealib.evaluation_planner.EvaluationPlanner` |
| `saealib.EvaluationQuery` | `saealib.evaluator.EvaluationQuery` |
| `saealib.EvaluationRequest` | `saealib.evaluator.EvaluationRequest` |
| `saealib.EvaluationResult` | `saealib.evaluator.EvaluationResult` |
| `saealib.EvaluationStatus` | `saealib.evaluator.EvaluationStatus` |
| `saealib.EvaluationUpdate` | `saealib.evaluator.EvaluationUpdate` |
| `saealib.Evaluator` | `saealib.evaluator.Evaluator` |
| `saealib.ExpectedImprovement` | `saealib.acquisition.ExpectedImprovement` |
| `saealib.FeasibilityClassificationSet` | `saealib.surrogate.training_set.FeasibilityClassification` |
| `saealib.FeasibilityFirst` | `saealib.comparator.constraint_rule.FeasibilityFirst` |
| `saealib.FeedbackBuilder` | `saealib.feedback.FeedbackBuilder` |
| `saealib.FidelityEvaluation` | `saealib.evaluation_planner.Fidelity` |
| `saealib.FidelityPromotion` | `saealib.evaluation_planner.FidelityPromotion` |
| `saealib.FixedSchedule` | `saealib.controller.FixedSchedule` |
| `saealib.GA` | `saealib.algorithm.GA` |
| `saealib.GaussianKernel` | `saealib.surrogate.rbf_kernel.Gaussian` |
| `saealib.GenCtrlSwitcher` | `saealib.surrogate.switcher.GenCtrl` |
| `saealib.GenerationBasedStrategy` | `saealib.strategy.GenerationBased` |
| `saealib.GenomeGA` | `saealib.algorithm.GenomeGA` |
| `saealib.GenomeInitializer` | `saealib.initializer.Genome` |
| `saealib.GlobalSurrogateManager` | `saealib.surrogate.manager.Global` |
| `saealib.GradientRepair` | `saealib.repair.Gradient` |
| `saealib.HeldOutAccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.HeldOut` |
| `saealib.HypervolumeComparator` | `saealib.comparator.Hypervolume` |
| `saealib.IndividualBasedStrategy` | `saealib.strategy.IndividualBased` |
| `saealib.Initializer` | `saealib.initializer.Initializer` |
| `saealib.InverseDensityAcquisition` | `saealib.acquisition.InverseDensity` |
| `saealib.JoblibEvaluator` | `saealib.evaluator.Joblib` |
| `saealib.KFoldAccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.KFold` |
| `saealib.KNNConstraintObjectiveSet` | `saealib.surrogate.training_set.KNNConstraintObjective` |
| `saealib.KNNObjectiveSet` | `saealib.surrogate.training_set.KNNObjective` |
| `saealib.LHSInitializer` | `saealib.initializer.LHS` |
| `saealib.LOOAccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.LOO` |
| `saealib.LevelBasedSet` | `saealib.surrogate.training_set.LevelBased` |
| `saealib.LinearKernel` | `saealib.surrogate.rbf_kernel.Linear` |
| `saealib.LinearRankSelection` | `saealib.parent_selection.LinearRank` |
| `saealib.LocalSurrogateManager` | `saealib.surrogate.manager.Local` |
| `saealib.LogTransform` | `saealib.transform.Log` |
| `saealib.LowerConfidenceBound` | `saealib.acquisition.LowerConfidenceBound` |
| `saealib.ManagerSwitcher` | `saealib.surrogate.switcher.Manager` |
| `saealib.MaternKernel` | `saealib.surrogate.rbf_kernel.Matern` |
| `saealib.MaxUncertainty` | `saealib.acquisition.MaxUncertainty` |
| `saealib.MaximinDistanceAcquisition` | `saealib.acquisition.MaximinDistance` |
| `saealib.MeanPrediction` | `saealib.acquisition.MeanPrediction` |
| `saealib.MixedFeedback` | `saealib.feedback.Mixed` |
| `saealib.MultiquadricKernel` | `saealib.surrogate.rbf_kernel.Multiquadric` |
| `saealib.Mutation` | `saealib.mutation.Mutation` |
| `saealib.MutationCategorical` | `saealib.mutation.Categorical` |
| `saealib.MutationGaussian` | `saealib.mutation.Gaussian` |
| `saealib.MutationIntegerUniform` | `saealib.mutation.IntegerUniform` |
| `saealib.MutationPolynomial` | `saealib.mutation.Polynomial` |
| `saealib.MutationUniform` | `saealib.mutation.Uniform` |
| `saealib.NSGA2Comparator` | `saealib.comparator.NSGA2` |
| `saealib.NSGA3Comparator` | `saealib.comparator.NSGA3` |
| `saealib.NearestRows` | `saealib.surrogate.rows.Nearest` |
| `saealib.NoFeedback` | `saealib.feedback.NoFeedback` |
| `saealib.NoveltyAcquisition` | `saealib.acquisition.Novelty` |
| `saealib.OptimizationState` | `saealib.core.OptimizationState` |
| `saealib.OptimizationStrategy` | `saealib.strategy.OptimizationStrategy` |
| `saealib.OrderCrossover` | `saealib.crossover.Order` |
| `saealib.PBIDecomposition` | `saealib.decomposition.PBI` |
| `saealib.PSO` | `saealib.algorithm.PSO` |
| `saealib.PairwiseComparisonSet` | `saealib.surrogate.training_set.PairwiseComparison` |
| `saealib.PairwiseSurrogateManager` | `saealib.surrogate.manager.Pairwise` |
| `saealib.ParEGOAcquisition` | `saealib.acquisition.ParEGO` |
| `saealib.ParameterSchedule` | `saealib.controller.ParameterSchedule` |
| `saealib.ParentSelection` | `saealib.parent_selection.ParentSelection` |
| `saealib.ParetoComparator` | `saealib.comparator.Pareto` |
| `saealib.ParetoDominator` | `saealib.comparator.dominator.Pareto` |
| `saealib.ParetoMixin` | `saealib.core.ParetoMixin` |
| `saealib.Penalty` | `saealib.comparator.constraint_rule.Penalty` |
| `saealib.PendingEvaluation` | `saealib.evaluator.PendingEvaluation` |
| `saealib.PerCandidate` | `saealib.surrogate.fit_scope.PerCandidate` |
| `saealib.PerObjectiveSurrogate` | `saealib.surrogate.PerObjective` |
| `saealib.PointwiseAcquisition` | `saealib.acquisition.PointwiseAcquisition` |
| `saealib.PostCrossover` | `saealib.crossover.Post` |
| `saealib.PostFitComparisonSurrogate` | `saealib.surrogate.PostFitComparison` |
| `saealib.PostFitSurrogate` | `saealib.surrogate.PostFitSurrogate` |
| `saealib.PostMutation` | `saealib.mutation.Post` |
| `saealib.PreSelectionStrategy` | `saealib.strategy.PreSelection` |
| `saealib.PredictedFeedback` | `saealib.feedback.Predicted` |
| `saealib.PredictionChannel` | `saealib.PredictedQuantity` |
| `saealib.ProbabilityOfFeasibility` | `saealib.acquisition.ProbabilityOfFeasibility` |
| `saealib.ProblemView` | `saealib.core.ProblemView` |
| `saealib.ProductOfFeasibility` | `saealib.acquisition.ProductOfFeasibility` |
| `saealib.PymooAlgorithm` | `saealib.algorithm.Pymoo` |
| `saealib.PymooCrossover` | `saealib.crossover.Pymoo` |
| `saealib.PymooMutation` | `saealib.mutation.Pymoo` |
| `saealib.R2Score` | `saealib.surrogate.metric.R2Score` |
| `saealib.RBFKernel` | `saealib.surrogate.rbf_kernel.RBFKernel` |
| `saealib.RBFSurrogate` | `saealib.surrogate.RBF` |
| `saealib.RMSE` | `saealib.surrogate.metric.RMSE` |
| `saealib.RNSGA2Comparator` | `saealib.comparator.RNSGA2` |
| `saealib.RandomInitializer` | `saealib.initializer.Random` |
| `saealib.RangeScaling` | `saealib.transform.RangeScaling` |
| `saealib.RatioEvaluation` | `saealib.evaluation_planner.Ratio` |
| `saealib.ReferencePointComparisonSet` | `saealib.surrogate.training_set.ReferencePointComparison` |
| `saealib.RegressionSurrogate` | `saealib.surrogate.RegressionSurrogate` |
| `saealib.Repair` | `saealib.repair.Repair` |
| `saealib.RepeatedEvaluation` | `saealib.evaluation_planner.Repeated` |
| `saealib.ReplicateSummary` | `saealib.evaluation_planner.ReplicateSummary` |
| `saealib.RoleCallEvent` | `saealib.core.RoleCallEvent` |
| `saealib.SMSEGOAcquisition` | `saealib.acquisition.SMSEGO` |
| `saealib.SPEA2Comparator` | `saealib.comparator.SPEA2` |
| `saealib.SequenceMutation` | `saealib.mutation.Sequence` |
| `saealib.SequentialSelection` | `saealib.parent_selection.Sequential` |
| `saealib.SerialEvaluator` | `saealib.evaluator.Serial` |
| `saealib.SingleObjectiveComparator` | `saealib.comparator.SingleObjective` |
| `saealib.SklearnClassificationSurrogate` | `saealib.surrogate.SklearnClassificationSurrogate` |
| `saealib.SklearnGPRSurrogate` | `saealib.surrogate.SklearnGPR` |
| `saealib.SklearnLGBMSurrogate` | `saealib.surrogate.SklearnLGBM` |
| `saealib.SklearnNNSurrogate` | `saealib.surrogate.SklearnNN` |
| `saealib.SklearnRFCClassificationSurrogate` | `saealib.surrogate.SklearnRFCClassification` |
| `saealib.SklearnRFRSurrogate` | `saealib.surrogate.SklearnRFR` |
| `saealib.SklearnSVCClassificationSurrogate` | `saealib.surrogate.SklearnSVCClassification` |
| `saealib.SklearnSVMSurrogate` | `saealib.surrogate.SklearnSVM` |
| `saealib.SklearnSurrogate` | `saealib.surrogate.SklearnSurrogate` |
| `saealib.SklearnXGBSurrogate` | `saealib.surrogate.SklearnXGB` |
| `saealib.SmoothedController` | `saealib.controller.Smoothed` |
| `saealib.SobolInitializer` | `saealib.initializer.Sobol` |
| `saealib.SpearmanCorrelation` | `saealib.surrogate.metric.SpearmanCorrelation` |
| `saealib.StagedColumns` | `saealib.transition.StagedColumns` |
| `saealib.StagnationController` | `saealib.controller.Stagnation` |
| `saealib.StandardScaling` | `saealib.transform.StandardScaling` |
| `saealib.SteadyStateStrategy` | `saealib.strategy.SteadyState` |
| `saealib.StochasticRanking` | `saealib.comparator.constraint_rule.StochasticRanking` |
| `saealib.StrategySwitcher` | `saealib.surrogate.switcher.Strategy` |
| `saealib.Surrogate` | `saealib.surrogate.Surrogate` |
| `saealib.SurrogateAccuracyMetric` | `saealib.surrogate.metric.SurrogateAccuracyMetric` |
| `saealib.SurrogateManager` | `saealib.surrogate.manager.SurrogateManager` |
| `saealib.SurvivorSelection` | `saealib.survivor_selection.SurvivorSelection` |
| `saealib.SwapMutation` | `saealib.mutation.Swap` |
| `saealib.TchebycheffDecomposition` | `saealib.decomposition.Tchebycheff` |
| `saealib.ThinPlateSplineKernel` | `saealib.surrogate.rbf_kernel.ThinPlateSpline` |
| `saealib.ThresholdController` | `saealib.controller.Threshold` |
| `saealib.TopKBipartitionSet` | `saealib.surrogate.training_set.TopKBipartition` |
| `saealib.TopKEvaluation` | `saealib.evaluation_planner.TopK` |
| `saealib.TorchSurrogate` | `saealib.surrogate.Torch` |
| `saealib.TournamentSelection` | `saealib.parent_selection.Tournament` |
| `saealib.TrainingSet` | `saealib.surrogate.training_set.TrainingSet` |
| `saealib.Transition` | `saealib.transition.Transition` |
| `saealib.TransitionContext` | `saealib.transition.TransitionContext` |
| `saealib.TrueOnlyFeedback` | `saealib.feedback.TrueOnly` |
| `saealib.TruncationSelection` | `saealib.survivor_selection.Truncation` |
| `saealib.ViolationAggregator` | `saealib.problem.ViolationAggregator` |
| `saealib.WeightedSumComparator` | `saealib.comparator.WeightedSum` |
| `saealib.WeightedSumDecomposition` | `saealib.decomposition.WeightedSum` |
| `saealib.WinRateAcquisition` | `saealib.acquisition.WinRate` |
| `saealib.acquisition.CompositeAcquisition` | `saealib.acquisition.Composite` |
| `saealib.acquisition.EHVIAcquisition` | `saealib.acquisition.EHVI` |
| `saealib.acquisition.InverseDensityAcquisition` | `saealib.acquisition.InverseDensity` |
| `saealib.acquisition.MaximinDistanceAcquisition` | `saealib.acquisition.MaximinDistance` |
| `saealib.acquisition.NoveltyAcquisition` | `saealib.acquisition.Novelty` |
| `saealib.acquisition.ParEGOAcquisition` | `saealib.acquisition.ParEGO` |
| `saealib.acquisition.SMSEGOAcquisition` | `saealib.acquisition.SMSEGO` |
| `saealib.acquisition.WinRateAcquisition` | `saealib.acquisition.WinRate` |
| `saealib.acquisition.archive_based.InverseDensityAcquisition` | `saealib.acquisition.InverseDensity` |
| `saealib.acquisition.archive_based.MaximinDistanceAcquisition` | `saealib.acquisition.MaximinDistance` |
| `saealib.acquisition.archive_based.NoveltyAcquisition` | `saealib.acquisition.Novelty` |
| `saealib.acquisition.base.CompositeAcquisition` | `saealib.acquisition.Composite` |
| `saealib.acquisition.batch.BatchExpectedImprovement` | `saealib.acquisition.BatchExpectedImprovement` |
| `saealib.acquisition.ehvi.EHVIAcquisition` | `saealib.acquisition.EHVI` |
| `saealib.acquisition.ei.ExpectedImprovement` | `saealib.acquisition.ExpectedImprovement` |
| `saealib.acquisition.lcb.LowerConfidenceBound` | `saealib.acquisition.LowerConfidenceBound` |
| `saealib.acquisition.lcb.gp_ucb_beta_schedule` | `saealib.gp_ucb_beta_schedule` |
| `saealib.acquisition.mean.CORSDistance` | `saealib.acquisition.CORSDistance` |
| `saealib.acquisition.mean.CORSReference` | `saealib.acquisition.CORSReference` |
| `saealib.acquisition.mean.MeanPrediction` | `saealib.acquisition.MeanPrediction` |
| `saealib.acquisition.parego.ParEGOAcquisition` | `saealib.acquisition.ParEGO` |
| `saealib.acquisition.pof.ProbabilityOfFeasibility` | `saealib.acquisition.ProbabilityOfFeasibility` |
| `saealib.acquisition.pof.ProductOfFeasibility` | `saealib.acquisition.ProductOfFeasibility` |
| `saealib.acquisition.smsego.SMSEGOAcquisition` | `saealib.acquisition.SMSEGO` |
| `saealib.acquisition.uncertainty.MaxUncertainty` | `saealib.acquisition.MaxUncertainty` |
| `saealib.acquisition.winrate.WinRateAcquisition` | `saealib.acquisition.WinRate` |
| `saealib.aggregate_replicates` | `saealib.evaluation_planner.aggregate_replicates` |
| `saealib.algorithms.Algorithm` | `saealib.algorithm.Algorithm` |
| `saealib.algorithms.DeapGenerateUpdateAlgorithm` | `saealib.algorithm.DeapGenerateUpdate` |
| `saealib.algorithms.GA` | `saealib.algorithm.GA` |
| `saealib.algorithms.GenomeGA` | `saealib.algorithm.GenomeGA` |
| `saealib.algorithms.PSO` | `saealib.algorithm.PSO` |
| `saealib.algorithms.PymooAlgorithm` | `saealib.algorithm.Pymoo` |
| `saealib.algorithms.base.Algorithm` | `saealib.algorithm.Algorithm` |
| `saealib.algorithms.deap_algorithm.DeapGenerateUpdateAlgorithm` | `saealib.algorithm.DeapGenerateUpdate` |
| `saealib.algorithms.ga.GA` | `saealib.algorithm.GA` |
| `saealib.algorithms.genome_ga.GenomeGA` | `saealib.algorithm.GenomeGA` |
| `saealib.algorithms.pso.PSO` | `saealib.algorithm.PSO` |
| `saealib.algorithms.pymoo_algorithm.PymooAlgorithm` | `saealib.algorithm.Pymoo` |
| `saealib.benchmarks.dtlz.dtlz1` | `saealib.benchmarks.dtlz1` |
| `saealib.benchmarks.dtlz.dtlz2` | `saealib.benchmarks.dtlz2` |
| `saealib.benchmarks.dtlz.dtlz3` | `saealib.benchmarks.dtlz3` |
| `saealib.benchmarks.dtlz.dtlz4` | `saealib.benchmarks.dtlz4` |
| `saealib.benchmarks.dtlz.dtlz5` | `saealib.benchmarks.dtlz5` |
| `saealib.benchmarks.dtlz.dtlz6` | `saealib.benchmarks.dtlz6` |
| `saealib.benchmarks.dtlz.dtlz7` | `saealib.benchmarks.dtlz7` |
| `saealib.benchmarks.singleobj.ackley` | `saealib.benchmarks.ackley` |
| `saealib.benchmarks.singleobj.rastrigin` | `saealib.benchmarks.rastrigin` |
| `saealib.benchmarks.singleobj.rosenbrock` | `saealib.benchmarks.rosenbrock` |
| `saealib.benchmarks.singleobj.sphere` | `saealib.benchmarks.sphere` |
| `saealib.benchmarks.zdt.zdt1` | `saealib.benchmarks.zdt1` |
| `saealib.benchmarks.zdt.zdt2` | `saealib.benchmarks.zdt2` |
| `saealib.benchmarks.zdt.zdt3` | `saealib.benchmarks.zdt3` |
| `saealib.benchmarks.zdt.zdt4` | `saealib.benchmarks.zdt4` |
| `saealib.benchmarks.zdt.zdt5` | `saealib.benchmarks.zdt5` |
| `saealib.benchmarks.zdt.zdt6` | `saealib.benchmarks.zdt6` |
| `saealib.callback.events.AcquisitionEndEvent` | `saealib.AcquisitionEndEvent` |
| `saealib.callback.events.AcquisitionStartEvent` | `saealib.AcquisitionStartEvent` |
| `saealib.callback.events.ConfigurationChange` | `saealib.ConfigurationChange` |
| `saealib.callback.events.ConfigurationCommittedEvent` | `saealib.ConfigurationCommittedEvent` |
| `saealib.callback.events.Event` | `saealib.Event` |
| `saealib.callback.events.GenerationEndEvent` | `saealib.GenerationEndEvent` |
| `saealib.callback.events.GenerationStartEvent` | `saealib.GenerationStartEvent` |
| `saealib.callback.events.InitialEvaluationEndEvent` | `saealib.InitialEvaluationEndEvent` |
| `saealib.callback.events.InitialEvaluationStartEvent` | `saealib.InitialEvaluationStartEvent` |
| `saealib.callback.events.PostAskEvent` | `saealib.PostAskEvent` |
| `saealib.callback.events.PostCrossoverEvent` | `saealib.PostCrossoverEvent` |
| `saealib.callback.events.PostEvaluationEvent` | `saealib.PostEvaluationEvent` |
| `saealib.callback.events.PostEvaluationRequestEvent` | `saealib.PostEvaluationRequestEvent` |
| `saealib.callback.events.PostMutationEvent` | `saealib.PostMutationEvent` |
| `saealib.callback.events.PostSurrogateFitEvent` | `saealib.PostSurrogateFitEvent` |
| `saealib.callback.events.RunEndEvent` | `saealib.RunEndEvent` |
| `saealib.callback.events.RunStartEvent` | `saealib.RunStartEvent` |
| `saealib.callback.events.SurrogateEndEvent` | `saealib.SurrogateEndEvent` |
| `saealib.callback.events.SurrogateStartEvent` | `saealib.SurrogateStartEvent` |
| `saealib.callback.handlers.logging_generation` | `saealib.logging_generation` |
| `saealib.callback.handlers.logging_generation_hv` | `saealib.logging_generation_hv` |
| `saealib.callback.manager.CallbackManager` | `saealib.CallbackManager` |
| `saealib.chain` | `saealib.transition.chain` |
| `saealib.comparators.Comparator` | `saealib.comparator.Comparator` |
| `saealib.comparators.ConstraintRule` | `saealib.comparator.constraint_rule.ConstraintRule` |
| `saealib.comparators.Dominator` | `saealib.comparator.dominator.Dominator` |
| `saealib.comparators.EpsilonDominanceComparator` | `saealib.comparator.EpsilonDominance` |
| `saealib.comparators.EpsilonDominator` | `saealib.comparator.dominator.Epsilon` |
| `saealib.comparators.FeasibilityFirst` | `saealib.comparator.constraint_rule.FeasibilityFirst` |
| `saealib.comparators.HypervolumeComparator` | `saealib.comparator.Hypervolume` |
| `saealib.comparators.NSGA2Comparator` | `saealib.comparator.NSGA2` |
| `saealib.comparators.NSGA3Comparator` | `saealib.comparator.NSGA3` |
| `saealib.comparators.NonDominatedSorter` | `saealib.NonDominatedSorter` |
| `saealib.comparators.ParetoComparator` | `saealib.comparator.Pareto` |
| `saealib.comparators.ParetoDominator` | `saealib.comparator.dominator.Pareto` |
| `saealib.comparators.Penalty` | `saealib.comparator.constraint_rule.Penalty` |
| `saealib.comparators.RNSGA2Comparator` | `saealib.comparator.RNSGA2` |
| `saealib.comparators.SPEA2Comparator` | `saealib.comparator.SPEA2` |
| `saealib.comparators.SingleObjectiveComparator` | `saealib.comparator.SingleObjective` |
| `saealib.comparators.StochasticRanking` | `saealib.comparator.constraint_rule.StochasticRanking` |
| `saealib.comparators.WeightedSumComparator` | `saealib.comparator.WeightedSum` |
| `saealib.comparators.comparators.Comparator` | `saealib.comparator.Comparator` |
| `saealib.comparators.comparators.EpsilonDominanceComparator` | `saealib.comparator.EpsilonDominance` |
| `saealib.comparators.comparators.HypervolumeComparator` | `saealib.comparator.Hypervolume` |
| `saealib.comparators.comparators.NSGA2Comparator` | `saealib.comparator.NSGA2` |
| `saealib.comparators.comparators.NSGA3Comparator` | `saealib.comparator.NSGA3` |
| `saealib.comparators.comparators.ParetoComparator` | `saealib.comparator.Pareto` |
| `saealib.comparators.comparators.RNSGA2Comparator` | `saealib.comparator.RNSGA2` |
| `saealib.comparators.comparators.SPEA2Comparator` | `saealib.comparator.SPEA2` |
| `saealib.comparators.comparators.SingleObjectiveComparator` | `saealib.comparator.SingleObjective` |
| `saealib.comparators.comparators.WeightedSumComparator` | `saealib.comparator.WeightedSum` |
| `saealib.comparators.comparators.default_comparator` | `saealib.comparator.default_comparator` |
| `saealib.comparators.crowding_distance` | `saealib.crowding_distance` |
| `saealib.comparators.crowding_distance_all_fronts` | `saealib.crowding_distance_all_fronts` |
| `saealib.comparators.dda_non_dominated_sort` | `saealib.dda_non_dominated_sort` |
| `saealib.comparators.default_comparator` | `saealib.comparator.default_comparator` |
| `saealib.comparators.dominance.Dominator` | `saealib.comparator.dominator.Dominator` |
| `saealib.comparators.dominance.EpsilonDominator` | `saealib.comparator.dominator.Epsilon` |
| `saealib.comparators.dominance.ParetoDominator` | `saealib.comparator.dominator.Pareto` |
| `saealib.comparators.nds.NonDominatedSorter` | `saealib.NonDominatedSorter` |
| `saealib.comparators.nds.crowding_distance` | `saealib.crowding_distance` |
| `saealib.comparators.nds.crowding_distance_all_fronts` | `saealib.crowding_distance_all_fronts` |
| `saealib.comparators.nds.dda_non_dominated_sort` | `saealib.dda_non_dominated_sort` |
| `saealib.comparators.nds.non_dominated_sort` | `saealib.non_dominated_sort` |
| `saealib.comparators.nds.spea2_fitness` | `saealib.spea2_fitness` |
| `saealib.comparators.non_dominated_sort` | `saealib.non_dominated_sort` |
| `saealib.comparators.rules.ConstraintRule` | `saealib.comparator.constraint_rule.ConstraintRule` |
| `saealib.comparators.rules.FeasibilityFirst` | `saealib.comparator.constraint_rule.FeasibilityFirst` |
| `saealib.comparators.rules.Penalty` | `saealib.comparator.constraint_rule.Penalty` |
| `saealib.comparators.rules.StochasticRanking` | `saealib.comparator.constraint_rule.StochasticRanking` |
| `saealib.comparators.spea2_fitness` | `saealib.spea2_fitness` |
| `saealib.component.Attribute` | `saealib.core.Attribute` |
| `saealib.component.ComponentReference` | `saealib.core.ComponentReference` |
| `saealib.component.ComponentTree` | `saealib.core.ComponentTree` |
| `saealib.component.Configuration` | `saealib.core.Configuration` |
| `saealib.component.ConfigurationEntry` | `saealib.core.ConfigurationEntry` |
| `saealib.component.Index` | `saealib.core.Index` |
| `saealib.component.Key` | `saealib.core.Key` |
| `saealib.component.Position` | `saealib.core.Position` |
| `saealib.component.PositionSegment` | `saealib.core.PositionSegment` |
| `saealib.component.UnrecordedValue` | `saealib.core.UnrecordedValue` |
| `saealib.component.UnverifiedValue` | `saealib.core.UnverifiedValue` |
| `saealib.component.build_from_spec` | `saealib.core.build_from_spec` |
| `saealib.component.build_tree` | `saealib.core.build_tree` |
| `saealib.component.capture_configuration` | `saealib.core.capture_configuration` |
| `saealib.component.diagnostic_for` | `saealib.core.diagnostic_for` |
| `saealib.component.settable_parameters` | `saealib.core.settable_parameters` |
| `saealib.controllers.Controller` | `saealib.controller.Controller` |
| `saealib.controllers.EpsilonSchedule` | `saealib.controller.EpsilonSchedule` |
| `saealib.controllers.FixedSchedule` | `saealib.controller.FixedSchedule` |
| `saealib.controllers.ParameterSchedule` | `saealib.controller.ParameterSchedule` |
| `saealib.controllers.SmoothedController` | `saealib.controller.Smoothed` |
| `saealib.controllers.StagnationController` | `saealib.controller.Stagnation` |
| `saealib.controllers.ThresholdController` | `saealib.controller.Threshold` |
| `saealib.crossover.CrossoverBLXAlpha` | `saealib.crossover.BLXAlpha` |
| `saealib.crossover.CrossoverCategorical` | `saealib.crossover.Categorical` |
| `saealib.crossover.CrossoverIntegerSBX` | `saealib.crossover.IntegerSBX` |
| `saealib.crossover.CrossoverOnePoint` | `saealib.crossover.OnePoint` |
| `saealib.crossover.CrossoverSBX` | `saealib.crossover.SBX` |
| `saealib.crossover.CrossoverTwoPoint` | `saealib.crossover.TwoPoint` |
| `saealib.crossover.CrossoverUniform` | `saealib.crossover.Uniform` |
| `saealib.crossover.DeapCrossover` | `saealib.crossover.Deap` |
| `saealib.crossover.OrderCrossover` | `saealib.crossover.Order` |
| `saealib.crossover.PostCrossover` | `saealib.crossover.Post` |
| `saealib.crossover.PymooCrossover` | `saealib.crossover.Pymoo` |
| `saealib.crossover.crossover.Crossover` | `saealib.crossover.Crossover` |
| `saealib.crossover.crossover.CrossoverBLXAlpha` | `saealib.crossover.BLXAlpha` |
| `saealib.crossover.crossover.CrossoverCategorical` | `saealib.crossover.Categorical` |
| `saealib.crossover.crossover.CrossoverIntegerSBX` | `saealib.crossover.IntegerSBX` |
| `saealib.crossover.crossover.CrossoverOnePoint` | `saealib.crossover.OnePoint` |
| `saealib.crossover.crossover.CrossoverSBX` | `saealib.crossover.SBX` |
| `saealib.crossover.crossover.CrossoverTwoPoint` | `saealib.crossover.TwoPoint` |
| `saealib.crossover.crossover.CrossoverUniform` | `saealib.crossover.Uniform` |
| `saealib.crossover.crossover.PostCrossover` | `saealib.crossover.Post` |
| `saealib.crossover.deap_crossover.DeapCrossover` | `saealib.crossover.Deap` |
| `saealib.crossover.order.OrderCrossover` | `saealib.crossover.Order` |
| `saealib.crossover.pymoo_crossover.PymooCrossover` | `saealib.crossover.Pymoo` |
| `saealib.decomposition.DecompositionComparator` | `saealib.comparator.Decomposition` |
| `saealib.decomposition.PBIDecomposition` | `saealib.decomposition.PBI` |
| `saealib.decomposition.TchebycheffDecomposition` | `saealib.decomposition.Tchebycheff` |
| `saealib.decomposition.WeightedSumDecomposition` | `saealib.decomposition.WeightedSum` |
| `saealib.evaluators.AsyncEvaluator` | `saealib.evaluator.Async` |
| `saealib.evaluators.EvaluationAdapter` | `saealib.evaluator.EvaluationAdapter` |
| `saealib.evaluators.EvaluationErrorInfo` | `saealib.evaluator.EvaluationErrorInfo` |
| `saealib.evaluators.EvaluationHandle` | `saealib.evaluator.EvaluationHandle` |
| `saealib.evaluators.EvaluationLimits` | `saealib.evaluator.EvaluationLimits` |
| `saealib.evaluators.EvaluationQuery` | `saealib.evaluator.EvaluationQuery` |
| `saealib.evaluators.EvaluationRequest` | `saealib.evaluator.EvaluationRequest` |
| `saealib.evaluators.EvaluationResult` | `saealib.evaluator.EvaluationResult` |
| `saealib.evaluators.EvaluationStatus` | `saealib.evaluator.EvaluationStatus` |
| `saealib.evaluators.EvaluationUpdate` | `saealib.evaluator.EvaluationUpdate` |
| `saealib.evaluators.Evaluator` | `saealib.evaluator.Evaluator` |
| `saealib.evaluators.JoblibEvaluator` | `saealib.evaluator.Joblib` |
| `saealib.evaluators.PendingEvaluation` | `saealib.evaluator.PendingEvaluation` |
| `saealib.evaluators.SerialEvaluator` | `saealib.evaluator.Serial` |
| `saealib.execution.driving.Optimizer` | `saealib.execution.optimizer.Optimizer` |
| `saealib.execution.driving.Progress` | `saealib.strategy.Progress` |
| `saealib.execution.driving.Proposal` | `saealib.strategy.Proposal` |
| `saealib.execution.driving.ProposalResults` | `saealib.strategy.ProposalResults` |
| `saealib.execution.driving.StepStatus` | `saealib.execution.step_status.StepStatus` |
| `saealib.execution.position_problems` | `saealib.core.position_problems` |
| `saealib.execution.refuses_injected_rows` | `saealib.core.refuses_injected_rows` |
| `saealib.execution.same_evaluated_problem` | `saealib.core.same_evaluated_problem` |
| `saealib.execution.transition.Chain` | `saealib.transition.Chain` |
| `saealib.execution.transition.EvaluateRequest` | `saealib.transition.EvaluateRows` |
| `saealib.execution.transition.EvaluationOutcome` | `saealib.transition.EvaluatedRows` |
| `saealib.execution.transition.StagedColumns` | `saealib.transition.StagedColumns` |
| `saealib.execution.transition.Transition` | `saealib.transition.Transition` |
| `saealib.execution.transition.TransitionContext` | `saealib.transition.TransitionContext` |
| `saealib.execution.transition.chain` | `saealib.transition.chain` |
| `saealib.feedback.MixedFeedback` | `saealib.feedback.Mixed` |
| `saealib.feedback.PredictedFeedback` | `saealib.feedback.Predicted` |
| `saealib.feedback.TrueOnlyFeedback` | `saealib.feedback.TrueOnly` |
| `saealib.identity.CandidateIds` | `saealib.core.CandidateIds` |
| `saealib.identity.IDAllocator` | `saealib.core.IDAllocator` |
| `saealib.indicators.weight_vectors.uniform_weight_vectors` | `saealib.uniform_weight_vectors` |
| `saealib.initializers.GenomeInitializer` | `saealib.initializer.Genome` |
| `saealib.initializers.Initializer` | `saealib.initializer.Initializer` |
| `saealib.initializers.LHSInitializer` | `saealib.initializer.LHS` |
| `saealib.initializers.RandomInitializer` | `saealib.initializer.Random` |
| `saealib.initializers.SobolInitializer` | `saealib.initializer.Sobol` |
| `saealib.initializers.base.Initializer` | `saealib.initializer.Initializer` |
| `saealib.initializers.initializer.GenomeInitializer` | `saealib.initializer.Genome` |
| `saealib.initializers.initializer.LHSInitializer` | `saealib.initializer.LHS` |
| `saealib.initializers.initializer.RandomInitializer` | `saealib.initializer.Random` |
| `saealib.initializers.initializer.SobolInitializer` | `saealib.initializer.Sobol` |
| `saealib.mutation.DeapMutation` | `saealib.mutation.Deap` |
| `saealib.mutation.MutationCategorical` | `saealib.mutation.Categorical` |
| `saealib.mutation.MutationGaussian` | `saealib.mutation.Gaussian` |
| `saealib.mutation.MutationIntegerUniform` | `saealib.mutation.IntegerUniform` |
| `saealib.mutation.MutationPolynomial` | `saealib.mutation.Polynomial` |
| `saealib.mutation.MutationUniform` | `saealib.mutation.Uniform` |
| `saealib.mutation.PostMutation` | `saealib.mutation.Post` |
| `saealib.mutation.PymooMutation` | `saealib.mutation.Pymoo` |
| `saealib.mutation.SequenceMutation` | `saealib.mutation.Sequence` |
| `saealib.mutation.SwapMutation` | `saealib.mutation.Swap` |
| `saealib.mutation.deap_mutation.DeapMutation` | `saealib.mutation.Deap` |
| `saealib.mutation.mutation.Mutation` | `saealib.mutation.Mutation` |
| `saealib.mutation.mutation.MutationCategorical` | `saealib.mutation.Categorical` |
| `saealib.mutation.mutation.MutationGaussian` | `saealib.mutation.Gaussian` |
| `saealib.mutation.mutation.MutationIntegerUniform` | `saealib.mutation.IntegerUniform` |
| `saealib.mutation.mutation.MutationPolynomial` | `saealib.mutation.Polynomial` |
| `saealib.mutation.mutation.MutationUniform` | `saealib.mutation.Uniform` |
| `saealib.mutation.mutation.PostMutation` | `saealib.mutation.Post` |
| `saealib.mutation.pymoo_mutation.PymooMutation` | `saealib.mutation.Pymoo` |
| `saealib.mutation.representation.SequenceMutation` | `saealib.mutation.Sequence` |
| `saealib.mutation.representation.SwapMutation` | `saealib.mutation.Swap` |
| `saealib.planning.EvaluateAll` | `saealib.evaluation_planner.EvaluateAll` |
| `saealib.planning.EvaluationPlan` | `saealib.evaluation_planner.EvaluationPlan` |
| `saealib.planning.EvaluationPlanner` | `saealib.evaluation_planner.EvaluationPlanner` |
| `saealib.planning.FidelityEvaluation` | `saealib.evaluation_planner.Fidelity` |
| `saealib.planning.FidelityPromotion` | `saealib.evaluation_planner.FidelityPromotion` |
| `saealib.planning.RatioEvaluation` | `saealib.evaluation_planner.Ratio` |
| `saealib.planning.RepeatedEvaluation` | `saealib.evaluation_planner.Repeated` |
| `saealib.planning.ReplicateSummary` | `saealib.evaluation_planner.ReplicateSummary` |
| `saealib.planning.TopKEvaluation` | `saealib.evaluation_planner.TopK` |
| `saealib.planning.aggregate_replicates` | `saealib.evaluation_planner.aggregate_replicates` |
| `saealib.planning.select_ratio` | `saealib.evaluation_planner.select_ratio` |
| `saealib.planning.select_top_k` | `saealib.evaluation_planner.select_top_k` |
| `saealib.population.ArchiveMixin` | `saealib.core.ArchiveMixin` |
| `saealib.population.ParetoMixin` | `saealib.core.ParetoMixin` |
| `saealib.population.archive.Archive` | `saealib.Archive` |
| `saealib.population.archive.ArchiveMixin` | `saealib.core.ArchiveMixin` |
| `saealib.population.archive.ParetoArchive` | `saealib.ParetoArchive` |
| `saealib.population.archive.ParetoMixin` | `saealib.core.ParetoMixin` |
| `saealib.population.population.Individual` | `saealib.Individual` |
| `saealib.population.population.Population` | `saealib.Population` |
| `saealib.population.population.PopulationAttribute` | `saealib.PopulationAttribute` |
| `saealib.problem.ProblemView` | `saealib.core.ProblemView` |
| `saealib.problem.problem.Problem` | `saealib.Problem` |
| `saealib.problem.pymoo_problem.PymooProblem` | `saealib.PymooProblem` |
| `saealib.problem.view.ProblemView` | `saealib.core.ProblemView` |
| `saealib.repair.GradientRepair` | `saealib.repair.Gradient` |
| `saealib.repair.repair.BoundReflect` | `saealib.repair.BoundReflect` |
| `saealib.repair.repair.BoundReinit` | `saealib.repair.BoundReinit` |
| `saealib.repair.repair.GradientRepair` | `saealib.repair.Gradient` |
| `saealib.repair.repair.Repair` | `saealib.repair.Repair` |
| `saealib.repair.repair.repair_clipping` | `saealib.repair_clipping` |
| `saealib.selection.DuplicateElimination` | `saealib.algorithm.DuplicateElimination` |
| `saealib.selection.LinearRankSelection` | `saealib.parent_selection.LinearRank` |
| `saealib.selection.ParentSelection` | `saealib.parent_selection.ParentSelection` |
| `saealib.selection.SequentialSelection` | `saealib.parent_selection.Sequential` |
| `saealib.selection.SurvivorSelection` | `saealib.survivor_selection.SurvivorSelection` |
| `saealib.selection.TournamentSelection` | `saealib.parent_selection.Tournament` |
| `saealib.selection.TruncationSelection` | `saealib.survivor_selection.Truncation` |
| `saealib.selection.dedup.DuplicateElimination` | `saealib.algorithm.DuplicateElimination` |
| `saealib.selection.selection.LinearRankSelection` | `saealib.parent_selection.LinearRank` |
| `saealib.selection.selection.ParentSelection` | `saealib.parent_selection.ParentSelection` |
| `saealib.selection.selection.SequentialSelection` | `saealib.parent_selection.Sequential` |
| `saealib.selection.selection.SurvivorSelection` | `saealib.survivor_selection.SurvivorSelection` |
| `saealib.selection.selection.TournamentSelection` | `saealib.parent_selection.Tournament` |
| `saealib.selection.selection.TruncationSelection` | `saealib.survivor_selection.Truncation` |
| `saealib.space.BoundsService` | `saealib.core.BoundsService` |
| `saealib.space.CloneService` | `saealib.core.CloneService` |
| `saealib.space.ComparisonService` | `saealib.core.ComparisonService` |
| `saealib.space.DenseNumericView` | `saealib.core.DenseNumericView` |
| `saealib.space.DerivedSamplingService` | `saealib.core.DerivedSamplingService` |
| `saealib.space.DerivedValidationService` | `saealib.core.DerivedValidationService` |
| `saealib.space.DistanceService` | `saealib.core.DistanceService` |
| `saealib.space.EquivalenceService` | `saealib.core.EquivalenceService` |
| `saealib.space.FingerprintService` | `saealib.core.FingerprintService` |
| `saealib.space.GenomeCodec` | `saealib.core.GenomeCodec` |
| `saealib.space.SamplingService` | `saealib.core.SamplingService` |
| `saealib.space.ServiceRegistry` | `saealib.core.ServiceRegistry` |
| `saealib.space.ValidationResult` | `saealib.core.ValidationResult` |
| `saealib.space.ValidationService` | `saealib.core.ValidationService` |
| `saealib.space.object_space.ObjectSpace` | `saealib.space.ObjectSpace` |
| `saealib.space.permutation.PermutationSpace` | `saealib.space.PermutationSpace` |
| `saealib.space.sequence.SequenceSpace` | `saealib.space.SequenceSpace` |
| `saealib.space.services.BoundsService` | `saealib.core.BoundsService` |
| `saealib.space.services.CloneService` | `saealib.core.CloneService` |
| `saealib.space.services.ComparisonService` | `saealib.core.ComparisonService` |
| `saealib.space.services.DenseNumericView` | `saealib.core.DenseNumericView` |
| `saealib.space.services.DistanceService` | `saealib.core.DistanceService` |
| `saealib.space.services.EquivalenceService` | `saealib.core.EquivalenceService` |
| `saealib.space.services.FeatureEncoder` | `saealib.space.FeatureEncoder` |
| `saealib.space.services.FingerprintService` | `saealib.core.FingerprintService` |
| `saealib.space.services.GenomeCodec` | `saealib.core.GenomeCodec` |
| `saealib.space.services.SamplingService` | `saealib.core.SamplingService` |
| `saealib.space.services.ValidationService` | `saealib.core.ValidationService` |
| `saealib.space.space.SearchSpace` | `saealib.space.SearchSpace` |
| `saealib.space.space.ServiceRegistry` | `saealib.core.ServiceRegistry` |
| `saealib.space.space.ValidationResult` | `saealib.core.ValidationResult` |
| `saealib.space.vector.VectorSpace` | `saealib.space.VectorSpace` |
| `saealib.strategies.DirectStrategy` | `saealib.strategy.Direct` |
| `saealib.strategies.GenerationBasedStrategy` | `saealib.strategy.GenerationBased` |
| `saealib.strategies.IndividualBasedStrategy` | `saealib.strategy.IndividualBased` |
| `saealib.strategies.OptimizationStrategy` | `saealib.strategy.OptimizationStrategy` |
| `saealib.strategies.PreSelectionStrategy` | `saealib.strategy.PreSelection` |
| `saealib.strategies.SteadyStateStrategy` | `saealib.strategy.SteadyState` |
| `saealib.strategies.base.OptimizationStrategy` | `saealib.strategy.OptimizationStrategy` |
| `saealib.strategies.direct.DirectStrategy` | `saealib.strategy.Direct` |
| `saealib.strategies.direct.SteadyStateStrategy` | `saealib.strategy.SteadyState` |
| `saealib.strategies.gb.GenerationBasedStrategy` | `saealib.strategy.GenerationBased` |
| `saealib.strategies.ib.IndividualBasedStrategy` | `saealib.strategy.IndividualBased` |
| `saealib.strategies.ps.PreSelectionStrategy` | `saealib.strategy.PreSelection` |
| `saealib.surrogate.AccuracyBasedSurrogateSwitcher` | `saealib.surrogate.switcher.AccuracyBasedSurrogateSwitcher` |
| `saealib.surrogate.AccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.AccuracyEvaluator` |
| `saealib.surrogate.AllRows` | `saealib.surrogate.rows.AllRows` |
| `saealib.surrogate.ArchiveObjectiveSet` | `saealib.surrogate.training_set.ArchiveObjective` |
| `saealib.surrogate.CompositeSurrogateManager` | `saealib.surrogate.manager.Composite` |
| `saealib.surrogate.ConstraintObjectiveSet` | `saealib.surrogate.training_set.ConstraintObjective` |
| `saealib.surrogate.CubicKernel` | `saealib.surrogate.rbf_kernel.Cubic` |
| `saealib.surrogate.Data` | `saealib.surrogate.training_set.Data` |
| `saealib.surrogate.FeasibilityClassificationSet` | `saealib.surrogate.training_set.FeasibilityClassification` |
| `saealib.surrogate.FitScope` | `saealib.surrogate.fit_scope.FitScope` |
| `saealib.surrogate.GaussianKernel` | `saealib.surrogate.rbf_kernel.Gaussian` |
| `saealib.surrogate.GenCtrlSwitcher` | `saealib.surrogate.switcher.GenCtrl` |
| `saealib.surrogate.GlobalSurrogateManager` | `saealib.surrogate.manager.Global` |
| `saealib.surrogate.HeldOutAccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.HeldOut` |
| `saealib.surrogate.KFoldAccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.KFold` |
| `saealib.surrogate.KNNConstraintObjectiveSet` | `saealib.surrogate.training_set.KNNConstraintObjective` |
| `saealib.surrogate.KNNObjectiveSet` | `saealib.surrogate.training_set.KNNObjective` |
| `saealib.surrogate.LOOAccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.LOO` |
| `saealib.surrogate.LevelBasedSet` | `saealib.surrogate.training_set.LevelBased` |
| `saealib.surrogate.LinearKernel` | `saealib.surrogate.rbf_kernel.Linear` |
| `saealib.surrogate.LocalSurrogateManager` | `saealib.surrogate.manager.Local` |
| `saealib.surrogate.ManagerSwitcher` | `saealib.surrogate.switcher.Manager` |
| `saealib.surrogate.MaternKernel` | `saealib.surrogate.rbf_kernel.Matern` |
| `saealib.surrogate.MultiquadricKernel` | `saealib.surrogate.rbf_kernel.Multiquadric` |
| `saealib.surrogate.NearestRows` | `saealib.surrogate.rows.Nearest` |
| `saealib.surrogate.PairwiseComparisonSet` | `saealib.surrogate.training_set.PairwiseComparison` |
| `saealib.surrogate.PairwiseSurrogateManager` | `saealib.surrogate.manager.Pairwise` |
| `saealib.surrogate.PerCandidate` | `saealib.surrogate.fit_scope.PerCandidate` |
| `saealib.surrogate.PerObjectiveSurrogate` | `saealib.surrogate.PerObjective` |
| `saealib.surrogate.PopulationRows` | `saealib.surrogate.rows.PopulationRows` |
| `saealib.surrogate.PostFitComparisonSurrogate` | `saealib.surrogate.PostFitComparison` |
| `saealib.surrogate.PredictionChannel` | `saealib.PredictedQuantity` |
| `saealib.surrogate.PredictionTarget` | `saealib.surrogate.training_set.PredictionTarget` |
| `saealib.surrogate.R2Score` | `saealib.surrogate.metric.R2Score` |
| `saealib.surrogate.RBFKernel` | `saealib.surrogate.rbf_kernel.RBFKernel` |
| `saealib.surrogate.RBFSurrogate` | `saealib.surrogate.RBF` |
| `saealib.surrogate.RMSE` | `saealib.surrogate.metric.RMSE` |
| `saealib.surrogate.ReferencePointComparisonSet` | `saealib.surrogate.training_set.ReferencePointComparison` |
| `saealib.surrogate.RowSelector` | `saealib.surrogate.rows.RowSelector` |
| `saealib.surrogate.Shared` | `saealib.surrogate.fit_scope.Shared` |
| `saealib.surrogate.SingleSurrogateManager` | `saealib.surrogate.manager.Single` |
| `saealib.surrogate.SklearnGPRSurrogate` | `saealib.surrogate.SklearnGPR` |
| `saealib.surrogate.SklearnLGBMSurrogate` | `saealib.surrogate.SklearnLGBM` |
| `saealib.surrogate.SklearnNNSurrogate` | `saealib.surrogate.SklearnNN` |
| `saealib.surrogate.SklearnRFCClassificationSurrogate` | `saealib.surrogate.SklearnRFCClassification` |
| `saealib.surrogate.SklearnRFRSurrogate` | `saealib.surrogate.SklearnRFR` |
| `saealib.surrogate.SklearnSVCClassificationSurrogate` | `saealib.surrogate.SklearnSVCClassification` |
| `saealib.surrogate.SklearnSVMSurrogate` | `saealib.surrogate.SklearnSVM` |
| `saealib.surrogate.SklearnXGBSurrogate` | `saealib.surrogate.SklearnXGB` |
| `saealib.surrogate.SpearmanCorrelation` | `saealib.surrogate.metric.SpearmanCorrelation` |
| `saealib.surrogate.StrategySwitcher` | `saealib.surrogate.switcher.Strategy` |
| `saealib.surrogate.SurrogateAccuracy` | `saealib.SurrogateAccuracy` |
| `saealib.surrogate.SurrogateAccuracyMetric` | `saealib.surrogate.metric.SurrogateAccuracyMetric` |
| `saealib.surrogate.SurrogateManager` | `saealib.surrogate.manager.SurrogateManager` |
| `saealib.surrogate.ThinPlateSplineKernel` | `saealib.surrogate.rbf_kernel.ThinPlateSpline` |
| `saealib.surrogate.TopKBipartitionSet` | `saealib.surrogate.training_set.TopKBipartition` |
| `saealib.surrogate.TorchSurrogate` | `saealib.surrogate.Torch` |
| `saealib.surrogate.TrainingData` | `saealib.TrainingData` |
| `saealib.surrogate.TrainingSet` | `saealib.surrogate.training_set.TrainingSet` |
| `saealib.surrogate.accuracy.AccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.AccuracyEvaluator` |
| `saealib.surrogate.accuracy.HeldOutAccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.HeldOut` |
| `saealib.surrogate.accuracy.KFoldAccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.KFold` |
| `saealib.surrogate.accuracy.LOOAccuracyEvaluator` | `saealib.surrogate.accuracy_evaluator.LOO` |
| `saealib.surrogate.accuracy.R2Score` | `saealib.surrogate.metric.R2Score` |
| `saealib.surrogate.accuracy.RMSE` | `saealib.surrogate.metric.RMSE` |
| `saealib.surrogate.accuracy.SpearmanCorrelation` | `saealib.surrogate.metric.SpearmanCorrelation` |
| `saealib.surrogate.accuracy.SurrogateAccuracy` | `saealib.SurrogateAccuracy` |
| `saealib.surrogate.accuracy.SurrogateAccuracyMetric` | `saealib.surrogate.metric.SurrogateAccuracyMetric` |
| `saealib.surrogate.base.PostFitComparisonSurrogate` | `saealib.surrogate.PostFitComparison` |
| `saealib.surrogate.learning.AllRows` | `saealib.surrogate.rows.AllRows` |
| `saealib.surrogate.learning.Data` | `saealib.surrogate.training_set.Data` |
| `saealib.surrogate.learning.F` | `saealib.surrogate.training_set.F` |
| `saealib.surrogate.learning.FitScope` | `saealib.surrogate.fit_scope.FitScope` |
| `saealib.surrogate.learning.G` | `saealib.surrogate.training_set.G` |
| `saealib.surrogate.learning.NearestRows` | `saealib.surrogate.rows.Nearest` |
| `saealib.surrogate.learning.PerCandidate` | `saealib.surrogate.fit_scope.PerCandidate` |
| `saealib.surrogate.learning.PopulationRows` | `saealib.surrogate.rows.PopulationRows` |
| `saealib.surrogate.learning.PredictionTarget` | `saealib.surrogate.training_set.PredictionTarget` |
| `saealib.surrogate.learning.RowSelector` | `saealib.surrogate.rows.RowSelector` |
| `saealib.surrogate.learning.Shared` | `saealib.surrogate.fit_scope.Shared` |
| `saealib.surrogate.manager.CompositeSurrogateManager` | `saealib.surrogate.manager.Composite` |
| `saealib.surrogate.manager.GlobalSurrogateManager` | `saealib.surrogate.manager.Global` |
| `saealib.surrogate.manager.LocalSurrogateManager` | `saealib.surrogate.manager.Local` |
| `saealib.surrogate.manager.PairwiseSurrogateManager` | `saealib.surrogate.manager.Pairwise` |
| `saealib.surrogate.per_objective.PerObjectiveSurrogate` | `saealib.surrogate.PerObjective` |
| `saealib.surrogate.prediction.PredictionChannel` | `saealib.surrogate.PredictedQuantity` |
| `saealib.surrogate.prediction.SurrogatePrediction` | `saealib.surrogate.SurrogatePrediction` |
| `saealib.surrogate.product_combine` | `saealib.product_combine` |
| `saealib.surrogate.rank_weighted_combine` | `saealib.rank_weighted_combine` |
| `saealib.surrogate.rbf.RBFSurrogate` | `saealib.surrogate.RBF` |
| `saealib.surrogate.rbf_kernels.CubicKernel` | `saealib.surrogate.rbf_kernel.Cubic` |
| `saealib.surrogate.rbf_kernels.GaussianKernel` | `saealib.surrogate.rbf_kernel.Gaussian` |
| `saealib.surrogate.rbf_kernels.LinearKernel` | `saealib.surrogate.rbf_kernel.Linear` |
| `saealib.surrogate.rbf_kernels.MaternKernel` | `saealib.surrogate.rbf_kernel.Matern` |
| `saealib.surrogate.rbf_kernels.MultiquadricKernel` | `saealib.surrogate.rbf_kernel.Multiquadric` |
| `saealib.surrogate.rbf_kernels.RBFKernel` | `saealib.surrogate.rbf_kernel.RBFKernel` |
| `saealib.surrogate.rbf_kernels.ThinPlateSplineKernel` | `saealib.surrogate.rbf_kernel.ThinPlateSpline` |
| `saealib.surrogate.single.SingleSurrogateManager` | `saealib.surrogate.manager.Single` |
| `saealib.surrogate.sklearn_surrogate.SklearnClassificationSurrogate` | `saealib.surrogate.SklearnClassificationSurrogate` |
| `saealib.surrogate.sklearn_surrogate.SklearnGPRSurrogate` | `saealib.surrogate.SklearnGPR` |
| `saealib.surrogate.sklearn_surrogate.SklearnLGBMSurrogate` | `saealib.surrogate.SklearnLGBM` |
| `saealib.surrogate.sklearn_surrogate.SklearnNNSurrogate` | `saealib.surrogate.SklearnNN` |
| `saealib.surrogate.sklearn_surrogate.SklearnRFCClassificationSurrogate` | `saealib.surrogate.SklearnRFCClassification` |
| `saealib.surrogate.sklearn_surrogate.SklearnRFRSurrogate` | `saealib.surrogate.SklearnRFR` |
| `saealib.surrogate.sklearn_surrogate.SklearnSVCClassificationSurrogate` | `saealib.surrogate.SklearnSVCClassification` |
| `saealib.surrogate.sklearn_surrogate.SklearnSVMSurrogate` | `saealib.surrogate.SklearnSVM` |
| `saealib.surrogate.sklearn_surrogate.SklearnSurrogate` | `saealib.surrogate.SklearnSurrogate` |
| `saealib.surrogate.sklearn_surrogate.SklearnXGBSurrogate` | `saealib.surrogate.SklearnXGB` |
| `saealib.surrogate.switching.AccuracyBasedSurrogateSwitcher` | `saealib.surrogate.switcher.AccuracyBasedSurrogateSwitcher` |
| `saealib.surrogate.switching.GenCtrlSwitcher` | `saealib.surrogate.switcher.GenCtrl` |
| `saealib.surrogate.switching.ManagerSwitcher` | `saealib.surrogate.switcher.Manager` |
| `saealib.surrogate.switching.StrategySwitcher` | `saealib.surrogate.switcher.Strategy` |
| `saealib.surrogate.torch_surrogate.TorchSurrogate` | `saealib.surrogate.Torch` |
| `saealib.surrogate.training_set.ArchiveObjectiveSet` | `saealib.surrogate.training_set.ArchiveObjective` |
| `saealib.surrogate.training_set.ConstraintObjectiveSet` | `saealib.surrogate.training_set.ConstraintObjective` |
| `saealib.surrogate.training_set.FeasibilityClassificationSet` | `saealib.surrogate.training_set.FeasibilityClassification` |
| `saealib.surrogate.training_set.KNNConstraintObjectiveSet` | `saealib.surrogate.training_set.KNNConstraintObjective` |
| `saealib.surrogate.training_set.KNNObjectiveSet` | `saealib.surrogate.training_set.KNNObjective` |
| `saealib.surrogate.training_set.LevelBasedSet` | `saealib.surrogate.training_set.LevelBased` |
| `saealib.surrogate.training_set.PairwiseComparisonSet` | `saealib.surrogate.training_set.PairwiseComparison` |
| `saealib.surrogate.training_set.ReferencePointComparisonSet` | `saealib.surrogate.training_set.ReferencePointComparison` |
| `saealib.surrogate.training_set.TopKBipartitionSet` | `saealib.surrogate.training_set.TopKBipartition` |
| `saealib.transforms.BoundsScaling` | `saealib.transform.BoundsScaling` |
| `saealib.transforms.LogTransform` | `saealib.transform.Log` |
| `saealib.transforms.RangeScaling` | `saealib.transform.RangeScaling` |
| `saealib.transforms.Scaling` | `saealib.transform.Scaling` |
| `saealib.transforms.StandardScaling` | `saealib.transform.StandardScaling` |
| `saealib.transforms.Transform` | `saealib.transform.Transform` |

## レジストリ名

組み込みコンポーネントの旧レジストリ名と、現在のモジュール修飾名です。

| 変更前 | 変更後 |
|---|---|
| `AllRows` | `surrogate.rows.AllRows` |
| `BatchExpectedImprovement` | `acquisition.BatchExpectedImprovement` |
| `BoundReflect` | `repair.BoundReflect` |
| `BoundReinit` | `repair.BoundReinit` |
| `BoundsScaling` | `transform.BoundsScaling` |
| `CORSDistance` | `acquisition.CORSDistance` |
| `ComparatorWorstFallback` | `feedback.ComparatorWorstFallback` |
| `CrossoverBLXAlpha` | `crossover.BLXAlpha` |
| `CubicKernel` | `surrogate.rbf_kernel.Cubic` |
| `DirectStrategy` | `strategy.Direct` |
| `EvaluateAll` | `evaluation_planner.EvaluateAll` |
| `F` | `surrogate.training_set.F` |
| `FidelityEvaluation` | `evaluation_planner.Fidelity` |
| `FidelityPromotion` | `evaluation_planner.FidelityPromotion` |
| `G` | `surrogate.training_set.G` |
| `GA` | `algorithm.GA` |
| `GaussianKernel` | `surrogate.rbf_kernel.Gaussian` |
| `GenerationBasedStrategy` | `strategy.GenerationBased` |
| `GradientRepair` | `repair.Gradient` |
| `IndividualBasedStrategy` | `strategy.IndividualBased` |
| `Islands` | `execution.Islands` |
| `KNNObjectiveSet` | `surrogate.training_set.KNNObjective` |
| `LinearKernel` | `surrogate.rbf_kernel.Linear` |
| `LocalSurrogateManager` | `surrogate.manager.Local` |
| `LogTransform` | `transform.Log` |
| `MaternKernel` | `surrogate.rbf_kernel.Matern` |
| `MeanPrediction` | `acquisition.MeanPrediction` |
| `MixedFeedback` | `feedback.Mixed` |
| `MultiquadricKernel` | `surrogate.rbf_kernel.Multiquadric` |
| `MutationUniform` | `mutation.Uniform` |
| `NearestRows` | `surrogate.rows.Nearest` |
| `NoFeedback` | `feedback.NoFeedback` |
| `Optimizer` | `execution.optimizer.Optimizer` |
| `OrderCrossover` | `crossover.Order` |
| `PSO` | `algorithm.PSO` |
| `PerCandidate` | `surrogate.fit_scope.PerCandidate` |
| `PopulationRows` | `surrogate.rows.PopulationRows` |
| `PreSelectionStrategy` | `strategy.PreSelection` |
| `PredictedFeedback` | `feedback.Predicted` |
| `RBFSurrogate` | `surrogate.RBF` |
| `RangeScaling` | `transform.RangeScaling` |
| `RatioEvaluation` | `evaluation_planner.Ratio` |
| `RepeatedEvaluation` | `evaluation_planner.Repeated` |
| `SequenceMutation` | `mutation.Sequence` |
| `SequentialSelection` | `parent_selection.Sequential` |
| `Shared` | `surrogate.fit_scope.Shared` |
| `SingleSurrogateManager` | `surrogate.manager.Single` |
| `StandardScaling` | `transform.StandardScaling` |
| `SteadyStateStrategy` | `strategy.SteadyState` |
| `SwapMutation` | `mutation.Swap` |
| `Termination` | `termination.Termination` |
| `ThinPlateSplineKernel` | `surrogate.rbf_kernel.ThinPlateSpline` |
| `TopKEvaluation` | `evaluation_planner.TopK` |
| `TrueOnlyFeedback` | `feedback.TrueOnly` |
| `TruncationSelection` | `survivor_selection.Truncation` |
| `ViolationAggregator` | `problem.ViolationAggregator` |
| `WinRateAcquisition` | `acquisition.WinRate` |
| `f_target` | `termination.f_target` |
| `max_fe` | `termination.max_fe` |
| `max_gen` | `termination.max_gen` |
| `max_steps` | `termination.max_steps` |
| `stalled` | `termination.stalled` |

## シグネチャとキーワード引数

引数名やキーワード位置が変わった公開呼び出し可能オブジェクトとメソッドです。

| 変更前 | 変更後 | 引数の変更 |
|---|---|---|
| `saealib.DirectStrategy` | `saealib.strategy.Direct` | `feedback_builder` → `feedback` |
| `saealib.GenerationBasedStrategy` | `saealib.strategy.GenerationBased` | `feedback_builder` → `feedback` |
| `saealib.IndividualBasedStrategy` | `saealib.strategy.IndividualBased` | `feedback_builder` → `feedback` |
| `saealib.PreSelectionStrategy` | `saealib.strategy.PreSelection` | `feedback_builder` → `feedback` |
| `saealib.SteadyStateStrategy` | `saealib.strategy.SteadyState` | `feedback_builder` → `feedback` |
| `saealib.minimize` | `saealib.minimize` | `history_channels` → `record` |
| `saealib.maximize` | `saealib.maximize` | `history_channels` → `record` |
| `saealib.Optimizer.create_runtime` | `saealib.Optimizer.create_runtime` | `history_channels` → `record` |
| `saealib.Islands.create_runtime` | `saealib.Islands.create_runtime` | `history_channels` → `record` |
| `saealib.experiment.run_trial` | `saealib.experiment.run_trial` | `history_channels` → `record` |
| `saealib.experiment.ExperimentConfig` | `saealib.experiment.ExperimentConfig` | `history_channels` → `record` |
| `saealib.execution.History` | `saealib.execution.History` | `channels` → `tables` |
| `saealib.SurrogatePrediction` | `saealib.SurrogatePrediction` | `channels` → `quantities` |
| `saealib.Result.history_series` | `saealib.Result.history_series` | `channel` → `table` |
| `saealib.viz.plot_history` | `saealib.viz.plot_history` | `channel` → `table` |

## メンバー、属性、診断

改名されたメソッド、属性、引数、診断コードです。

| 種別 | 変更前 | 変更後 | 変更 |
|---|---|---|---|
| メソッド改名 | `saealib.execution.History.channel` | `saealib.execution.History.table` | — |
| メソッド改名 | `saealib.SurrogatePrediction.select_channel` | `saealib.SurrogatePrediction.select_quantity` | — |
| 引数 | `saealib.execution.History.records` | `saealib.execution.History.records` | `channel` → `table` |
| 引数 | `saealib.execution.History.append` | `saealib.execution.History.append` | `channel` → `table` |
| 引数 | `saealib.execution.History.append_block` | `saealib.execution.History.append_block` | `channel` → `table` |
| 引数 | `saealib.execution.History.blocks` | `saealib.execution.History.blocks` | `channel` → `table` |
| 引数 | `saealib.execution.History.get` | `saealib.execution.History.get` | `channel` → `table` |
| 属性 | `saealib.acquisition.AcquisitionFunction.channels` | `saealib.acquisition.AcquisitionFunction.quantities` | — |
| 属性 | `saealib.acquisition.CompositeAcquisition.channels` | `saealib.acquisition.Composite.quantities` | — |
| 属性 | `saealib.SurrogatePrediction.channels` | `saealib.SurrogatePrediction.quantities` | — |
| 診断コード | `missing_acquisition_channel` | `missing_acquisition_quantity` | — |
| 診断コード | `cannot_verify_acquisition_channel` | `cannot_verify_acquisition_quantity` | — |

## 設定と保存ファイル

プリセット、レジストリ、実験設定、履歴、保存ファイルで使うキーと設定の変更です。

| 種別 | 変更前 | 変更後 | 説明 |
|---|---|---|---|
| プリセット | `schema_version: 1, 2, or 3 (or omitted)` | `schema_version: 4` | 保存済みプリセットは読み込み後に検証前に一度だけ変換され、保存時は常にバージョン4を書きます。 |
| プリセット | `feedback_builder key in a saved preset` | `feedback key in a saved preset` | 同じ読み込み境界でコンポーネント名、feedback_builderキー、古いスキーマバージョンを変換します。直すのは名前だけで、変更された引数は従来どおり通常のエラーになります。乱数ストリームはコンポーネント木の中の位置から作られるため、位置がstrategy.feedback_builderからstrategy.feedbackに変わったことで、乱数を使う独自のフィードバックは同じシードでも異なる値を返すことがあります。 |
| レジストリ | `unqualified built-in registry name` | `module-qualified built-in registry name` | 組み込み名は初回参照時に公開モジュールへ遅延解決されます。独自登録はクラス名またはregister(name=...)の明示名を保ちます。 |
| 実験設定 | `history_channels key in experiment YAML, trial meta.json, and HDF5 attributes` | `record key` | `ExperimentConfig.from_yaml()`と`read_hdf5_trial()`は読み込み境界で以前のトップレベルの`history_channels`キーを`record`に変換し、両方を含む文書は拒否します。新しい実験YAML、試行の`meta.json`、HDF5メタデータは`record`を書き、既存の`meta.json`は読み込みも変換も行いません。ExperimentConfigはrecord属性を持ちます。 |
| 呼び出し | `strategy keyword feedback_builder=... and position strategy.feedback_builder` | `feedback=... and position strategy.feedback` | 戦略のコンストラクタ、プリセット、診断、位置はfeedbackを使います。 |
| メソッド | `History(channels=...), History.channel(), and channel= on History records methods` | `History(tables=...), History.table(), and table= on History records methods` | records、append、append_block、blocks、getの引数はテーブル名です。 |
| メソッド | `SurrogatePrediction(channels=...), SurrogatePrediction.channels, and select_channel()` | `SurrogatePrediction(quantities=...), SurrogatePrediction.quantities, and select_quantity()` | PredictionChannelはPredictedQuantityに改名され、獲得関数の宣言は予測量名にquantitiesを使います。 |
| メソッド | `Result.history_series(channel=...) and plot_history(channel=...)` | `Result.history_series(table=...) and plot_history(table=...)` | x引数と位置指定のvalue引数は変わりません。 |

## 文字列リテラルになった定数

ルートから公開されていた文字列定数と、代わりに使う文字列リテラルです。

| 変更前 | 変更後 |
|---|---|
| `saealib.BEHAVIOR` | `'behavior'` |
| `saealib.CANCELLED` | `'cancelled'` |
| `saealib.CONSTRAINT` | `'constraint'` |
| `saealib.COST` | `'cost'` |
| `saealib.CV` | `'cv'` |
| `saealib.FAILED` | `'failed'` |
| `saealib.FEATURE` | `'feature'` |
| `saealib.HUMAN` | `'human'` |
| `saealib.IMPUTED` | `'imputed'` |
| `saealib.OBJECTIVE` | `'objective'` |
| `saealib.OK` | `'ok'` |
| `saealib.SIMULATOR` | `'simulator'` |
| `saealib.SURROGATE` | `'surrogate'` |
| `saealib.TIMEOUT` | `'timeout'` |
| `saealib.TRUE` | `'true'` |
<!-- END GENERATED MIGRATION TABLES -->
