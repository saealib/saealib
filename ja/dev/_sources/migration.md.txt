---
primary_layer: cross
related_layers: [layer1, layer2, layer3, layer4]
page_type: guide
---

# 移行ガイド

このページは、以前の`0.2.0`ベータ（基準コミット`df97a8bb7`）の公開APIと現在の公開APIの対応を示します。コンポーネント、基底クラス、コントローラーは単数形の種類モジュールに置かれ、`import saealib as sl`を使って`sl.crossover.SBX`のように参照します（以前の`sl.CrossoverSBX`や`sl.crossover.CrossoverSBX`の代わりです）。入口、イベント、コマンド、問題定義、終了条件、例外、共有データ型はルートに残ります。

Pythonの旧名には動作するエイリアスがありません。古いモジュールパスをimportしたり`importlib.util.find_spec()`で調べたりすると、新しい場所を示す`ModuleNotFoundError`になり、移動先がない場合は公開をやめたことを示します。`from`による古い名前のimportも同様です。古い属性やメソッドを読むと`AttributeError`になり、組み込みコンポーネントの古い属性への代入や宣言は`ConfigurationError`、`feedback_builder=`、`history_channels=`、`channels=`のような古いコンストラクタ・関数のキーワード引数は`TypeError`になり、いずれも現在の綴りを示します。レジストリ名の参照やspecの構築は`ValidationError`になり、現在の登録名または移動先を示します。移動先のない名前（以前の`saealib.space.representation`の名前など）は、行き先を示さず公開をやめたことを示すエラーになります。以前の`0.2.0`ベータで登録されていた62個の短いレジストリ名は歴史的な組み込み名です。修飾のない名前が変換されるのはこの62個だけで、`register()`はそれらを拒否してモジュール修飾された組み込み名を示します。独自コンポーネントは自分のクラス名、モジュールパス、引数、属性を保ちます。

組み込みのログメッセージは、公開モジュール名のロガー`saealib.surrogate`（サロゲートの数値警告とデバッグメッセージ）と`saealib.callback`（世代の進捗と警告メッセージ）を使います。これらのロガーを設定してください。以前のモジュール名`saealib.surrogate.rbf`または`saealib.callback.handlers`に設定しても効果はありません。

保存済みプリセットは別です。`load_preset()`、`minimize()`、`maximize()`、`Optimizer.from_problem_file(..., preset=...)`は、`schema_version`が1、2、3のプリセット文書（省略時は1として扱う）を読み込み、検証の前に読み込み境界で一度だけ`schema_version: 4`の現在の形に変換します。変換で直すのは下の生成された表に載る名前だけで、引数を改名した戦略のコンストラクタでは移動した`feedback_builder`キーも`feedback`に移します。通常の文字列値、`$literal`のキーと素の文字列値、利用者のモジュールパス、`shared`の値は書かれたまま残ります。修飾のないコンポーネント名は62個の歴史的な登録名だけを変換するため、改名された名前と似た名前の利用者コンポーネントは自分の名前を保ちます。スキーマバージョン4の文書は書かれたまま使い、登録した独自コンポーネントは自分の名前と引数を保ちます。保存時は現在の形と`schema_version: 4`を書きます。直すのは名前だけで、変更された引数や振る舞いは従来どおり通常のエラーになります。乱数ストリームはコンポーネント木の中の位置から作られるため、乱数を使う独自のフィードバックは、位置が`strategy.feedback_builder`から`strategy.feedback`に変わったことで同じシードでも異なる値を返すことがあります。

`ExperimentConfig.from_yaml()`が読む実験設定YAMLと、`read_hdf5_trial()`が読むHDF5試行のメタデータは、読み込み境界で以前のトップレベルの`history_channels`キーを`record`に変換します。どちらも`history_channels`と`record`の両方を含む文書は拒否します。実験から参照するプリセットは、試行のオプティマイザーを組み立てるときに同じプリセット変換を通ります。新しい実験設定ファイル、試行の`meta.json`、HDF5メタデータは`record`を書き、ライブラリは既存の`meta.json`を読まず変換もしません。

単独の出力は変換しません。`Configuration.to_spec()`と`registry.to_spec()`はスキーマバージョンを持たず、現在の公開パスまたは登録名を使うspecを出力します。`build_from_spec()`、`registry.build()`、`registry.get()`は以前の名前を変換せず、既知の以前の名前では現在の移動先を示す`ValidationError`を送出し、それ以外は未知の名前またはパスとして報告します。ルートから公開されていた文字列定数は、それぞれの文字列リテラルに置き換わります。

下の表は基準コミットの公開APIと現在のソースから生成しています。変更された公開モジュール、名前、パス、レジストリ名、シグネチャとキーワード引数、メンバーと診断、保存設定、削除された文字列定数を扱います。旧形式の例はこのページにだけ置いています。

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
| 実験設定 | `history_channels key in experiment YAML, trial meta.json, and HDF5 attributes` | `record key` | 古い実験ファイルは読み込み境界で変換され、新しいファイルはrecordを保存します。ExperimentConfigはrecord属性を持ちます。 |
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
