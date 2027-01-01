---
primary_layer: layer3
related_layers: [layer2]
page_type: concept
---

# OptimizationStrategy

`saealib`は、高コストな真の評価へ送る候補の選択を`sl.strategy.OptimizationStrategy`に委譲します。

## OptimizationStrategyの役割

戦略は各ステップの{term}`提案 <propose>`と、評価結果による作業{term}`コレクション <collection>`の更新を記述します。
2つの{term}`ロール <role>`メソッドを実装します。

**`propose(population, archive, *, limit, comparator=None) -> Proposal`**：1ステップが進める候補、評価計画、予測、世代数を組み立てます。作業用PopulationとArchiveは読み取りのために受け取り、ここでは変更しません。

**`apply_results(results, population, archive, *, comparator=None) -> Population`**：真の値が書き込まれた候補、評価済み・到着済みマスク、最終フラグを含む`ProposalResults`を受け取り、次のPopulationを返します。渡された集団と配列は変更せず、`None`を返すと拒否されます。同じ解の複数の席は戦略の状態として持ちます。

戦略はステップのカウンターを`self.progress`から読みます。

`completion`は計画ごとに1回の{term}`配送 <delivery>`を求めるか（`"complete_batch"`）、単一リクエスト計画の部分配送を許すか（`"partial_allowed"`）を宣言します。
`supports_async_refill`は、計画が提案したステップより長く存続することを許すかを宣言し、`sl.strategy.SteadyState`が非同期評価のために有効にします。
`requires_surrogate`はサロゲートマネージャーと獲得関数を期待するかを宣言します。`sl.strategy.Direct`と`sl.strategy.SteadyState`は`False`、`sl.strategy.IndividualBased`と`sl.strategy.PreSelection`は`True`、`sl.strategy.GenerationBased`は`gen_ctrl > 0`から導きます。

Optimizerコンストラクタは`algorithm`、`surrogate`、`acquisition`引数を戦略の対応する{term}`位置 <position>`に配置します。
戦略がすでにその子を保持している場合は同じ引数を拒否し、その位置を持たない戦略は配置を拒否します。
エラーと警告は`Optimizer.validate()`または`Optimizer.diagnose()`で確認します。

## 組み込み省略形と明示的な方針コンポーネント

組み込みコンストラクタは、戦略と既定の方針コンポーネントを組み合わせた省略形です。

- `sl.strategy.IndividualBased(evaluation_ratio)`は`sl.evaluation_planner.Ratio(evaluation_ratio)`と既定の{term}`フィードバック <feedback>`ビルダーを束ねます。
- `sl.strategy.PreSelection(n_candidates, n_select)`は`sl.evaluation_planner.TopK(min(n_select, n_candidates))`と既定のフィードバックビルダーを束ねます。
- `sl.strategy.Direct`、`sl.strategy.SteadyState`、`sl.strategy.GenerationBased`は該当箇所で`sl.evaluation_planner.EvaluateAll()`と`sl.feedback.TrueOnly()`を束ねます。

明示的に渡した`algorithm`、`surrogate_manager`、`acquisition`、`evaluation_planner`、`feedback`、`feature_encoder`のコンストラクタ引数は戦略の既定より優先され、{term}`provenance <provenance>`に記録されます。
候補数（`n_candidates`、`n_offspring`）と内側世代数（`gen_ctrl`）は提案の形を決めるため、コンストラクタ引数に留まります。

`pending`、`SetParameter`、コントローラーによる`strategy.evaluation_ratio`のようなruntime parameterの変更は、次の{term}`コミットポイント <commit point>`で有効になり、明示的に指定した方針コンポーネントには影響しません。

## 組み込みStrategy

| クラス | パラメータ | 方式 |
|---|---|---|
| `sl.strategy.Direct` | `n_offspring: int \| None = None` | サロゲートを使わず、生成した候補を全件真に評価する |
| `sl.strategy.SteadyState` | なし | 1ステップにつき1候補を提案し、非同期補充に対応する |
| `sl.strategy.IndividualBased` | `evaluation_ratio: float = 0.1` | 全候補をサロゲートでスコアリングし、上位`evaluation_ratio`の割合だけ真に評価する |
| `sl.strategy.PreSelection` | `n_candidates: int, n_select: int`（共に必須） | `n_candidates`件を生成してスコアリングし、上位`n_select`件だけ真に評価する |
| `sl.strategy.GenerationBased` | `gen_ctrl: int`（必須） | `gen_ctrl`世代分をサロゲートのみで進め、その後1世代だけ真に評価する |

`sl.strategy.IndividualBased`は個体の割合、`sl.strategy.PreSelection`は個体の件数で選抜します。
`sl.strategy.GenerationBased`は個体単位ではなく世代単位でサロゲートと真の評価を切り替えます。
Plannerがスコアを必要とする場合（`sl.evaluation_planner.Ratio`、`sl.evaluation_planner.TopK`）や、FeedbackBuilderが予測を必要とする場合（`sl.feedback.Predicted`）、`sl.strategy.GenerationBased`は最後の世代の候補も予測します。スコアを付けるのは、Plannerが必要とする場合だけです。`gen_ctrl > 0`では、サロゲートがラベル、順位、制約値ではなく目的値を予測する必要があります（[sl.surrogate.training_set.TrainingSet](../surrogate_modeling/training_set.md)を参照）。`gen_ctrl=0`では先にサロゲートを学習します。スコアを必要とするPlannerには、サロゲートマネージャーと獲得関数が必要です。
`Problem.hard_max_fe`は提出する評価行の上限です。戦略は、残りの予算に収めるために、アルゴリズムが作った候補やPlannerが選んだ計画を切り詰めません。計画を作った後、評価数（複製を含む）が残りの予算を超える場合は、その世代を評価せず、`hard_max_fe`で終了し、`tell`には値を渡しません。予算にちょうど収まる計画は全体を評価して課金します。そのため、`sl.strategy.GenerationBased`と`sl.evaluation_planner.TopK`や`sl.evaluation_planner.Ratio`の組み合わせでは、選んだ計画が収まらないときに予算が使われずに残ることがあります。
`sl.strategy.Direct`はサロゲートを一切使わない比較対象です。
定常状態の非同期実行では、`sl.strategy.SteadyState`と`sl.evaluator.Async`を組み合わせ、`Optimizer.create_runtime(evaluator=...)`に渡します。`sl.strategy.SteadyState`は、保留中のaskが1つしかないアルゴリズムや作業中の個体群の全行を更新するアルゴリズム（`PSO`など）を拒否します。そのようなアルゴリズムには`sl.strategy.Direct()`と`sl.evaluator.Async`を使います。

## どのStrategyを選ぶか

評価コストが極めて高い問題では、サロゲートで大半の候補を足切りする`sl.strategy.IndividualBased`や`sl.strategy.PreSelection`が有効です。
サロゲートの信頼度がまだ低い探索初期や、サロゲートの学習コスト自体を頻繁に払いたくない場合は、複数世代をまとめてサロゲートのみで進める`sl.strategy.GenerationBased`が適しています。
サロゲートの近似誤差そのものが許容できない、あるいは評価コストが十分低い問題では、`sl.strategy.Direct`で真の評価だけに頼るのが妥当です。

## 実行中のコンポーネント変更

実行中は、結び付け済みの戦略やその子へ直接書き込みません。
`runtime.request(ReplaceComponent("strategy", replacement))`、`runtime.request(SetParameter("strategy", "evaluation_ratio", 0.5))`、`component.pending.name = value`で変更を予約するか、`runtime.add_controller()`で`sl.controller.Controller`を登録します。
受け付けられた変更は次のコミットポイントで適用され、構造が変われば新しい{term}`バインディング <binding>`バージョンが公開されます。
準備済み構成のコンポーネント位置は`Optimizer.describe()`で確認できます。

## 独自Strategyの実装方法

`sl.strategy.OptimizationStrategy`を継承し、`propose()`と`apply_results()`を実装します。
`Proposal`、`ProposalResults`、`Progress`は`saealib.strategy`から公開されます。`sl.strategy.OptimizationStrategy`が戦略の基底クラスです。

```python
import numpy as np
import saealib as sl


class MyDirectStrategy(sl.strategy.OptimizationStrategy):
    """Generate and truly evaluate candidates through an explicit algorithm."""

    _required_children = ("algorithm", "evaluation_planner", "feedback")

    def __init__(self, *, algorithm=None, evaluation_planner=None, feedback=None):
        self.algorithm = algorithm or sl.algorithm.GA(
            crossover=sl.crossover.BLXAlpha(0.7, 0.4),
            mutation=sl.mutation.Uniform(prob_var=0.3),
            parent_selection=sl.parent_selection.Sequential(),
            survivor_selection=sl.survivor_selection.Truncation(),
        )
        self.evaluation_planner = evaluation_planner or sl.evaluation_planner.EvaluateAll()
        self.feedback = feedback or sl.feedback.TrueOnly()

    def propose(self, population, archive, *, limit, comparator=None):
        count = len(population) if limit is None else min(len(population), limit)
        if count == 0:
            return sl.strategy.Proposal(candidates=population.empty_like(capacity=0), generations=0)
        candidates = self.algorithm.ask(
            population, archive, n_offspring=count, comparator=comparator
        )
        return sl.strategy.Proposal(
            candidates=candidates,
            plan=self.evaluation_planner.plan(candidates, None),
        )

    def apply_results(self, results: sl.strategy.ProposalResults, population, archive, *, comparator=None):
        if not results.final:
            return population
        candidates = results.candidates
        ids = np.asarray(candidates.get_array("id"), dtype=np.int64)
        rows = np.flatnonzero(np.asarray(results.evaluated, dtype=bool))
        evaluation = None
        if len(rows):
            evaluation = sl.evaluator.EvaluationResult(
                candidates.get_array("f")[rows],
                candidates.get_array("g")[rows],
                candidate_ids=ids[rows],
            )
        feedback = self.feedback.build(
            candidates, None, evaluation, ids[rows],
            population=population, comparator=comparator,
        )
        if len(feedback.candidate_ids):
            return self.algorithm.tell(
                population, candidates.extract(rows), feedback, comparator=comparator
            )
        return population


problem = sl.Problem(
    lambda x: float(np.sum(np.asarray(x) ** 2)),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
)
optimizer = sl.Optimizer(
    problem,
    strategy=MyDirectStrategy(),
    initializer=sl.initializer.LHS(8, 4),
    termination=sl.max_fe(20),
)
with optimizer.create_runtime(seed=0) as runtime:
    runtime.run()
    result = runtime.result()
print(result.fe)
```

`Proposal.candidates`は`id`列を持つ`Population`でなければなりません。例は`self.algorithm.ask()`から候補を返しており、その{term}`ロール境界 <boundary>`がすべての行に新しい候補IDを割り当てるため、`propose()`はそのIDを`EvaluationPlan`に書けます。独自の`propose()`が未割り当ての目印`-1`の行を自ら組み立てた場合、IDは`propose()`が返った後にだけ割り当てられます。そのため評価を要求する計画には、`sl.algorithm.Algorithm.ask()`が返す行のように、候補行がすでに持つIDを書く必要があります。

## 関連コンポーネント

- [sl.algorithm.Algorithm](../search_algorithms/algorithm.md)：候補を生成し、作業用Populationを更新します
- [sl.surrogate.manager.SurrogateManager](../surrogate_modeling/surrogate_manager.md)：サロゲート支援戦略が使う予測機構
- [拡張ガイドライン](../extension_guidelines.md)：コンポーネント、フック、コントローラー、コールバックの使い分け
- [Runtime](../../framework/runtime.md)：コミットポイントとランタイムコマンド

## 参照

- {py:class}`sl.strategy.OptimizationStrategy`
- {py:class}`saealib.strategy.IndividualBased`
- {py:class}`saealib.strategy.GenerationBased`
- {py:class}`saealib.strategy.PreSelection`
- {py:class}`saealib.strategy.Direct`
- {py:class}`saealib.strategy.SteadyState`
