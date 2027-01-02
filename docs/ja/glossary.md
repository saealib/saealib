---
primary_layer: cross
related_layers: []
page_type: reference
---

# 用語集

この用語集は未完成で、0.2.0のベータリリースの間に増やしています。
saealibに固有の意味を持つ語を載せ、一般的な最適化やPythonの用語は含めません。

## 利用者向けの語

```{glossary}
commit point
    ステップの始めに、保留中の変更とランタイムのコマンドをまとめて適用する時点です。`SetParameter`リクエストや`pending`への書き込みは、次のコミットポイントで有効になります。

pending
    結び付け済みコンポーネントで、変更をすぐに書かずに次のコミットポイントまで保持するビューです。`component.pending.name = value`で変更を予約し、`del component.pending.name`で取り消します。

position
    コンポーネントツリーの中の場所を名前で表す、型付きのドット区切り経路です。`sl.core.Position`が位置を表し、`Optimizer.describe()`は`"strategy.algorithm"`のような位置を表示します。

role
    コンポーネントの種類が持つ、名前付きのメソッド契約です。交叉、変異、戦略などの種類ごとに、基底クラスが定義するメソッドと引数の約束を表します。公開型は`sl.component.Role`で、`sl.crossover.Crossover`は交叉のロールを持ちます。

observation
    コミットポイントの後や実行の終了時に公開される読み取り専用の`OptimizationState`です。`sl.Runtime.iterate()`は、前進する公開ごとに観測を1つ返します。

feedback
    真の評価と予測から、戦略の`apply_results()`やアルゴリズムの`tell()`へ渡す値です。`feedback=`で`sl.feedback.FeedbackBuilder`を選び、`sl.feedback.TrueOnly`などを使います。

publication
    コミットポイントの後に、ステップの結果を観測として見えるようにすることです。`sl.core.OptimizationState`は公開ごとに1回作られ、その時点の凍結したビューを持ちます。

collection
    最適化の状態を作る集団と名前付きアーカイブで、読み取り専用のビューとして公開されます。`state.population`、`state.archive`、`state.pareto_archive`が観測の公開コレクションです。

named archive
    最適化が`self.archives`と`sl.core.OptimizationState.archives`で公開するアーカイブの1つです。ライブラリのアーカイブ`main`、`pareto`、`evaluations`と、コンポーネントが宣言する手法のアーカイブがあります。コンポーネントは`reads`と`writes`に`archives.<name>`を宣言し、ライブラリのアーカイブは読み取り専用です。

method archive
    宣言したコンポーネントが所有する名前付きアーカイブです。空から始まり、写した行と`objective_source`を保持し、コンポーネントは`self.archives[name] = rows`で全体を置き換えます。

propose
    次のステップで評価する候補と評価計画を選ぶことです。`sl.strategy.OptimizationStrategy.propose()`は`Proposal`を返し、`apply_results()`は結果の`ProposalResults`を受け取ります。

fidelity
    評価リクエストの精度の段階です。評価リクエストは`fidelity`を持ち、このベータでは`sl.evaluation_planner.Fidelity`は拒否されます。

representation
    探索空間の中で候補解を表す形式で、ベクトル、順列、系列、オブジェクトなどがあります。`SearchSpace.representation`が形式を表し、`sl.space.SearchSpace`が問題の探索空間の表現を公開します。

genome
    集団やバッチの中で候補解1つを表す値です。`sl.initializer.Genome`は`Problem.space.sample()`でゲノムを生成し、`GenomeBatch`の実装には`DenseVectorBatch`や`PermutationBatch`があります。

boundary
    ロールメソッドの呼び出しを包み、実行が読み取り、書き込み、イベント、ロールバックを観測する境界です。ロール境界では`sl.core.RoleCallEvent`が通知されます。

binding
    コンポーネントを実行の問題、乱数ストリーム、進捗、共有値、アーカイブへ結び付けることです。`sl.component.standalone()`は実行の外でブロックの間だけコンポーネントとその子を結び付けます。

shared value
    1つの最適化のコンポーネントが`self.shared[name]`で読み書きする名前付きの値です。初期値は`sl.Optimizer(shared=...)`または`standalone(..., shared=...)`で渡し、コンポーネントは`reads`と`writes`にドット付きの`shared.<name>`を宣言します。

provenance
    値やコンポーネントの設定が、利用者の指定かフレームワークの既定値かを記録した情報です。`sl.Optimizer.describe()`と`diagnose()`はフレームワーク既定のprovenanceを報告します。

fingerprint
    コンポーネントの構成や状態を比べて版を判定するための要約値です。取得した値が変わると`sl.core.Configuration.fingerprint()`が変わります。

predicted quantity
    サロゲートが返す名前付きの予測値で、目的値、制約値、スコアなどがあります。`sl.SurrogatePrediction`が`quantities`マッピングに`sl.PredictedQuantity`を格納し、`select_quantity()`で1つを選びます。

history table
    実行データの種類ごとに記録した行を保持する、履歴コンテナ内の名前付きの表です。`summary`、`front`、`evaluation`などの名前があります。`record=`が履歴テーブルを選び、`sl.execution.History.table()`が1つの表を読みます。

prediction channel
    {term}`predicted quantity`に改名されました。

donor
    差分進化で交叉の前に作るベクトルです。基底ベクトルと重み付きの差分対から作り、`sl.algorithm.DE`が各ターゲットと`sl.crossover.Binomial`、`sl.crossover.Exponential`、または`sl.crossover.NoCrossover`で組み合わせます。

base policy
    差分進化のドナー選択部品です。`donor()`メソッドが集団、順位、置き換えアーカイブからターゲット行ごとに1つのドナー・ベクトルを作ります。`sl.algorithm.de.Base`がロールの基底で、`sl.algorithm.de.RandomBase`や`sl.algorithm.de.CurrentToPBestBase`などの方針があります。

control
    差分進化の子ごとのパラメータ部品です。`sample()`が`F`と`CR`を供給し、`learn()`が評価済みの子から制御部品を更新します。`sl.algorithm.de.Control`がロールの基底で、`sl.algorithm.de.JDEControl`、`sl.algorithm.de.JADEControl`、`sl.algorithm.de.SHADEControl`、`sl.algorithm.de.CoDEControl`、`sl.algorithm.de.SaDEControl`があります。

replacement policy
    評価済みの子をターゲットと比較し、生存選択へ入る集団を返す差分進化の部品です。`sl.algorithm.de.Replacement`がロールの基底で、`sl.algorithm.de.OneToOneReplacement`は子がターゲットと同等以上なら置き換え、`sl.algorithm.de.DominanceReplacement`は子が支配するか比較不能なときだけ残します。

mutant repair
    差分進化で交叉前にドナーへ掛ける任意の局所修復です。`sl.algorithm.de.MutantRepair`がロールの基底で、`sl.algorithm.de.MidpointToParentMutantRepair`は違反した座標を境界と切り詰めたターゲット親の中点へ移し、`sl.repair.Repair`部品も`mutant_repair`として使えます。

target vector
    差分進化がドナーと試料の子を作る元になる集団の行です。ターゲットは置き換え方針によって子に置き換えられ、`ask()`の間は変更されません。

trial vector
    差分進化の交叉がターゲット・ベクトルとドナーから作り、評価前にある候補です。`tell()`へ渡す子の行になり、受け入れられた試料ベクトルはターゲットを置き換え、拒否された試料ベクトルは捨てられます。

replaced archive
    差分進化で、比較器の下でターゲットより厳密に良いと判定された受け入れ子に置き換えられた親の設計ベクトルです。`sl.algorithm.DE`と`sl.algorithm.EnsembleDE`の`replaced_archive`から`floor(replaced_archive * target_size)`行まで保持します。読み取り専用のコピーを基底の方針へ渡し、`sl.algorithm.de.CurrentToPBestBase`は第2差分行を集団とこのアーカイブの和から抽出します。

variant
    差分進化の混成で使う1つの試料生成の組み合わせです。基底の方針、差分の数、交叉、固定または適応の倍率と交叉率を持ちます。`sl.algorithm.de.Variant`を`sl.algorithm.EnsembleDE`の`variants`に渡し、各変種は自分の制御とパラメータを保ちます。

allocation
    差分進化の混成で、1世代の子に親の行と変種を割り当て、受け入れ結果から学習する部品です。`sl.algorithm.de.CoDEAllocation`は変種優先の順序ですべての親に全変種を試し、`sl.algorithm.de.SaDEAllocation`は最近の成功率から確率比例系統抽出で各親に1つの変種を選びます。

history channel
    {term}`history table`に改名されました。
```

## 開発向けの語

```{glossary}
trial
    1ステップを進めるための1回の試行です。実行が管理する変更はトライアルが失敗すると取り消され、次のトライアルは公開済みの状態から始まり、`src/saealib/execution/_step_execution.py`が扱います。

journal
    ロール呼び出しやトライアルの失敗を取り消すために属性への書き込みを控えておく記録です。`_TrialJournal`が保留中の書き込みの復元内容を`src/saealib/component/_bindings.py`に記録します。

cursor
    1つの評価計画に対して、トライアルが届いた評価結果をどこまで適用したかを表す位置です。`_Cursor`が処理済みの結果と記録した行を`src/saealib/execution/_step_execution.py`で管理します。

preparation
    実行を始める前にコンポーネントツリーと構成を検査する処理と診断です。`sl.Optimizer.validate()`と`diagnose()`が`src/saealib/execution/preparation/__init__.py`の準備結果を報告します。

delivery
    評価レコードから評価結果をコンポーネント、アーカイブ、観測、コールバックへ渡すことです。`src/saealib/execution/_event_delivery.py`の配送経路がコールバックイベントを送り、確定した結果は公開時に適用されます。

flow
    最適化の各コンポーネントにどの値が届くかを計算した対応表です。準備の検査が`src/saealib/execution/preparation/_flow.py`で各コンポーネントの宣言とフローを比べます。

evaluation record
    真の評価リクエストを発行し、その状態と課金を管理し、届いた結果を記録する内部の記録です。`src/saealib/execution/_true_evaluations.py`がリクエストID、提出状態、届いた結果を保持します。

step execution
    ルート最適化ノードを1ステップずつ進め、トライアルのロールバックと公開を行う実行ループです。`src/saealib/execution/_step_execution.py`が実行が使うランタイムを保持します。

nested optimization
    `branch()`や`solve()`が雛形からコピーする短命の内側の最適化です。`src/saealib/execution/_nested_optimization.py`が入れ子の最適化の写しを作り、閉じます。

violation values
    生の制約値から計算し、集約して制約違反の量にする値です。`aggregate_violations`と`rederive_collection_cv`が`src/saealib/execution/_violation_values.py`で違反値を計算します。
```
