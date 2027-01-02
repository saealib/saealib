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

length scale
    カーネル共分散モデルにおける入力特徴量ごとの正の距離スケールです。`sl.surrogate.Kriging(length_scale=...)`は既定で特徴量ごとに学習し、全特徴量共通の固定値または特徴量ごとの固定値も受け取ります。`length_scales`属性はfit後に使った値の防御的なコピーを返します。マネージャー経由では変数を`[0, 1]`に割った単位、直接の`fit()`では入力の元の単位で数えます。

nugget
    ガウス過程の訓練共分散の対角成分に加える観測ノイズの項です。`sl.surrogate.Kriging(nugget=...)`は有限な非負の値を使い、nuggetが0で訓練共分散が特異になるときは拒否します。

reference vector
    参照ベクトル誘導選択で目的空間を分割する、ノルムが正の非負の単位方向ベクトルです。`sl.survivor_selection.RVEA(reference_points=...)`は設定した方向を固定したまま、移動した目的ベクトルを最も小さい鋭角の参照方向に対応付けます。目的の大きさが異なるときは参照点に目的の範囲を掛けます。

angle-penalized distance
    参照ベクトル誘導選択で収束距離と角度の多様性をまとめた指標で、`(1 + penalty) * ||f'||`として計算し、対応する参照ベクトルとの角度に応じて罰則が増えます。`sl.survivor_selection.RVEA`は空でないニッチごとに、実行可能な候補の中から角度罰則距離が最小の候補を1つ選び、実行可能な候補がなければ制約違反が最小の候補を選びます。

prediction channel
    {term}`predicted quantity`に改名されました。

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
