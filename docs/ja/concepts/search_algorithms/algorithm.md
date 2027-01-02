---
primary_layer: layer3
page_type: concept
---

# 探索アルゴリズム

`saealib`は候補生成と{term}`フィードバック <feedback>`の消費を分離し、その契約を`sl.algorithm.Algorithm`にまとめます。
`sl.algorithm.Algorithm`は`Optimizer(problem, algorithm=algorithm)`に渡すか、実行時に`ReplaceComponent("strategy.algorithm", algorithm)`で置き換えます。

## Algorithmの役割

`sl.algorithm.Algorithm`は作業{term}`コレクション <collection>`と比較器を2つの{term}`ロール <role>`メソッドで受け取ります。

**`ask(population, archive, *, n_offspring, comparator) -> Population`**：作業用PopulationとArchiveから新しい候補を生成します。
`n_offspring`は実行が要求する件数、またはアルゴリズム自身が件数を決める場合は`None`です。返す行は親Populationのスキーマを持ち、候補IDは持ちません。{term}`ロール境界 <boundary>`がIDを割り当てます。アルゴリズムはここで候補を評価したり作業用Populationを変更したりしません。

**`tell(population, offspring, feedback, *, comparator) -> Population`**：候補IDと届いた目的値、制約値、{term}`違反値 <violation values>`を持つ`feedback`を使って、次のPopulationを返します。渡された`population`、`offspring`、配列は変更せず、`None`を返すと拒否されます。同じ解の複数の席はPopulationの重複行ではなく、手法の状態として持ちます。

どの候補を高コストな真の評価へ送るかは`sl.algorithm.Algorithm`の外側の責務です。`sl.evaluation_planner.EvaluationPlanner`が`EvaluationPlan`を作り、Evaluatorが評価し、フィードバックビルダーが`tell()`用の`FeedbackResult`を実体化します。
`ask()`と`tell()`は有効な比較器をキーワード専用の必須引数として受け取ります。

## 組み込みAlgorithm

| クラス | 探索手法 |
|---|---|
| `sl.algorithm.GA` | 交叉と変異による遺伝的アルゴリズム |
| `sl.algorithm.PSO` | 速度と{term}`位置 <position>`の更新による粒子群最適化 |
| `sl.algorithm.DE` | ドナー方針、1子交叉、置き換え、溢れ時の生存選択による差分進化 |
| `sl.algorithm.EnsembleDE` | 割り当て方針を通じて複数の`sl.algorithm.de.Variant`レシピを混ぜる差分進化 |
| `sl.algorithm.GDE3` | 支配置き換えを使う多目的差分進化 |
| `sl.algorithm.GenomeGA` | `SearchSpace`の{term}`Genome <genome>`を直接扱う遺伝的アルゴリズム |
| `sl.algorithm.Pymoo` | pymooアルゴリズムのアダプター |
| `saealib.algorithm.DeapGenerateUpdate` | DEAPのgenerate/update戦略のアダプター |

`sl.algorithm.GenomeGA`は`GenomeBatch`と`SearchSpace`の契約を使い、固定幅のdense vectorを前提とする`sl.algorithm.GA`の`x`列経路へ変換せず、Genomeの{term}`表現 <representation>`を維持します。

### GA：演算子を組み合わせるコンテナ

`sl.algorithm.GA`自体には探索ロジックがなく、`crossover`/`mutation`/`parent_selection`/`survivor_selection`という4つの演算子を注入して組み立てるコンテナです。

```python
sl.algorithm.GA(crossover, mutation, parent_selection, survivor_selection, *,
   duplicate_elimination=None,
   variation_execution="batch",
   population_size=None,
   integer_crossover=None, integer_mutation=None,
   categorical_crossover=None, categorical_mutation=None)
```

各演算子の動作とパラメータは、それぞれの専用ページで説明します。

- [sl.crossover.Crossover](crossover.md)：親個体から子個体を生成します。
- [sl.mutation.Mutation](mutation.md)：子個体に摂動を加えます。
- [sl.parent_selection.ParentSelection](parent_selection.md)：交叉に使う親個体を選びます。
- [sl.survivor_selection.SurvivorSelection](survivor_selection.md)：次世代に残す個体を選びます。

各引数はその位置のロールの部品だけを受け付け、別のロールの部品は`sl.algorithm.GA`の組み立て時に拒否されます。

| 引数 | 受け付ける部品または値 |
|---|---|
| `crossover` | 連続変数用の`sl.crossover.Crossover` |
| `mutation` | 連続変数用の`sl.mutation.Mutation` |
| `parent_selection` | `sl.parent_selection.ParentSelection`の部品 |
| `survivor_selection` | `sl.survivor_selection.SurvivorSelection`の部品 |
| `integer_crossover`・`categorical_crossover` | その変数型用の`sl.crossover.Crossover` |
| `integer_mutation`・`categorical_mutation` | その変数型用の`sl.mutation.Mutation` |
| `duplicate_elimination` | `sl.algorithm.DuplicateElimination`の部品または`None` |
| `variation_execution` | `"batch"`・`"sequential"`・交叉と変異それぞれの辞書 |
| `population_size` | 正の整数の実行中パラメータまたは`None`（現在の集団に従う） |

`variation_execution`は交叉と変異のバッチ実行または逐次実行を選択し、辞書でそれぞれを個別に制御できます。既定値はバッチです。操作・フックの完全な順序と再現性の仕様については、`sl.algorithm.GA` APIリファレンスを参照してください。

`sl.algorithm.GA.tell()`は現在のPopulationと評価済みのoffspringを1つのプールにまとめ、`survivor_selection`で次のPopulationを選びます。これは$(\mu+\lambda)$型の更新に相当します。プールの構成は`sl.algorithm.GA`自身の責務で、親の行を先に、子の行をその後に置き、親の行数を`first_child`として`sl.survivor_selection.SurvivorSelection.select`に渡します。選択はプールの大きさから境界を推測せずに、子の行を見分けられます。プールに何を入れるか（親を含めるかどうか）と何個残すかは`sl.algorithm.GA`自身が決め、省略可能な`first_child`引数を書いていない選択には値が渡されません。

### GA：混合変数問題

設計変数に整数変数とカテゴリ変数が混在する問題では、`sl.algorithm.GA`は連続変数用の`crossover`/`mutation`に加えて、型ごとの演算子を使います。`integer_crossover`/`integer_mutation`/`categorical_crossover`/`categorical_mutation`を省略すると、それぞれ`sl.crossover.IntegerSBX`/`sl.mutation.IntegerUniform`/`sl.crossover.Categorical`/`sl.mutation.Categorical`が自動的に設定されます。`sl.algorithm.GA`は構築時に、整数・カテゴリ用の既定の交叉演算子に`crossover.prob`を、突然変異演算子に`mutation.prob_var`をコピーします。ただし同梱の演算子が値を受け付けない場合は構築を失敗させず、それらの既定値は`prob=1.0`と`prob_var=None`になります。`mutation.prob`はコピーしません。構築後に基準値を直接または`SetParameter`で変更しても、コピー済みの属性は変わりません。整数またはカテゴリ変数を持つ問題で無効な`mutation.prob_var`を渡せなかった場合、`check_problem`は`integer_mutation`と`categorical_mutation`を名指しして警告します。

交叉を行うかどうかは、親の組ごとに、全型に共通の現在の`crossover.prob`で決まります。組み込みの整数・カテゴリ用交叉演算子に別の`prob`を指定しても、この判定は変わりません。型ごとの突然変異確率や整数交叉の`prob_var`を設定するには、対応する演算子を明示的に渡してください。

問題に含まれる変数型ごとに、対応する交叉の`n_children`/`n_parents`は連続変数用の`crossover`と一致しなければなりません。一致しない場合は、問題の検査時または`ask()`時に`ConfigurationError`を送出します。
問題に含まれない変数型の演算子は無視されるため、連続変数だけの問題では`sl.crossover.Pymoo(PCX())`のような親3・子1の交叉を、使わない整数用・カテゴリ用の既定演算子と一致させずに使えます。
これは、`sl.algorithm.GA`が親個体を変数型ごとの列に分割し、対応する列にだけ各演算子を適用してから、結果を1つの個体に再構成するためです。この実装では、有効な型どうしで子個体数と親個体数を変えられません。既定のバッチモードでは、各型専用演算子のバッチメソッドをその列に対して呼び出します。`variation_execution="sequential"`ではペア単位・個体単位の振り分けを使い、乱数列を維持します。

変数型は[Problem](../problem_and_ranking/problem.md)の`variables`引数で定義します。

### GA：補助ユーティリティ

重複除去は既定で無効で、**`duplicate_elimination`**引数の既定値は`None`です。
有効にするには`sl.algorithm.DuplicateElimination()`を渡します（例：`sl.algorithm.GA(..., duplicate_elimination=sl.algorithm.DuplicateElimination())`）。重複検出の許容誤差は`atol`/`rtol`、子個体ごとの再生成の最大試行回数は`max_retries`で指定し、既定値は`atol=1e-16`、`rtol=0.0`、`max_retries=100`です。
修復した子個体の行を`ask()`の中で現在の個体群と比べ、重複する行を`ask()`が返る前に再生成して置き換えます。そのため`ask()`の結果を加工するサブクラスは、置き換え後の行を処理します。照合の前に全子個体の行を1回だけ修復し、再試行で作り直した行だけを修復します。照合では`Optimizer(repair=...)`の部品と最終的な境界切り詰め・丸めをコピーに適用し、返す行は修復しないままにします。実行側はこの照合の後にask出口で修復部品と最終的な射影を1回適用します。照合と出口で同じ修復を使うため、ask出口の修復で親の行へ動く候補も重複として除去されます。重複が残るのは、`sl.repair.BoundReinit`のような乱数を使う修復部品で照合時と返す行の修復結果が異なる場合、サブクラスが重複除去の後に行を変えた場合、`max_retries`を使い切った場合です。照合のために修復するので、`sl.repair.Gradient`では制約の評価を含む修復の呼び出しが増えます。照合には`ask()`を実行する最適化自身の修復部品と変数型を使い、`solve()`のコピーや島でも同じです。
非常に小さな探索空間では効果がありません。すべての候補が個体群と重複するようになると、子個体ごとに最大`max_retries`回まで新しい候補を探し続けるため、実行時間が長くなります。

`population_size`は`sl.algorithm.GA`の省略可能な正の整数の実行中パラメータです。指定すると、戦略が別の数を頼まない限り`ask()`はその数の候補を作り、`tell()`はその数の生存個体を残します。省略すると、どちらも現在の集団の大きさに従います。初期化子の`n_init_population`はステップ0の後に残す行の数だけを決めるため、初期化の数と実行中の集団の大きさは別々に設定します。`population_size`は`SetParameter`または`sl.controller.ParameterSchedule`で変更でき、無効な値は{term}`確定点 <commit point>`で拒否され、{term}`公開 <publication>`済みの構成が残ります。`sl.parent_selection.Tournament.tournament_size`も正の整数の実行中パラメータで、実行中に変更できます。`sl.parent_selection.Tournament`では`population_size`をトーナメントの大きさより小さくしてはいけません。小さくすると選択時に両方の数を示す`ValidationError`を送出します。`sl.parent_selection.Sequential`と`sl.parent_selection.LinearRank`は現在の集団が小さくても動きます。エラーの後は`tournament_size`を現在の集団の大きさ以下に下げると実行を続けられますが、`population_size`を戻すだけでは、すでに縮んだ集団は元に戻らないため再開できません。

修復は3段です。演算子が範囲の扱いを自分で行い、いちばん外側の`ask()`の出口で実行側が`Optimizer(repair=...)`の部品を各候補に1回適用し、最後に境界への切り詰めと整数・カテゴリ変数の丸めを行います。ask出口の段は、`algorithm.ask()`を自分で呼ぶ独自の戦略を含むすべての戦略で動くため、評価計画と目的関数は修復・射影後の候補だけを受け取ります。すでに`f`を持つ行は修復せず、あるアルゴリズムの`ask()`の中から別のアルゴリズムの`ask()`を呼んだ場合も内側では修復しません。`standalone`の`ask()`にも最終的な射影が掛かります。`sl.algorithm.GA`は交叉と突然変異の間で最適化の修復を呼びません。`sl.algorithm.PSO`、`pymoo`、DEAP、独自アルゴリズムも同じask出口の段を使い、非ベクトルゲノムでは{term}`準備時 <preparation>`に`repair=`が拒否されます。`saealib.repair_clipping(candidates, bounds)`は、候補集合を`(lb, ub)`に単純に`np.clip`する独立したユーティリティ関数のままで、最適化の内部処理には接続されません。`sl.algorithm.GA`の交叉・突然変異・親選択・生存選択の位置は、組み立て時に別のロールの部品を拒否します。

`sl.algorithm.GA.ask()`が返す`x`は修復前で、ask出口で修復されます。`super().ask()`の後に返された行から独自の列を計算する`sl.algorithm.GA`の派生クラスは、`self.repair_candidate(x)`から列を計算して返す`x`は変えないか、`tell()`の中で列を書いてください。`self.repair_candidate(x)`から計算した列は決まった手順の修復には一致しますが、`sl.repair.BoundReinit`のように乱数で値を引く修復には一致しません。

### PSO法

`sl.algorithm.PSO(w=0.7, c1=1.5, c2=1.5, v_max=None)`は、慣性項`w`、個体最良値への誘引`c1`、群最良値への誘引`c2`の重みを使って速度を更新し、その速度で位置を進めます。`v_max`を指定すると、各次元の速度の大きさをその値に制限します。

`sl.algorithm.GA`と異なり、演算子を注入して組み立てるものではありません。`ask()`/`tell()`が速度と位置の更新を直接行い、各粒子のpbestを追跡します。群最良値（リーダー）は、ロールメソッドに渡された比較器を使って全粒子のpbestから選ぶため、任意の単目的`sl.comparator.Comparator`を自動的に利用できます。多目的PSO（MOPSO）には、非劣解集合を管理する専用サブクラスが必要です。組み込みの`sl.algorithm.PSO`は単目的の連続問題を対象とします。

評価されなかった粒子も動きます。Plannerが選ばなかった粒子と、評価に失敗した粒子がこれに当たります。pbestが変わるのは、その粒子の値をアルゴリズムが受け取ったときだけです。値のない粒子の行は、`f`と`g`がNaN、`cv`が無限大になり、順位は最後になります。`Result`の解とアーカイブにこの行は入りませんが、`Result.population`と履歴の`population`{term}`テーブル <history table>`には入ることがあります。多くの戦略の既定である`sl.feedback.TrueOnly`では、真の評価だけがpbestに反映されます。予測値も反映させるには`feedback=sl.feedback.Mixed()`を渡します。`gen_ctrl > 0`の`sl.strategy.GenerationBased`は例外です。内側の世代が予測値を`tell()`に渡すため、フィードバックビルダーに関係なく、pbestに予測値が入ることがあります。

別のアルゴリズムが`sl.algorithm.PSO`を置き換えるとき、島の間で行が移住するとき、`branch()`や`solve()`がその行から始めるときは、値のない粒子をpbestの位置と値で渡します。同じ粒子を続ける群には、そのまま渡します。

### DE：差分進化

`sl.algorithm.DE`はドナー方針（`base`）、1子のDE交叉、任意の`control`、置き換え方針、任意の`mutant_repair`、溢れたときだけ使う生存選択を組み立てます。DEには親選択や突然変異の段がありません。`base`が集団、順位、置き換え親アーカイブからドナーを作り、`crossover`がターゲットとドナーを組み合わせ、`replacement`が溢れ時の切り詰め前に残る行を決めます。

`sl.algorithm.DE`は`n_parents=2`、`n_children=1`の交叉、たとえば`sl.crossover.Binomial`、`Exponential`、`NoCrossover`を要求します。これらの交叉は共有の`sl.crossover.Crossover`ロールを持つため、`Binomial`は1ペア1子の`sl.algorithm.GA`でも動きます。`sl.mutation`、`sl.parent_selection`、`DuplicateElimination`はGAの部品で、DEは受け付けません。DE専用の`Base`、`Control`、`Replacement`、`MutantRepair`、`Allocation`、`Variant`は`GA`が拒否します。`sl.survivor_selection.Truncation`は両方で使えます。GAは親子を合わせたプールに`first_child=n_parents`を渡し、DEは置き換え後の行数が目標を超えたときだけ`first_child=None`で呼びます。

`sl.algorithm.EnsembleDE`は`base`、`crossover`、`control`を直接受け取る代わりに、`sl.algorithm.de.Variant`の`variants`と`allocation`部品を受け取ります。`sl.algorithm.GDE3`は`DominanceReplacement`とランダム基底・二項交叉の既定値を持つ薄い`DE`の派生クラスです。系統ごとのレシピ、正確な修復順序、サイズの挙動は[差分進化（DE）](../../algorithms/differential_evolution.md)と[GDE3](../../algorithms/gde3.md)を参照してください。

DEの修復は、共通のask出口の段の前に局所的な段が1つ増えます。任意の`mutant_repair`が交叉前に各ドナーへ作用します。ask出口の`Optimizer(repair=...)`部品と最終的な切り詰め・丸めは、GAやほかのアルゴリズムと同じく、最外の`ask()`出口で1回実行されます。`population_size`はDE、EnsembleDE、GDE3の正の整数の実行中パラメータです。増加はコミットポイントで拒否され、縮小は要求する子の数と`tell()`で残す行を変えます。

### 外部ライブラリアダプタ

`sl.algorithm.Pymoo(pymoo_algorithm, *, allow_partial_tell=False)`は、構築済みの[pymoo](https://pymoo.org/)アルゴリズム（例：`NSGA2()`、`DE()`）をラップし、pymooアルゴリズムでsaealibのask-tellループとサロゲート支援戦略を動かせるようにします。

作業用Populationを正本とみなす`sl.algorithm.GA`/`sl.algorithm.PSO`と異なり、`sl.algorithm.Pymoo`はエンジンモードで動作します。ラップしたpymooアルゴリズムが独自の個体群と内部の生存状態を保持し、各`tell()`の終了時に作業用Populationがそこから更新されます。
ラップしたエンジンは、比較器の制約規則が返す比較値を`F`として（pymooの最小化方向の符号に変換して）受け取り、制約付き問題では規則の段を単一の不等式チャネル`G`として受け取ります。`H`は空のままです。対応する規則は組み込みの`sl.comparator.constraint_rule.FeasibilityFirst`（`eps_cv`を含む）と`sl.comparator.constraint_rule.Penalty`の型そのものだけで、派生クラスとそれ以外の制約規則は準備時に規則名を示すエラーで拒否されます。実行中の制約規則、その引数、または最適化の違反集約の変更は確定点で拒否されます。ミラーした生存行は受け手の生の`f`、`g`と実行側が導出した`cv`を保ちます。
利用前に知っておくべきことは次のとおりです。

- 現在のランタイムは実行の保存と再開に対応しておらず、アダプターも自身の状態をチェックポイント可能でないと宣言します。
- `ask()`に渡した`n_offspring`は無視されます。子個体数はラップしたアルゴリズム自身の設定（例：`pop_size`）で固定されます。
- `sl.strategy.PreSelection`の上位k件への打ち切りでは、`ask()`が生成したものの一部だけを`tell()`に渡します。既定では`ConfigurationError`を送出します。インデックスに依存するアルゴリズム（例：差分進化）では、部分的な`tell()`により親と子個体の対応が気付かないままずれるためです。それでも許可する場合は`allow_partial_tell=True`を渡します。
- ラベル、順位、制約値を予測するサロゲートを使う`sl.strategy.IndividualBased`では、真に評価しない候補の値がありません。`sl.algorithm.Pymoo`と`sl.algorithm.DeapGenerateUpdate`では、評価しない候補が残る計画を拒否します。拒否の時期は[Feedback](../observation_and_state/feedback.md)を参照してください。独自のplannerを指定せずに`evaluation_ratio=1.0`にするか、`allow_partial_tell=True`を指定するか、`feedback=sl.feedback.ComparatorWorstFallback()`を使います。`sl.feedback.ComparatorWorstFallback`は、評価しなかった候補に個体群で最も悪い目的値を渡します。
- ラップしたエンジンに設定した`seed`は、そのエンジンをsaealibの外で直接使う場合にだけ適用されます。saealib内では、非公開の作業コピーの最初のsetupがコンポーネントの位置ストリームから引いた1つの整数シードを受け取り、ラップしたエンジン自体は変更されません。

`sl.algorithm.DeapGenerateUpdate(strategy, *, allow_partial_tell=False)`はDEAPのgenerate/update戦略をラップし、`deap` extraが必要です。
各`generate`（反復を含む）呼び出しと`update`呼び出しの周囲で、Pythonの`random`とNumPyの旧来の大域乱数器の両方をコンポーネントのストリームから初期化し、戦略が例外を送出した場合も含めて復元します。この差し替えはプロセス大域であり、並行利用では安全ではありません。
`deap`と`pymoo` extraのインストールについては[インストール](../../getting_started/installation.md)を参照してください。

## 独自Algorithmの実装方法

独自の探索アルゴリズムを実装するときは、`sl.algorithm.Algorithm`を継承して`ask()`と`tell()`を実装します。
基底クラスが`algorithm`ロールを持つため、`Optimizer`コンストラクタと`ReplaceComponent`がインスタンスを受け付けます。スロットはアルゴリズム固有のメタデータではなく、ロールと呼び出し可能なメソッドのシグネチャを検査します。
追加のPopulation列が必要な組み込みアルゴリズムは`get_required_attrs(problem)`をオーバーライドして`PopulationAttribute`定義を返します。標準の`x`/`f`/`g`/`cv`/`id`スキーマは実行準備とInitializerが構築します。

新しい実装では、`ask()`は候補IDを持たない候補行の`Population`を返し、`tell()`は渡された集団や配列を変更せず、次の`Population`を返します。
`tell()`が受け取るのは、値のある行だけです。`sl.algorithm.PSO`は値のない行も受け取り、`sl.algorithm.PSO`のサブクラスも`tell()`をオーバーライドしなければ同じです。`tell()`をオーバーライドしたサブクラスには、フィードバックビルダーがすべての粒子の行を返した世代だけが渡ります。それ以外の世代は捨てられ、実行ごとに1回警告が出ます。独自の`ask()`では`comparator`で行を順位付けします。`f`の`np.argmin`は値のない行を返すためです。
PSOのpbestのような永続的な補助情報は、`get_required_attrs()`で宣言した`Population`属性として扱います。PSOは各pbestの目的値の由来も`pbest_source`に記録するため、集約変更時は真の評価由来のパーソナルベストだけを再導出します。

次の例は、現在のPopulationの行を再評価のため再提出し、フィードバック後も作業用Populationを保つ最小アルゴリズムです。

```python
import numpy as np
import saealib as sl


class Requeue(sl.algorithm.Algorithm):
    """Re-submit the current population rows as new candidates."""

    def ask(self, population, archive, *, n_offspring, comparator):
        count = len(population) if n_offspring is None else min(n_offspring, len(population))
        candidates = population.empty_like(capacity=count)
        if count:
            candidates.extend(
                {
                    "x": np.array(population.get_array("x")[:count], copy=True),
                    "f": np.full((count, self.problem.n_obj), np.nan),
                    "g": np.zeros((count, self.problem.n_constraints)),
                    "cv": np.zeros(count),
                }
            )
        return candidates

    def tell(self, population, offspring, feedback, *, comparator):
        del feedback
        keep = min(len(population), len(offspring))
        order = comparator.sort_population(offspring)[:keep]
        return offspring.extract(order)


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
    algorithm=Requeue(),
    initializer=sl.initializer.LHS(8, 4),
    termination=sl.max_fe(20),
)
with optimizer.create_runtime(seed=0) as runtime:
    runtime.run()
    result = runtime.result()
print(result.fe, result.x.shape)
```

`tell()`が受け取る`FeedbackResult`は、候補ID、真の値、評価済みマスク、値の出所を保持します。
また、実行側が最適化の違反集約を使って導出した`cv`も保持します。アルゴリズム自身が`cv`を計算することはありません。
設定済みの修復部品と最終的な境界切り詰め・丸めは、いちばん外側の`ask()`の出口で実行側が1回適用するため、独自アルゴリズムが出口で自分で修復する必要はありません。`ask()`の中に`self.repair_candidate(x)`の呼び出しがあれば削除してください。出口でも同じ部品が適用されるため、`ask()`の中で呼ぶと2回掛かります。
戦略が構築するフィードバックは`feedback`が選択します。[Feedback](../observation_and_state/feedback.md)を参照してください。

## 関連コンポーネント

- [sl.crossover.Crossover](crossover.md) / [sl.mutation.Mutation](mutation.md) / [sl.parent_selection.ParentSelection](parent_selection.md) / [sl.survivor_selection.SurvivorSelection](survivor_selection.md)：`sl.algorithm.GA`が組み合わせる4つの演算子
- [差分進化（DE）](../../algorithms/differential_evolution.md) / [GDE3](../../algorithms/gde3.md)：DE系統のレシピ、部品、修復順序、集団サイズ
- [APIリファレンス：アルゴリズム](../../api/algorithms.md)：公開DEクラスと生成API項目
- [Problem](../problem_and_ranking/problem.md)：`variables`による混合変数の定義
- [制約と違反の集約](../problem_and_ranking/constraints.md)：`sl.repair.Repair`部品と`cv`を導出する`violation_aggregator`
- [sl.strategy.OptimizationStrategy](../execution_and_evaluation/strategies.md)：`ask()`/`tell()`の間で真の評価を行うかを決めます
- [Population](../observation_and_state/population.md)：Populationと`GenomeBatch`のデータ構造

## 参照

- {py:class}`sl.algorithm.Algorithm`
- {py:class}`sl.algorithm.GA`
- {py:class}`sl.algorithm.DE`
- {py:class}`sl.algorithm.EnsembleDE`
- {py:class}`sl.algorithm.GDE3`
- {py:class}`sl.algorithm.PSO`
- {py:class}`sl.algorithm.GenomeGA`
- {py:class}`saealib.algorithm.Pymoo`
- {py:class}`sl.algorithm.DuplicateElimination`
- {py:func}`saealib.repair_clipping`
