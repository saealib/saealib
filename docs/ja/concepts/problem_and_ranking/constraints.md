---
primary_layer: layer3
page_type: concept
---

# 制約と違反の集約

制約の基本的な定義（`InequalityConstraint`/`EqualityConstraint`）と、集約や修復の設定方法は[制約付き最適化](../../tutorials/constraints.md)で説明しています。
このページでは、実行可能性の判定、`sl.problem.ViolationAggregator`と`sl.repair.Repair`の役割、制約規則を説明します。

## 制約違反と実行可能性

実行可能性は集約値`cv`ではなく制約定義で決まります。各制約の許容幅を反映した`violation_from_value`がすべて厳密に0の解が実行可能であり、不等式は`g(x) <= threshold`、等式は`|h(x)| <= tolerance`です。ユーザー定義の制約が返す違反量がNaNまたは負なら実行不可能として扱います。
`Result`、履歴の`best_f`と`feasible_ratio`、`sl.surrogate.training_set.FeasibilityClassification`学習データ、Paretoアーカイブ、および`sl.acquisition.ExpectedImprovement`、`sl.acquisition.EHVI`、`sl.acquisition.ParEGO`、`sl.acquisition.SMSEGO`、`sl.acquisition.BatchExpectedImprovement`の組み込み獲得関数の基準値はすべてこの判定を使うため、探索中に比較器を緩和したり集約を変えたりしても、報告される実行可能性と獲得関数の基準値に使う実行可能行は変わりません。
サロゲートが制約値を予測する場合、予測行に予測した制約値を付けられます（下記参照）。利用できる制約予測がない場合、真に評価されていない行はプレースホルダー`g=0`と`cv=0`を保ち、`sl.strategy.GenerationBased`で`gen_ctrl > 0`のときはアルゴリズムの`tell()`の実装によって最終個体群にそのような行が含まれることがあります。たとえばGAでは予測行を保持できます。
Historyの`summary`にある`feasible_ratio`と`min_cv`は、`state.population`のうち真に評価された行だけから計算するため、これらの行は数えられません。真に評価された行が1つもないときは、どちらもNaNになります。
真の評価値はアーカイブに保持されます。
行を自分で分類する場合は、各行の`g`列に`violation_from_value`を適用し、すべての結果が0なら実行可能と判定します。

`Problem`は生の値だけを保持します。`evaluate_constraints(x)`は生の`g(x)`を、`evaluate(x)`は生の目的値を返します。
評価器は生の`f`と`g`を返し、実行側がすべての評価経路（初期評価、driver、非同期、islands、transition、再試行、warm start）で1か所だけ`cv`を計算します。

## 制約の学習

制約のある問題では、既定のサロゲート管理部品が、`minimize`、`maximize`、`Optimizer`、実行時の組み立てのいずれでも、mainアーカイブの行で目的とすべての制約を学習します。既定であることはフレームワークが作成したときに記録し、設定が変わるまでコピーとpresetを通して保ちます。既定の管理部品でライブラリが選んだ学習対象の一覧は、設定の変更、モデルの差し替え、コピー、presetを通してもライブラリが選んだものとして保たれ、目的だけを学ぶフォールバックを利用できます。利用者が`targets`を明示したときだけ、このフォールバックは終わります。明示した`sl.surrogate.manager.SurrogateManager`は設定どおりに動かし、制約を学習しない場合は準備時に`constraints_not_learned`警告を出します。既定の管理部品（サロゲートを省略したとき、または素のモデルを渡したとき）では、モデルの`check_fit`が制約列を拒否して目的列を受け入れる場合、目的と制約を要求したのにモデルが目的列の数だけを返す場合、またはモデルが受け取る行で制約列を学習できない場合（有限の値がない、RBFで有限の行が1本だけ、`sl.surrogate.rbf_kernel.Cubic`・`sl.surrogate.rbf_kernel.ThinPlateSpline`・`polynomial_degree=1`の多項式基底に対して行が少なすぎるかアフィン従属、`sl.surrogate.SklearnLGBM`で2行未満、出力をまとめて学ぶモデルで全列が有限な行がない）に、そのすべての行で目的だけを学ぶフォールバックにして、そのモデルについて`constraint_learning_fallback`警告を1回出し、`sl.surrogate.manager.Local(model)`で警告なしに目的だけを学び続ける方法と`sl.surrogate.PerObjective([...])`で制約も学ぶ方法を示します。モデルを替えると新しいモデルに判断し直し、そのモデルもフォールバックする場合は改めて警告を出します。`sl.surrogate.Torch.check_fit`はフィット前に厳密に`nn.Linear`である層、または最後のモジュールが厳密に`nn.Linear`である厳密な`nn.Sequential`からのみ対象列の幅を読み取り、それ以外のモジュールと`predict`を上書きした派生クラスには幅を返しません。目的列だけを返すモデルは目的だけを学ぶ場合に使う行で目的に再フィットします。既定の管理部品で制約列を要求しているときにサロゲートの`fit`が例外を送出すると、同じ2つの案内を含む実行時警告を出した後で元の例外をそのまま再送出し、警告を例外にする設定でも警告が元の例外を置き換えることはありません。制約の`targets`を明示した管理部品でモデルがその列を拒否する場合は、フォールバックせず実行前に`check_fit_refused`で拒否し、モデルが目的列だけを返す場合は予測の形のエラーを出します。どちらにも同じ案内を含めます。

自分の関数を持つ制約は、`InequalityConstraint(func, computed=True)`や`EqualityConstraint(func, computed=True)`のように`computed=True`を付けると、学習せず候補ごとに直接計算できます。計算する制約は`sl.surrogate.training_set.ConstraintObjective`、`sl.surrogate.training_set.KNNConstraintObjective`、および局所精度評価のleave-one-outの学習からも除かれ、すべての制約が計算指定のときは学習する制約列が残らないためこれらの学習データ集合は拒否します。計算する制約の関数は、予測を作るときに評価器のペイロード（候補のゲノムと`Problem.evaluation_adapter`、予測時に利用できる候補ID）で候補ごとに評価されます。リクエストIDやメタデータなど計画前には得られない情報に依存するアダプターでは、採点時と評価時で値が変わりえます。予測列は正確な値を持ち、その列の標準偏差を0にし（すべての制約が計算指定で目的だけを学ぶ管理部品の場合も同じです）、これらの呼び出しは評価回数（`fe`）に数えません。すべての制約が計算指定のときは、目的だけを学ぶ管理部品でも完全な正確値の制約チャンネルを供給し、標準偏差は0なので`sl.acquisition.ProbabilityOfFeasibility`や`sl.acquisition.ProductOfFeasibility`のような不確かさを使う獲得関数でも利用できます。自分の関数を持たない制約に`computed=True`を付けると構築時に`ValidationError`になります。それ以外の制約は等式制約も含めて学習します。等式制約は学習すると予測上の候補が最適から遠い点に集まりやすいため、候補の採点に正確な値が要る安価な等式制約には`computed=True`を選べます。`sl.surrogate.training_set.FeasibilityClassification`は計算指定の制約も含む全制約の実行可能性にラベルを付けます。目的だけを学ぶフォールバックが学習対象の制約を落とし、計算指定の制約もある問題では、部分的な制約チャンネルは公開しません。獲得関数や戦略が完全な制約値を必要とする場合は、準備時に制約チャンネル不足を報告します。

制約ごとの分類モデルは組み込みにありません。1つの制約用の`sl.surrogate.training_set.TrainingSet`を書き、分類サロゲートと組み合わせます。組み込みの`sl.surrogate.training_set.FeasibilityClassification`は全制約をまとめて1つのラベルにします。制約を使う独自の`target_kind = "score"`の学習データ集合は`learns_constraints = True`を設定します。設定しないと、管理部品が制約を学習しないという警告が準備時に出ます。

```python
import numpy as np
import saealib as sl
from saealib.surrogate.training_set import TrainingData


class ConstraintFeasibilitySet(sl.surrogate.training_set.TrainingSet):
    """Label one constraint's feasible rows as 1 and the rest as 0."""

    target_kind = "score"
    learns_constraints = True

    def __init__(self, index=0):
        self.index = index

    def build(
        self,
        archive,
        population,
        candidate_x=None,
        *,
        comparator=None,
        feature_encoder=None,
    ):
        del population, candidate_x, comparator, feature_encoder
        values = archive.get_array("g")[:, self.index]
        constraint = self.problem.constraints[self.index]
        labels = np.array(
            [float(constraint.violation_from_value(value) == 0.0) for value in values]
        )
        return TrainingData(
            train_x=archive.get_array("x"),
            train_y=labels[:, None],
        )


classifier = sl.surrogate.manager.Global(
    sl.surrogate.SklearnRFCClassification(n_estimators=20, random_state=0),
    ConstraintFeasibilitySet(0),
)
```

制約ごとに1つの分類器を作り、そのチャンネルを`sl.surrogate.manager.Composite`でまとめるか、自作の管理部品や獲得関数から読みます。

## 代理モデル行への制約予測の適用

戦略が真に評価されていない行を保持する場合（たとえば`sl.strategy.IndividualBased`の予測行、`sl.feedback.Mixed`を使う`sl.strategy.PreSelection`の予測行、`sl.strategy.GenerationBased`の内側の世代）、実行側はその行に予測した制約値と違反量を付けることができます。適用するのは、問題に制約があり、予測に保存種別`"constraint"`のチャンネルがちょうど1つあってその列数が制約数と一致し（チャンネル名は使いません）、フィードバックビルダーが`g`と`cv`の両方を`None`のまま返した場合だけです。
真に評価されておらず目的値の出所が予測であるフィードバック行ごとに、候補IDが指す候補の予測制約値を読み、有効な最適化の`violation_aggregator`と制約定義で`cv`を計算します。そのため独自の`violation_from_value`や`x`と`g`を読む集約がそのまま効きます。行は候補IDで対応付けるので、自作のフィードバックビルダーが行を並べ替えたり一部だけ返したりしても対応します。`sl.feedback.Predicted`のように目的値については全行を予測として扱うビルダーでも、実際に評価された候補は評価済みの`g`、`cv`、出所を保ち、そのビルダーの目的値の方針は変更しません。独自に`g`か`cv`を返すフィードバックも変更しません。
制約予測チャンネルがない、制約チャンネルが複数ある、または列数が違う場合は行を変更しません。制約予測がない行は現在の`g`と`cv`を保ちます（既定の流れではプレースホルダーは`g=0`と`cv=0`です）。
実行側は各行の制約値の出所を非公開の列に記録します。値は真の評価、予測した制約値、未記録です。このコードはこの列だけのもので、真の評価が記録を上書きします。この記録により、プレースホルダーの`g=0`と、実際に評価または予測した`g=0`を区別できます。フィードバックのコードは毎回新しく書き、評価済みの行は真、予測した`g`を与えた行は予測、それ以外は未記録とし、候補がすでに持っているこの列の値は読みません。補完された行は予測した`g`の有無にかかわらず未記録です。
`sl.feedback.ComparatorWorstFallback`は実際に埋めた行をフィードバックのartifactsの非公開の真偽値マスクに記録します。戦略はそのマスクを1回だけ読み、その行の`cv`を個体群の有限な`cv`の最大値以上にします。予測した`g`がある場合はその集約値も使い、サロゲートが制約を予測しない場合も同じです。マスクは後へ渡しません。この下限を受けるのはマスクに記録された行だけで、artifactsを落とすラッパーのビルダーは下限を受けず、派生クラスは記録を継承し、独自に`g`か`cv`を返すビルダーは何も記録しません。`sl.problem.ViolationAggregator`を差し替えたり引数を変更したりしたときは、真の評価を持つ行と有限な予測制約値を持つ予測行の`cv`を`g`から作り直し、未記録の行（補完行を含む）は現在の`cv`を保ちます。そのため、置き換えられるまで補完行は前の集約の`cv`を持ちます。予測した制約値がNaNまたは無限大の行は値なしになり、目的値がNaN、`cv`が正の無限大になって、値のある行より後ろに並び、集約の変更後も値なしのままです。
### 予測制約による候補の並べ替え

問題に制約があり、予測に利用できる制約予測があり、獲得関数（合成なら各部分）が制約予測を持つチャンネルを読んでいないとき、戦略は予測した制約値でも候補を並べ替えます。判定には獲得関数や合成の各部分が実際に読むチャンネルを使い、`channels`の宣言では判定しません。制約チャンネルを読めるが目的値チャンネルを読む獲得関数も並べ替えの対象になり、制約回帰チャンネルを読む部分を持つ`EI × PoF`では制約を二重に数えないよう並べ替えを行いません。
目的値チャンネルも、獲得関数または合成の各部分が実際に読むチャンネルのうち目的値を持つものから選びます。目的値を持つそのようなチャンネルが1つだけなら、その値を比較に使い、比較値はそのチャンネル自身の名前で置き換えます。読む目的値チャンネルがない場合（ラベルや順位だけを読む場合）は、`"objective"`という名前のチャンネルが目的値を持つならそれを使い、そうでなければ予測の中で目的値を持つ唯一のチャンネルを使います。目的値チャンネルを複数読む、目的値チャンネルが複数あって一意に選べない、または選んだチャンネルの列数が目的値の数と一致しない場合は推測せず並べ替えを行わず、制約予測の警告とは別の実行ごとに1回のフラグで、予測した制約値を候補の並べ替えに使わないことと理由を`RuntimeWarning`で1回だけ通知します。目的値の予測チャンネルが1つもない場合は警告を出さずに並べ替えを行いません。
戦略は選んだ予測目的値、制約値、集約した`cv`を持つ予測個体群を作り、比較器の制約規則から段と比較値を受け取ります（`sl.comparator.Comparator._rule_result`）。その比較値を予測した目的値の代わりに獲得関数へ渡し、段が小さい順、同じ段の中は獲得点数の順に並べます。`sl.comparator.constraint_rule.FeasibilityFirst`は実行可能な行（`cv <= eps_cv`）を点数の順に、実行不可能な行を予測違反の順に並べます。`sl.comparator.constraint_rule.Penalty`と自作のペナルティ規則は補正した値で点数を付け、実行可能な行では目的値と等しいため基準値と単位が合います。`sl.comparator.constraint_rule.StochasticRanking`は規則が決めた順に従います。個体ベースと事前選択の戦略、および評価計画が獲得点数を使うときの世代ベース戦略に適用されます。
予測行がすべて同じ段なら獲得点数は変わりません。規則が複数の段を作るときは`Proposal.scores`が順位（大きいほど良い）になり、元の点数の大きさは残らず、段も点数も同じ候補は同じ順位になります。規則が返した追加の値列は獲得関数へ渡しません。拡張ラグランジュのように実行可能な行の値も変える規則では、獲得関数の基準値と単位がずれます（制限）。
分類器と制約回帰を同じ合成サロゲート管理部品に置いた構成でも、獲得関数が制約回帰チャンネルではなく分類器のチャンネルを読む場合（たとえば目的値と実行可能性分類のチャンネルを組み合わせた獲得関数）は並べ替えを行います。比較器の段には制約回帰の予測を使い、分類器の点数はそのままにします。予測制約値は制約対応の獲得関数の代わりではありません。PoFのように制約回帰チャンネル自体を読む獲得関数は自分の点数を保ち、並べ替えの対象になりません。

制限：適用するのは上記の予測制約値だけです。サロゲートを省略したときは既定の管理部品が目的とすべての制約を学習し、明示した管理部品は設定どおりに動かします。`sl.acquisition.ProbabilityOfFeasibility`と`sl.acquisition.ProductOfFeasibility`は変更しません。`computed=True`の制約は、これらの判定の前に制約予測チャンネル内で直接計算した値に置き換えられます。制約の一部だけの予測、複数の制約チャンネル、列数の不一致は解釈せず無視します。制約予測チャンネルが1つ以上あるのに、複数の制約チャンネルがあるか列数が制約数と一致しないため使えない場合は、行を変更せず、実行ごとに1回`RuntimeWarning`を送出します。この検査は予測制約値を必要とする行があるかどうかに依存せず、すべての候補が実評価済みの場合やフィードバック行がない場合にも行われます。制約チャンネルがない予測と制約のない問題は、その警告を出さず制約予測なしとして扱います。独自に`g`か`cv`を返すビルダーは、その値をそのまま使い、使えない制約予測についての警告も出しません。`sl.algorithm.PSO`のパーソナルベストは制約の出所を追わず従来の目的値の出所の規則を保ちます。制約値の出所の列は非公開で、公開スキーマの約束には含まれません。

## 違反の集約

集約値`cv`の役割は、実行不可能な解どうしを順位付けることだけです。
既定の合計は「すべての制約ごとの違反が0のとき、かつそのときに限り`cv == 0`」と単調性を満たします。
独自の集約はこの同値性から離れられます。下のepsilon集約は等式制約の許容幅の内側でも`|h|`を返すため、報告上は実行可能な行の`cv`が正になります。探索はその`cv`を使いますが、報告される実行可能性は制約定義で決まります。

集約関数または`sl.problem.ViolationAggregator`を`Optimizer(problem, violation_aggregator=...)`、`minimize(..., violation_aggregator=...)`、`maximize(..., violation_aggregator=...)`、またはpresetに渡します。
既定は制約ごとの違反量を合計する`sl.problem.ViolationAggregator()`です。

集約は必ず3つの引数すべてを渡して呼び出します。

```text
f(violations, x, g) -> cv
```

- **`violations`**：形状`(n_rows, n_constraints)`の、制約ごとの違反量です。各制約のしきい値または許容幅を反映済みで、0以上です。
- **`x`**：それらの行の解です。ベクトルゲノムでは個体群の`x`列、それ以外の表現では個体群が行ごとに保存しているもの（ゲノムバッチ）です。
- **`g`**：生の制約値で、形状は`(n_rows, n_constraints)`です。

3つの配列は読み取り専用のビューです。書き込むと集約の名前を示すエラーになり、保存値は変わりません。
戻り値は行ごとに1つずつ、0以上の値で、形状は`(n_rows,)`です。正の無限大は有効な値なので、生の制約値`+inf`から`cv`が`+inf`になることがあります。拒否するのはNaN、負の値、形状違いだけです。
実行側は関数のシグネチャを調べて呼び分けず、常に同じ3引数を渡します。
不正な戻り値または例外は、集約の名前を示すエラーになります。

通常の関数もそのまま渡せます。

```python
import numpy as np
import saealib as sl
from saealib import (
    InequalityConstraint,
    Optimizer,
    Problem,
    max_fe,
)

problem = Problem(
    func=lambda x: float(np.sum(np.asarray(x) ** 2)),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
    constraints=[InequalityConstraint(lambda x: 1.0 - float(np.sum(x)))],
)


def squared_sum(violations, x, g):
    del x, g
    return np.sum(violations**2, axis=1)


optimizer = Optimizer(
    problem,
    strategy=sl.strategy.Direct(),
    initializer=sl.initializer.LHS(12, 8),
    termination=max_fe(20),
    violation_aggregator=squared_sum,
)
with optimizer.create_runtime(seed=0) as runtime:
    state = runtime.run()
print(state.archive.get_array("cv"))
```

部品として書く場合は`sl.problem.ViolationAggregator`を継承し、`aggregate(self, violations, x, g)`をオーバーライドします。
しきい値や制約の種類が必要な関数は、`self.problem`から読み取り専用の制約を参照できます。

`EvaluationResult`は`cv`を持たなくなりました。自作評価器は生の`f`と`g`だけを返します。
確定点で集約を差し替えたり、集約または子部品の引数を変更したりすると、実行中の評価の完了を待ってから、評価を実行せずに保存済みの`g`から`cv`を作り直します。対象は個体群とアーカイブの真の評価を持つ行、有限な予測制約値を持つ予測行、記録した由来が真の評価であるPSOの初期化済みパーソナルベスト、そしてアーカイブから独自の挿入規則で作り直すParetoアーカイブです。制約値の出所が未記録の行は現在の`cv`を保ち、非有限の予測制約値を持つ行は値なしのままにし、予測行由来のパーソナルベストは現在の`cv`を保ちます。
新しい集約と子部品は呼び出す前に問題と乱数ストリームへ結び付けます。
同じ確定点で集約を変更し、評価を要求する遷移を実行することはできません。二つの変更は別のステップに分けてください。
新しい集約が失敗するか不正な値を返すと、コミットは拒否され、適用済みのパラメータ書き込みはすべて元に戻ります。
`g`を持たない行は現在の扱いを保ちます。
pymooやDEAPの実行中は、制約規則の変更と同じ理由で集約の変更を確定点で拒否します。
複数の島の結果を統合するとき、すべての島の集約が同じオブジェクトか、同じ型で引数も等しければ`cv`の値を保ち、そうでなければ既定の合計を示す警告を出して統合した行を既定の合計で作り直します。

### 以前のepsilon集約

以前の`EpsilonConstraintHandler`の集約（等式は`|h(x)|`、不等式は`max(0, g(x) - threshold) ** 2`、{cite}`mezuramontes2011epsilon`）は、生の`g`を読む関数として表せます。この例は`constraint.threshold`を直接読むため、`g <= threshold`の形の制約を前提とします。
`violations`は等式の許容幅を反映済みなので、許容幅の内側では違反量が0になります。一方この例は`abs(h)`を返します（許容幅0.1で等式値0.05なら0.05）。等式の許容幅を0に変えるのではなく生の`g`を読んでください。許容幅を0にすると報告される実行可能性が変わるためです。

```python
import numpy as np
import saealib as sl
from saealib import (
    EqualityConstraint,
    InequalityConstraint,
    Optimizer,
    Problem,
    max_fe,
)


class EpsilonAggregation(sl.problem.ViolationAggregator):
    def aggregate(self, violations, x, g):
        del x, violations
        total = np.zeros(len(g))
        for column, constraint in enumerate(self.problem.constraints):
            raw = g[:, column]
            if isinstance(constraint, EqualityConstraint):
                total += np.abs(raw)
            else:
                total += np.maximum(0.0, raw - constraint.threshold) ** 2
        return total


problem = Problem(
    func=lambda x: float(np.sum(np.asarray(x) ** 2)),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
    constraints=[
        InequalityConstraint(lambda x: 1.0 - float(np.sum(x))),
        EqualityConstraint(lambda x: float(x[0] - x[1]), tolerance=1e-4),
    ],
)
optimizer = Optimizer(
    problem,
    strategy=sl.strategy.Direct(),
    initializer=sl.initializer.LHS(12, 8),
    termination=max_fe(20),
    violation_aggregator=EpsilonAggregation(),
)
```

等式は通常の許容幅のままなので、報告される実行可能性は変わりません。
探索側の緩和は引き続き比較器の制約規則が持ちます。`sl.comparator.constraint_rule.FeasibilityFirst(eps_cv=...)`が現在値を保持し、`sl.controller.EpsilonSchedule`が確定点で書き込みます。

確定点では`SetParameter`で集約の宣言済み引数を調整でき、`ReplaceComponent`で差し替えられます。`SetParameter`と`ReplaceComponent`は`"repair"`や`"repair[0]"`のような番号付きの部品にも使えます。
`branch`や`solve`のコピーは設定済みの集約と修復部品を保持し、入れ子の最適化の位置はコンポーネント木に従います（`"islands[0].repair"`、`"islands[0].violation_aggregator"`）。

## 修復

`sl.repair.Repair`は1つのメソッドを持つコンポーネントのロールです。

```python
import saealib as sl
class Repair(Component):
    def repair(self, x, *, constraints, lb, ub) -> np.ndarray: ...
```

`Optimizer(repair=...)`、`minimize(repair=...)`、`maximize(repair=...)`は`sl.repair.Repair`1つ、またはその並びを受け取ります。
部品は各候補に順番に適用され、その後に共通の関数が必ず境界への切り詰めと整数・カテゴリ変数の丸めを行います。利用者の部品が何を返しても同じです。
NaNや不正な形状を返した部品は、その部品名を示すエラーになります。
組み込みの部品は`sl.repair.BoundReflect`、`sl.repair.BoundReinit`（部品の`self.rng`から抽選）、`sl.repair.Gradient(max_iter=1, epsilon=1e-6)`です（{cite}`chootinan2006gradientrepair`）。
`gradient()`が`None`を返す制約はスキップされず、前進差分の数値近似へフォールバックします。

`sl.repair.Gradient`は最大`max_iter`回の外側反復を行い、違反した制約がなくなったとき、または最大の変化`dx`が`epsilon`より小さくなったときに早期終了します。`max_iter`は非負の整数または整数値の浮動小数で、構築時と`SetParameter`で検査されます。0も許され、解を変更せずに返します。各反復では、すべての制約の値を読むために1回ずつ評価します。`gradient()`が`None`を返す違反制約では、その値を再利用し、変数ごとに1回の前進差分評価を追加します。`h_j = sqrt(eps) * max(1, |x_j|)`として、勾配の成分は`(g(x + h_j e_j) - g(x)) / h_j`です（`eps`は`float64`のイプシロン）。したがって1回の反復で、数値勾配を使う違反制約は`1 + dim`回、満たされた制約は1回呼ばれ、`gradient()`がベクトルを返す制約には差分評価が追加されません。これらの制約呼び出しは`fe`に数えられません。

修復は3段で行います。

| 段 | 行う側 | 使える値 | 役割 |
|---|---|---|---|
| 第1段：計算の中の扱い | 計算を行う演算子や手法の部品（`sl.algorithm.GA`の交叉・突然変異演算子、手法自身の修復部品など） | その計算が受け取る値と、その問題の境界・制約だけ | 範囲外の入力から計算を守ります。子を境界内に収めても、範囲外のまま返してもかまいません |
| 第2段：`Optimizer`の修復 | `Optimizer(repair=...)`で設定した部品 | 候補の`x`、問題の`constraints`・`lb`・`ub` | いちばん外側の`ask()`の出口で、各候補に順番に1回適用します |
| 第3段：最終的な射影 | 実行側 | 第2段の結果、問題の境界、変数の型 | 必ず境界へ切り詰め、整数変数とカテゴリ変数を丸めます |

第1段で境界内に収まった候補には、`sl.repair.BoundReflect`や`sl.repair.BoundReinit`のような範囲だけを見る部品は何もしません。`sl.repair.Gradient`のような制約の修復は、候補と制約を読むため引き続き働きます。初期候補には第1段がありません。目的値を持たない行は評価の前に第2段と第3段を1回だけ通り、[sl.initializer.Initializer](../execution_and_evaluation/initialization.md)で説明しています。独自アルゴリズムが返した候補も同じ第2段と第3段を1回通ります。評価済みの点は再び修復されません。`sl.algorithm.GA`が`duplicate_elimination`を使うときは、`ask()`の中で子個体と個体群を比べるためにコピーへ第2段と第3段を実行します。返す行はask出口で第2段と第3段を1回通り、照合には修復の呼び出しと制約の評価が追加されます。

実行中にアルゴリズムや演算子を差し替えると、その部品が持っていた第1段だけが外れます。`Optimizer`の`repair`部品と最終的な射影はそのまま残ります。非ベクトルゲノム（順列や系列）では準備時に`repair=`が明確な診断付きで拒否され、既定の動作は変わりません。組み込みの交叉・突然変異演算子は、分数の分布指数を含む範囲外の入力に自分で備えます。子を境界内に収めるか、`Optimizer`の修復に任せるかは各演算子のページに書きます。
`sl.repair.Gradient`は整数変数だけの問題を準備時と直接の修復呼び出しで拒否します。差分勾配には小数の摂動が必要ですが、整数変数だけの問題では制約関数に整数配列が渡されるためです。連続変数を使うか`sl.repair.Gradient`を外してください。連続変数だけの問題と連続・整数の混合問題は変わりなく動作します。これらの問題では制約関数に浮動小数点配列が渡るため、すべての変数を有限差分で摂動できます。混合問題では修復後に共通の境界切り詰めと丸めの手順で整数変数を丸めます。

## 制約の勾配

`InequalityConstraint.gradient(x)`は既定で`None`を返します。
解析的な勾配ベクトルを返すようオーバーライドしない場合、`sl.repair.Gradient`は数値近似へフォールバックします。

**`violation_from_value(g)`**：生の制約値`g(x)`から違反量への変換を定義します。
既定は`max(0, g - threshold)`です。
`EqualityConstraint`はこのメソッドだけをオーバーライドし、`max(0, |h(x)| - tolerance)`を定義します。

## 実行可能区間

`InequalityConstraint.feasible_intervals()`と`EqualityConstraint.feasible_intervals()`は、生の制約値`g(x)`の実行可能な値を、互いに重ならない閉区間`(lower, upper)`のタプルとして返します。
既定は`((-inf, threshold),)`と`((-tolerance, tolerance),)`です。

`violation_from_value(g) == 0`は、結果、アーカイブ、分類学習データ、比較器の実行可能性の定義として残ります。以下に挙げる部品で使わない制約は新しいメソッドを必要とせず、検査もされません。
区間を読むのは`sl.acquisition.ProbabilityOfFeasibility`、`sl.acquisition.ProductOfFeasibility`、`sl.repair.Gradient`だけで、実行の準備時、または直接の`score()`・`repair()`呼び出しの開始時に、呼び出しごとに1回だけ検査します。

`violation_from_value()`を`feasible_intervals()`を定義するクラスより派生したクラスでオーバーライドする場合は、`feasible_intervals()`もオーバーライドする必要があります。
違反量が基本の違反量を定数倍するだけなら`super().feasible_intervals()`を返し、そうでなければ違反量と一致する区間を返します。
空の結果、NaN、上限より大きい下限、重なる区間、接する区間は拒否されます。書く順番は関係ありません。

組み込みの2つの定義以外のクラスでは、各有限端の遠方、および各隙間の内側の点で`violation_from_value(g) == 0`と区間を比較し、食い違う値で拒否します。各端から`1e-6 * max(1, |end|)`より近い点は調べないため、その幅より狭い差や隙間は見つかりません。
この比較は書き間違いを見つけるためのもので、任意の制約で両者がいたるところ一致することの証明ではなく、正しい宣言が拒否された場合は、大きな中心値を通した計算ではなく端からの距離として違反量を書いてください。

実行可能性の確率は、各区間のガウス確率を合計して計算します。`lower == -upper`の区間は`abs(mean)`と上端を使う等式の式をビット単位でそのまま使い、それ以外の有界区間は両端の確率の差をとり、`mean <= lower`では鏡像の生存確率の差を使って上側の裾の打ち消しを避けます。
制約の全区間が1点だけなら、確率は常に0なので`sl.acquisition.ProbabilityOfFeasibility`と`sl.acquisition.ProductOfFeasibility`は拒否します（等式の許容幅が0のときと同じです）。
`sl.repair.Gradient`は実行不可能な値を最も近い区間の最も近い端へ動かします。基本の`violation_from_value()`を保つ`EqualityConstraint`は目標を0のままにします。
組み込みの制約での結果は変わりません。

## 制約規則

比較器は制約の扱いを子コンポーネントの`constraint_rule`に委ねます。規則は`apply(population)`から`(tier, values)`を返します。段が小さい行が常に勝ち、同じ段の行は`values`で比べます。`values`の先頭`n_obj`列は`self.direction`に従い、それより右の列は小さいほど良いです。`self.direction`は比較器が順位付けに使っている方向で、読み取り専用です。1目的問題に追加の違反列を付けると、`sl.comparator.NSGA2`では2目的のPareto順位付けになります。

```python
import numpy as np
import saealib as sl
from saealib import (
    InequalityConstraint,
    Optimizer,
    Problem,
    max_fe,
)

problem = Problem(
    func=lambda x: np.asarray([float(np.sum(np.asarray(x) ** 2))]),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
    constraints=[InequalityConstraint(lambda x: 1.0 - float(np.sum(x)))],
)


class ViolationAsObjective(sl.comparator.constraint_rule.ConstraintRule):
    """Add the constraint violation as a smaller-better value column."""

    def apply(self, population):
        f = np.asarray(population.get_array("f"), dtype=float)
        cv = np.asarray(population.get_array("cv"), dtype=float)
        return np.zeros(len(cv)), np.column_stack([f, cv])


optimizer = Optimizer(
    problem,
    strategy=sl.strategy.Direct(),
    comparator=sl.comparator.NSGA2(
        constraint_rule=ViolationAsObjective(),
    ),
    initializer=sl.initializer.LHS(12, 8),
    termination=max_fe(20),
)
with optimizer.create_runtime(seed=0) as runtime:
    state = runtime.run()
print(len(state.archive))
```

組み込みの規則は`sl.comparator.constraint_rule.FeasibilityFirst(eps_cv=0.0)`（既定）、`sl.comparator.constraint_rule.Penalty(weight=10.0)`（全行を同じ段に置き、違反量で目的値を罰する）、`sl.comparator.constraint_rule.StochasticRanking(pf=0.45)`（Runarsson--Yaoの確率的ランキング。`rank_objectives`で比較器の目的順位を借ります）です。

## コントローラーを使った拡張ラグランジュ法

規則は生の`g`を読み、問題の制約が持つしきい値を使えます。この例はコントローラーも含めて`g <= threshold`の形の制約を前提とします。乗数は規則自身のパラメータとし、コントローラーが確定点で`comparator.constraint_rule`への`SetParameter`によって更新します。

```python
import numpy as np
import saealib as sl
from saealib import (
    InequalityConstraint,
    Optimizer,
    Problem,
    SetParameter,
    max_fe,
)
from saealib.core import Position
from saealib.component import runtime_parameters

problem = Problem(
    func=lambda x: float(np.sum(np.asarray(x) ** 2)),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
    constraints=[InequalityConstraint(lambda x: 1.0 - float(np.sum(x)))],
)


@runtime_parameters("lam", "mu")
class AugmentedLagrangian(sl.comparator.constraint_rule.ConstraintRule):
    def __init__(self, lam, mu=1.0):
        self.lam = np.asarray(lam, dtype=float)
        self.mu = float(mu)

    def apply(self, population):
        f = np.asarray(population.get_array("f"), dtype=float)
        g = np.asarray(population.get_array("g"), dtype=float)
        thresholds = np.array([c.threshold for c in self.problem.constraints])
        c = g - thresholds
        term = (np.maximum(0.0, self.lam + self.mu * c) ** 2 - self.lam**2)
        penalty = term.sum(axis=1) / (2.0 * self.mu)
        return np.zeros(len(c)), f - penalty[:, None] * self.direction


class UpdateMultipliers(sl.controller.Controller):
    def __init__(self, every=1):
        self.every = every

    def decide(self, state):
        if state.gen == 0 or state.gen % self.every:
            return ()
        rule = state.tree[Position.parse("comparator.constraint_rule")]
        archive = state.archive.extract(np.arange(len(state.archive)))
        best = int(state.comparator.sort_population(archive)[0])
        g = np.asarray(archive.get_array("g")[best], dtype=float)
        thresholds = np.array([c.threshold for c in state.problem.constraints])
        lam = np.maximum(0.0, rule.lam + rule.mu * (g - thresholds))
        return (SetParameter("comparator.constraint_rule", "lam", lam),)


optimizer = Optimizer(
    problem,
    strategy=sl.strategy.Direct(),
    comparator=sl.comparator.SingleObjective(
        constraint_rule=AugmentedLagrangian([0.0]),
    ),
    initializer=sl.initializer.LHS(20, 20),
    termination=max_fe(400),
)
runtime = optimizer.create_runtime(seed=0)
runtime.add_controller(UpdateMultipliers(every=1))
try:
    state = runtime.run()
    print(len(state.archive), runtime.optimizer.comparator.constraint_rule.lam)
finally:
    runtime.close()
```

## 関連コンポーネント

- [制約付き最適化](../../tutorials/constraints.md)：制約の定義と修復・違反集約の設定
- [Problem](problem.md)：生の評価、実行可能性、Optimizerが持つ設定
- [sl.comparator.Comparator](comparators.md)：`eps_cv`を探索側の緩和として持つ`constraint_rule`

## 参照

- {py:class}`sl.problem.ViolationAggregator`
- {py:class}`sl.repair.Repair`
- {py:class}`sl.repair.BoundReflect`
- {py:class}`sl.repair.BoundReinit`
- {py:class}`saealib.repair.Gradient`
- {py:class}`saealib.InequalityConstraint`
- {py:class}`saealib.EqualityConstraint`
- {py:func}`saealib.linear_epsilon_schedule`
- {py:func}`saealib.exponential_epsilon_schedule`
