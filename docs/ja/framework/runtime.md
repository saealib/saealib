---
primary_layer: layer4
related_layers: [layer3]
page_type: concept
---

# Runtime

`Optimizer.create_runtime()`は実行を準備し、`Runtime`を返します。
ランタイムは最適化を1ステップずつ進め、公開された観測、コールバック、結果を提供します。

## Runtimeの役割

`Runtime`は、オプティマイザーの実行用コピー、評価台帳、公開中の`OptimizationState`、コールバックマネージャーを所有します。
コンポーネントツリーを駆動します。ルートのOptimizerは戦略、初期化器、終了条件、比較器、子コンポーネントを持ち、ランタイムはロールメソッドを呼び出し、選択されたEvaluatorで提案を評価し、境界ごとに観測を公開します。

`Runtime`は、`step()`、`iterate()`、`run()`が前進を求めるまで何も評価しません。
リソースと結び付けを閉じるためにコンテキストマネージャーとして使います。

```python
import numpy as np
import saealib as sl
from saealib import (
    GenerationEndEvent,
    Optimizer,
    Problem,
    max_fe,
)

problem = Problem(
    lambda x: float(np.sum(np.asarray(x) ** 2)),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
)
optimizer = Optimizer(
    problem,
    initializer=sl.initializer.LHS(8, 4),
    termination=max_fe(20),
)
seen = []
with optimizer.create_runtime(seed=0) as runtime:
    runtime.callbacks.register(GenerationEndEvent, lambda event: seen.append(event.ctx.gen))
    runtime.run()
    result = runtime.result()
print(result.fe, len(seen) > 0)
```

## ステップ、反復、実行、結果

| 呼び出し | 動作 |
|---|---|
| `runtime.step()` | 1ステップ進め、`StepStatus`（`ADVANCED`、`WAITING`、`FINISHED`）を返します。 |
| `runtime.iterate()` | 前進する各公開の`OptimizationState`観測を、実行終了まで返します。 |
| `runtime.run()` | 実行を終了まで進め、最後の観測を返します。 |
| `runtime.result()` | 最も外側の最適化、または引数で渡した長時間存続する最適化の現在の`Result`を返します。 |
| `runtime.close()` | 実行のリソースと結び付けを解放します。コンテキストマネージャーが呼びます。`create_runtime(evaluator=...)`に渡したEvaluatorは閉じません。`sl.evaluator.Async`は、使う実行がなくなったら自身の`close()`で閉じてください。 |

`on_failure="raise"`での評価失敗は`step()`または`run()`から送出されます。もう一度`step()`または`run()`を呼ぶと、最後に公開された観測から続行します。すでに計算済みの行は候補IDと値を保ち、失敗した行と未評価の行だけが再試行されて再課金されます。後の呼び出しが成功するまで、`runtime.result()`と観測は最後の公開状態を表します。

`runtime.optimizer`は実行用に準備されたオプティマイザーのコピーです。`runtime.callbacks`は実行の`CallbackManager`です。`runtime.histories`は実行の記録済み履歴を返します。

## 構築時と利用時

`Optimizer.create_runtime(seed=..., evaluator=..., history_channels=..., on_rejection=...)`はオプティマイザーをコピーし、省略されたコンポーネントを組み込み構成と戦略の既定値から補い、`rng`と`problem`を結び付け、構成を検証します。
元のオプティマイザーは実行によって変更されません。

`validate()`がERRORを報告する構成（必要なコンポーネントの不足、位置に合わないロールのコンポーネントなど）では、`create_runtime()`は評価を始める前に`ConfigurationError`を送出します。各部の問題は`diagnostics`にまとめて入ります。コンポーネント自身の`check_problem()`フックが報告する問題は、各部の問題がなくなってから報告されます。WARNINGでは実行を断りません。`solve()`と`branch()`で始める最適化にも同じ検査が掛かります。

実行を再現するには、同じ環境と同じコンポーネント構成で、同じ`seed`を`create_runtime`（または`minimize`/`maximize`）に渡します。コンポーネントには、実行が渡す生成器だけから乱数を引き、それ以外は決定的に動作するものを使います。目的関数は決定的なもの、評価は直列、終了条件は時間に依存しないものにしてください。
非同期評価では、直列評価の代わりに、同じ評価結果が同じ順序と同じまとまりで反映されることが条件になります。これはシードでは決まらず、ランタイムは記録も再生もしません。

コンポーネントに明示した`seed`は導出ストリームを置き換えるため、実行シードやbranchキーが変わっても同じ値を引きます。
1つの最適化が同じステップの中で、同じ`common`を渡して`branch()`や`solve()`で作ったコピーも、テンプレートやキーによらず同じ乱数を引きます。
branchごとに独立したストリームが必要なら、コンポーネントの`seed`と`common`をどちらも省略し、異なるキーを使ってください。

`Optimizer.validate()`は準備されたコピーのERROR診断を整形して返し、`Optimizer.diagnose()`はすべての重大度の診断を返し、`Optimizer.describe()`は準備済みコンポーネントツリーを位置、クラス、親とともに列挙します。

## 実行中の構成変更

実行中の変更は、現在のステップが完了して次の提案が始まるまでのコミットポイントで適用されます。

- `runtime.request(SetParameter(position, name, value))`はパラメータ書き込みを予約します。
- `runtime.request(ReplaceComponent(position, component, transition=None))`は構造置換を予約します。`Transition`はPopulation、Archive、ParetoArchiveの列変更を準備し、`EvaluateRows`でPopulationの行の真の評価を要求できます。
- `runtime.add_controller(controller)`は`sl.controller.Controller`を登録し、その`decide(state)`がコミット済みステップごとに`SetParameter`と`ReplaceComponent`コマンドを返します。組み込みコントローラーには`sl.controller.FixedSchedule`、`sl.controller.Threshold`、`sl.controller.Smoothed`、`sl.controller.Stagnation`、`sl.controller.EpsilonSchedule`、`sl.controller.ParameterSchedule`があります。
- `component.pending.name = value`と`del component.pending.name`は、結び付け済みコンポーネントの変更を保留または取消します。ルートでは`runtime.optimizer.pending.name`を使います。子では、対象パスを明示する位置付きコマンドを使います。

変更には`create_runtime()`と同じ検査が掛かります。同じコミットポイントでパラメータ値も書き込むときは、`check_problem()`のように値に依存しうる検査を、新しい値で1回だけ行います。置換でパラメータを宣言していたコンポーネントがなくなった場合、置換はそのまま適用し、その宣言を失ったパラメータへの書き込みだけを`RuntimeWarning`付きで飛ばします。それ以外の無効な書き込みは引き続き拒否されます。

`Optimizer`、付属の戦略、`sl.algorithm.GA`、`sl.algorithm.GenomeGA`、サロゲートマネージャーには、コンポーネントを1つ受け取るスロットがあります。そこではコンポーネントのリストや辞書は断られます。`sl.surrogate.manager.Composite.managers`では辞書以外が断られます。どのクラスもロールを宣言していない属性は、いま入っているコンポーネントのロールを保ちます。`None`、空のコンテナ、別のロールのコンポーネントは断られます。自分で書く戦略は、1つのスロットに複数のコンポーネントを持てます。たとえば`algorithm`にアルゴリズムのリストを置けます。それぞれの要素にはスロットのロールが必要です。
`Component`を直接継承したクラスにはロールがなく、ロールのある位置では断られます。突然変異の演算子なら`sl.mutation.Mutation`のように、ロールの基底クラスを継承してください。

実行が終わった後の`request()`と`pending`への書き込みは、コード`runtime_finished`の`ConfigurationError`を送出します。`RunEndEvent`のハンドラーの中でも同じです。Initializerが候補を出すのはステップ0だけなので、Initializerの置換と`n_init_archive`などのパラメータの変更は、ステップ0の後では断られます。

### コントローラーの乱数

`sl.controller.Controller`を継承したコントローラーは、`decide()`の中と、返したコマンドを読み終えるまでの間、`self.rng`を読めます。
実行はコントローラーごとの生成器を実行シードと登録順の位置から導き、実行の間保持します。生成器はコントローラーに保存されません。
コントローラーのストリームはコンポーネントのストリームと別なので、コントローラーを追加してもコンポーネントの乱数と評価点は変わりません。
ストリームはコントローラーのオブジェクトではなく、実行による`decide()`の呼び出しに属するので、別のコントローラーの`decide()`を呼ぶコントローラーはその呼び出しとストリームを共有します。

実行による`decide()`の呼び出しと返したコマンドの消費の外で`self.rng`を読むと、コード`component_unbound`の`ConfigurationError`になります。
`decide()`の中で起動したスレッドは`self.rng`を持ちません。
`self.rng`への代入と、コントローラーのクラスまたはそのMixinでの`rng`の定義は、コード`reserved_attribute`の`ConfigurationError`になります。
`sl.controller.Controller`を継承しないコントローラーもそのまま登録でき、`self.rng`を持ちません。

```python
import numpy as np
import saealib as sl
from saealib import (
    Optimizer,
    Problem,
    SetParameter,
    max_gen,
)


class RandomRelaxation(sl.controller.Controller):
    def decide(self, state):
        return (
            SetParameter(
                "comparator.constraint_rule",
                "eps_cv",
                float(self.rng.uniform(0.0, 0.1)),
            ),
        )


problem = Problem(
    lambda x: float(np.sum(np.asarray(x) ** 2)),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-1.0, -1.0],
    ub=[1.0, 1.0],
)
optimizer = Optimizer(
    problem,
    strategy=sl.strategy.Direct(),
    initializer=sl.initializer.LHS(4, 2),
    termination=max_gen(2),
)
with optimizer.create_runtime(seed=0) as runtime:
    runtime.add_controller(RandomRelaxation())
    runtime.run()
print(float(runtime.optimizer.comparator.constraint_rule.eps_cv))
```

### 1つのコミットポイントの中の順序

- 同じ位置への`ReplaceComponent`が2つ、または同じパラメータへの`SetParameter`が2つあるときは、最後の要求が有効です。
- 置換は要求の順に適用されます。親より先に要求した子は、置かれた先の親ごと失われます。親の後に要求した子は、新しい親に入ります。
- 宣言済みのruntime parameterは、すべての置換の後に書き込まれます。要求の順によらず、新しいコンポーネントに届きます。
- 宣言されていないパラメータは、コンポーネントを作り直して変更します。作り直しは置換として扱われます。後から同じ位置へ`ReplaceComponent`を要求すると、そちらが有効です。その位置か内側の位置の置換がすでに予約されているときは、`request()`がパラメータの変更を断ります。このようなパラメータは先に要求してください。

### 実行に渡すコンポーネント

`create_runtime()`がオプティマイザーをコピーするのと同じく、実行は要求されたコンポーネントのコピーを置きます。渡したコンポーネントに実行の状態は残らず、複数の実行で使えます。置かれたコピーは`runtime.optimizer`から読みます。

1つの実行の中では、同じオブジェクトは同じコピーを指します。置かれている間にもう一度要求しても何も変わりません。別のコンポーネントに替えた後で要求すると、コピーが以前の状態のまま戻ります。これは、渡したコンポーネントの内側にあるコンポーネントにも当てはまります。後から子だけを要求しても、子の状態と乱数は保たれます。実行がコピーした後に書き換えたコンポーネントが要求に含まれていると、要求は断られます。コピーしたときとコンストラクタ引数または子が違うものが、書き換えたコンポーネントに当たります。値を変えるときは、置かれたコピーに`SetParameter`を要求するか、新しいコンポーネントを渡してください。書き換えを元に戻せば、同じコンポーネントをまた使えます。最初の要求が断られたコンポーネントにはまだコピーがないため、直してからもう一度要求できます。コンポーネント、数値、文字列、配列、リスト、タプル、辞書のどれでもないオブジェクトは、内部を書き換えても検出されません。リストや配列の中にあるときも同じです。引数と同じ名前（または先頭に`_`を付けた名前）の属性に値を持たないクラスでも、書き換えは検出されません。コンストラクタ引数を記録しないクラスのコンポーネントでは、最初のコピーが使われ続けます。これらの場合は新しいコンポーネントを渡してください。
`copy.deepcopy`が失敗するコンポーネントは断られます。`__deepcopy__`がコンポーネント以外を返すときと、元とコンポーネントを共有するコピーを返すときも同じです。
実行を作ったオプティマイザーから取り出したコンポーネントは、実行にとって新しいコンポーネントです。要求すると新しいコピーから始まります。

### 断られた変更

`on_rejection`は、コミットポイントで変更が断られたときの動作を選びます。どちらの設定でも、公開済みの構成が有効なまま残り、そのコミットポイントの変更はすべて予約から外れます。進行中の評価を待っている変更は予約に残ります。

- `"continue"`は理由を付けて警告し、次の試行を実行します。
- `"stop"`は`ReplacementRejectedError`を送出します。次の`step()`は公開済みの構成で続きます。

例外の`diagnostics`には、断られた構成を実際に使わずに分かる理由がすべて入ります。構造に誤りがあると、構造に依存する誤りは報告されません。パラメータ値の適用は最初の失敗で止まります。`commands`には、そのコミットポイントの`SetParameter`と`ReplaceComponent`が、渡したオブジェクトのまま入ります。`pending`への書き込みは、同じ意味のコマンドとして入ります。誤ったコマンドを直し、すべてを同じ順で要求し直してください。

```python
import saealib as sl
from saealib import (
    ReplaceComponent,
    SetParameter,
    max_gen,
)
from saealib.exceptions import ReplacementRejectedError

optimizer = Optimizer(
    problem,
    strategy=sl.strategy.Direct(4),
    initializer=sl.initializer.Random(8, 8),
    termination=max_gen(3),
)
with optimizer.create_runtime(seed=0, on_rejection="stop") as runtime:
    runtime.step()
    runtime.request(SetParameter("strategy", "n_offspring", 6))
    runtime.request(
        ReplaceComponent("strategy.algorithm.parent_selection", sl.survivor_selection.Truncation())
    )
    try:
        runtime.step()
    except ReplacementRejectedError as error:
        for diagnostic in error.diagnostics:
            print(diagnostic.path, diagnostic.message)
        for command in error.commands:
            if isinstance(command, ReplaceComponent):
                command = ReplaceComponent(command.position, sl.parent_selection.Sequential())
            runtime.request(command)
    runtime.run()
    print(runtime.optimizer.strategy.n_offspring)
```

理由の位置は、要求した位置の子になることがあります。たとえばサロゲートマネージャーのない戦略では`strategy.surrogate_manager`です。

パラメータ値の適用中に送出された`ValidationError`と`ConfigurationError`、違反の集約の変更の拒否も、同じように扱われます。そのコミットポイントのすべてのパラメータ書き込みについて、セッターとハンドラーが変更した属性とスロット、コンポーネントの乱数生成器を復元します。コンテナ内部の直接変更や実行外の状態は復元されません。

行った時点ですでに誤っている変更は、それだけが断られます。`request()`と`pending`への書き込みはその場で`ConfigurationError`を送出し、すでに予約されている変更は残ります。コントローラーの`decide()`の中で`pending`に書き込んだときも同じで、`on_rejection`の設定によらず例外が`step()`の外に出ます。`on_rejection`に従わせるには、`decide()`からコマンドを返してください。コマンドが1つ断られると、そのコントローラーのほかのコマンドも取り消されます。`"stop"`では、同じコミットポイントで適用されるはずだった変更も断られます。

次の失敗は実行を停止し、`ReplacementRejectedError.recoverable`は`False`になります。値の適用中に送出されたその他の例外や割込み、`Transition`の失敗、評価を発行した後の失敗です。以後の`step()`は同じ例外を送出しますが、`runtime.result()`と最後の観測は変更前の状態を示します。`runtime.optimizer`と`runtime.optimizer.describe()`は、失敗した変更のコンポーネントをすでに示しています。公開済みのコンポーネントは観測のツリーで確認できます。続けるには新しいランタイムを作ってください。

### 変更の効果

どの契約にも宣言されていないパラメータ書き込みは、コンポーネントのロールがその値を直接読む場合、バインディングバージョンを再公開せずに値を変えます。構造置換は新しいバインディングバージョンを公開し、構成が変わったときに`ConfigurationCommittedEvent`を発火します。
必要なPopulation列を欠く置換は拒否されることがあります。列を準備する遷移を使うか、`Population.add_columns()`で追加します。
ロールメソッドの外からコンポーネント属性へ直接代入すると、結び付け済みの間は拒否されます。`pending`またはコマンドを使ってください。

## コールバックと観測

`runtime.callbacks.register(EventType, handler)`は、`RunStartEvent`、`RunEndEvent`、`GenerationStartEvent`、`GenerationEndEvent`、`PostEvaluationEvent`、`PostEvaluationRequestEvent`、`ConfigurationCommittedEvent`などのライフサイクルイベントを受け取ります。
ハンドラーは`event.ctx`を持つイベントを受け取ります。`event.ctx`は`archive`、`comparator`、`n_obj`、`gen`、`fe`、`problem`、`population`を公開する読み取り専用の観測プロトコルです。
`state.population`、`state.archive`、`state.pareto_archive`のような観測フィールドは読み取り専用ビューです。配列は`get_array()`で読みます。
公開後は、ハンドラーの例外や`KeyboardInterrupt`がその公開の残りのハンドラーとイベントを実行した後に再送出され、公開済みの状態と実行の利用可能性は保たれます。後続の失敗は配信後にその例外へ付加され、ノートを付加できない場合は警告で報告されます。公開から配信完了まで最初のSIGINTは保留され、失敗は到着順に合流し、2回目のSIGINTは即座に中断します。クローズを要求したハンドラーは残りのハンドラーとイベントを停止し、公開前のイベントとロールメソッドの例外はフェイルファストのままです。詳細は[CallbackManager](../concepts/observation_and_state/callbacks.md)を参照してください。

## 関連ページ

観測フィールドは[OptimizationState](../concepts/observation_and_state/optimization_state.md)、戦略の提案は[sl.strategy.OptimizationStrategy](../concepts/execution_and_evaluation/strategies.md)、拡張手順は[フレームワーク拡張](extensions.md)を参照してください。
公開型のimport経路は[APIリファレンス](../api/index.md)で確認します。

## 参照

- {py:class}`saealib.Runtime`
- {py:class}`saealib.Optimizer`
- {py:class}`saealib.SetParameter`
- {py:class}`saealib.ReplaceComponent`
- {py:class}`sl.controller.Controller`
- {py:class}`saealib.transition.Transition`
