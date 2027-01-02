---
primary_layer: layer2
related_layers: [layer3]
page_type: concept
---

# Termination

`Optimizer`は、交換可能なトップレベルコンポーネントである`sl.termination.Termination`に、最適化をいつ停止するかの判断を委譲します。
`Optimizer(problem, termination=...)`または`minimize(..., termination=...)`で渡します。
プレーンなcallableはスロットに入るときに`sl.termination.Termination`でラップされます。Runtimeは実行がまだ{term}`提案 <propose>`できる間、{term}`公開 <publication>`された各{term}`観測 <observation>`で条件を評価します。

## Terminationの役割

`sl.termination.Termination(*conditions)`は1つ以上の条件を受け取り、そのいずれか1つでも真になった時点で終了します（OR結合）。
コンストラクタに複数条件を渡す書き方は、後述する`any_of`と同じ意味になります。

```python
import saealib as sl

termination = sl.termination.Termination(sl.max_fe(2000), sl.max_gen(100))
```

クラスメソッドも用意されています。

| クラスメソッド | 意味 |
|---|---|
| `sl.termination.Termination.any_of(*conditions)` | いずれか1つで終了（`sl.termination.Termination(*conditions)`と同義） |
| `sl.termination.Termination.all_of(*conditions)` | 全て満たすまで終了しない |
| `sl.termination.Termination.not_(condition)` | 条件を満たさない間だけ終了しない |

`sl.termination.Termination`と各条件はいずれもコンポーネントです。
条件は役割メソッド`is_terminated(state)`で現在の`OptimizationState`を読み、runが呼ぶのはこのメソッドです。`condition(ctx)`という呼び出し形は同じstateをそのまま渡す通常の入口として残っています。
`sl.termination.Termination.conditions`は渡された順に子を保持し、runは左から順に評価して、最初に成り立った条件で停止します。
読み取り専用の`condition`プロパティは、条件が1つならその子を、複数なら読み出しのたびに組み立てる左結合のORビューを返します。値と型は変わりませんが、複数条件では読み出すたびに別のビューになります。

## 組み込み終了条件

`sl.termination.Termination`に渡す各条件は、`sl.termination.TerminationCondition`を基底とするコンポーネントです。組み込みのファクトリ関数はいずれもそのコンポーネントを返します。

| 関数 | 終了条件 |
|---|---|
| `max_fe(value)` | 評価回数が`value`に到達（`state.fe >= value`）。ステップの合間に確認する緩い上限 |
| `max_gen(value)` | 世代数が`value`に到達（`state.gen >= value`） |
| `max_steps(value)` | 完了したステップ数が`value`に到達（`state.step >= value`） |
| `f_target(value)` | アーカイブの最良の実行可能解の目的値が`value`に到達。単目的向けで、`state.direction`から最小化/最大化を扱う。アーカイブが空の間、または実行可能な行がない間は終了しない |
| `stalled(window, tol=1e-8)` | 最良の実行可能解のスコアが`window`世代連続で`tol`を超えて改善しなければ終了 |

`stalled`は唯一の状態付きの組み込み条件であり、これまでの最良の実行可能スコアと、それを観測した世代を自身の属性に保持します。
最初の実行可能な行が現れるまではfalseを返し、最良スコアもストール世代も記録しません。実行不可能な行は履歴を改善せず、進めもしません。
1回の実行につき1つのインスタンスを使う想定であり、複数の実行で使い回すと前回の状態が残ってしまいます。
履歴は内部の状態であってruntime parameterではないため、parameterの書き込みで公開もリセットもされません。`window`や`tol`を変更した後の判断は、すでに持っている履歴を使います。

制約付きでは、`f_target`と`stalled`はいずれも最初の実行可能な行が現れるまでfalseを返し、`stalled`はそれまで履歴を記録しません。
実行がまだ実行可能性に到達していない間、これらの条件だけでは停止しないため、`max_fe(...) | f_target(...)`や`max_fe(...) | stalled(...)`のように上限と組み合わせてください。
`&`や`sl.termination.Termination.all_of`で組み合わせても上限にはなりません。
これらの条件が使う実行可能性は、探索時の`eps_cv`緩和や独自の`violation_aggregator`ではなく、制約の定義（各制約のしきい値または許容幅）で決まります。

`max_fe`はステップの合間に確認する緩い上限です。始まったステップは最後まで実行されるため`max_fe`を超えることがあり、初期候補が`max_fe`より多い場合もすべての初期候補を評価します。`Problem.hard_max_fe`は決して超えません。残りのハード予算を超える評価は実行しません。

最外側の最適化が評価を計上しないコミット済みステップを100回連続で経過し、run全体（内側の最適化を含むすべての問題）の評価回数が変わらず、実行中の評価もないとき、runは戦略名と回数を示す`RuntimeWarning`を1回出します。runはそのまま続くため、ステップが何も評価しないrunは`max_fe`だけでは終わらず、`max_steps(...)`または`max_gen(...)`で上限を決める必要があります。

## コンポーネントが読む評価上限

コンポーネントは実行中または`standalone`ブロックの中で`self.progress.max_fe`と`self.progress.ratio`を読みます。`max_fe`は、終了条件が決める数と、その最適化の問題およびその`source`の連鎖にあるすべての問題の`hard_max_fe`のうち最小のものです。終了条件では`max_fe(...)`がその値を与え、複数の`sl.termination.Termination.conditions`と`|`は既知の最小値を、`&`は両辺が既知のときだけ大きい方を与えます。`~`、独自の条件、それ以外の組み込み条件、および`is_terminated`を上書きした派生（条件・`sl.termination.Termination`のどちらも）は不明で、`max_fe`は`Optimizer`の派生が`should_stop`を上書きしても終了条件から決まります。

`ratio`は`min(1, fe / max_fe)`で、`max_fe`が`0`のときは`1`です。上限が不明なときにどちらかのプロパティを読むと、`unknown_max_fe`コードの`ConfigurationError`になります。これらを読むコンポーネントには`reads = ("progress.max_fe",)`を宣言します（計算する宣言にはプロパティも使えます）。そうすると、`create_runtime()`、コンポーネントや終了条件の置き換えまたは上限を不明にするパラメータ変更の{term}`確定点 <commit point>`、および問題が呼び出し前に決まっていない`solve()`/`branch()`の雛形をコピーする呼び出しで拒否されます。ドット付きの名前のtupleでもプロパティでもない宣言はクラス定義時に`unknown_declared_value`になり、プロパティが返す無効な値は実行前に拒否されます。各島は自分の終了条件と問題の連鎖を読みます。`source`の問題の予算を共有する島はそれぞれratioが1に届かないため、島ごとに独自の`max_fe`を付けてください。

```python
import numpy as np
import saealib as sl


class Halfway(sl.termination.TerminationCondition):
    reads = ("progress.max_fe",)

    def __init__(self) -> None:
        pass

    def is_terminated(self, state):
        return self.progress.ratio >= 0.5


optimizer = sl.Optimizer(
    sl.Problem(
        lambda x: float(np.sum(np.asarray(x) ** 2)),
        dim=2,
        n_obj=1,
        direction=[-1.0],
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
    ),
    strategy=sl.strategy.Direct(
        algorithm=sl.algorithm.GA(
            sl.crossover.SBX(prob=0.9, eta=15),
            sl.mutation.Polynomial(eta=20),
            sl.parent_selection.Tournament(2),
            sl.survivor_selection.Truncation(),
        )
    ),
    initializer=sl.initializer.Random(4, 4),
    termination=sl.termination.Termination(sl.max_fe(40), Halfway()),
)
with optimizer.create_runtime(seed=0) as runtime:
    runtime.run()
```

## 実行中のしきい値の変更

`max_fe`、`max_gen`、`max_steps`、`f_target`の`value`と、`stalled`の`window`/`tol`はruntime parameterです。コントローラーや`runtime.request`が確定点で変更でき、変更はrunが次に参照する観測から適用されます。回数は整数または整数値の浮動小数を受け付けて整数として保存します。`max_fe`、`max_gen`、`max_steps`は0以上、`stalled`は1以上の`window`と0以上の有限の`tol`を要求し、`f_target`はNaNを拒否します。複数パラメータの変更は、どれも代入する前にすべてを検証します。無効な構築値やパラメータ書き込みは、パラメータ名、値、許容範囲を示す`ValidationError`になります。

```python
import saealib as sl

# Termination(max_fe(100) | stalled(10)) placed on the root optimizer
sl.SetParameter("termination.conditions[0].left", "value", 200)
sl.SetParameter("termination.conditions[0].right", "window", 20)
```

コマンドは`runtime.request(...)`で予約するか、`sl.controller.Controller.decide()`メソッドから返します。構築時のconfigurationと条件のregistry specは変更に追随します。それ以外の名前への書き込みは拒否され、値も履歴も変わりません。
ルートのterminationを置き換えるには、`ReplaceComponent("termination", sl.termination.Termination(...))`または`runtime.optimizer.pending.termination = sl.termination.Termination(...)`を使います。

## Terminationの拡張

`sl.termination.TerminationCondition`は抽象基底クラスではなく、任意のcallableを受け取って`|`(OR)/`&`(AND)/`~`(NOT)という演算子オーバーロードを提供する合成用のラッパーです。
`OptimizationState -> bool`を返すプレーンな関数はどこでも自動的に`sl.termination.TerminationCondition`へ変換されるため、独自の終了条件を追加するのに基底クラスを継承する必要はありません。

```python
import saealib as sl


def my_condition(ctx):
    f = ctx.archive.get("f")
    return f is not None and len(f) > 0 and f.min() < 1e-6


termination = sl.termination.Termination(sl.max_fe(2000), my_condition)
```

この例は実行不可能な行を含む全アーカイブ行の目的値を読んでいます。問題に制約があるとき、`f.min()`は最良の実行可能解の目的値ではありません。独自の条件を書くときは、制約の定義（または`ctx.problem.constraints`）から実行可能性を判定してください。
名前や説明文を明示的に持たせたい場合や、構築時のconfigurationを出力する場合は、`sl.termination.TerminationCondition(func, name=..., doc=...)`で明示的にラップします。
`sl.termination.TerminationCondition`のサブクラスが独自の`is_terminated(self, state)`を定義すると、そのメソッドが判定を引き継ぎ、ラップしたcallableは使われません。callableに判定させたい場合は、そのメソッドの名前を変えるか、`sl.termination.TerminationCondition(func)`で関数を直接ラップします。
`sl.termination.TerminationCondition`と`sl.termination.Termination`はコンポーネントなので、他のコンポーネントと同じく`rng`、`problem`、`pending`を予約します。サブクラスが独自に持つ値は別の名前で保持します。

複数の条件は演算子で宣言的に組み合わせられます。
演算子の結果も、書いた順にoperandを子として保持するコンポーネントです。平坦化は行わず、2か所で共有されたoperandを複製することもありません。

```python
import saealib as sl

both = sl.max_fe(2000) & sl.max_gen(100)  # continues until both are met
either = sl.max_gen(100) | sl.max_fe(2000)  # stops on whichever comes first
not_stalled = ~sl.stalled(20)  # while not stalled
```

ORは左が偽のときに右のoperandを評価し、ANDは左が真のときに評価します。そのため2か所で共有されたoperand（たとえば`condition | condition`）は、まず左の位置で評価され、右の位置にはORなら左が偽のとき、ANDなら左が真のときに届きます。
コンポーネントツリーは1つのコンポーネントが2か所を占めることになるため、そのような木を構築時に拒否し、registry specも拒否します。

## コピー、registry spec、pickle

条件はコンポーネントの通常の規則に従います。

- deepcopyは子と`stalled`の履歴を複製します。`sl.termination.Termination`の浅いコピーは子を共有します。
- `max_fe`、`max_gen`、`max_steps`、`f_target`、`stalled`はregistry spec（`to_spec`/`build`）として書けます。しきい値のspecは変更に追随します。
- これらの条件の組み合わせもregistry specとして書けます。operandを共有する組み合わせと、プレーンな関数やlambdaから作った条件は、忠実に再構築できないspecとしてregistryが拒否するため書けません。
- 組み込みの条件は`f_target`と`stalled`を含めてpickleでき、組み合わせもpickleできます。pickleした`stalled`は履歴を保ち、次に同じ判断を返します。
- プレーンな関数から作った`sl.termination.Termination`はコンストラクタの中でラッパーを作るため、その形だけはコンポーネントのconfiguration出力（`Configuration.to_spec`）で表せません。configurationの出力が必要な場合は`sl.termination.Termination(sl.termination.TerminationCondition(func))`のようにラッパーを自分で作ります。

```{note}
`sl.termination.TerminationCondition`のコンストラクタの`spec`引数は、[Registry](../extension_guidelines.md)がラップしたcallableをプリセットへシリアライズするときに使う内部フィールドであり、通常のユーザーコードで意識する必要はありません。
```

## 関連コンポーネント

- [OptimizationState](../observation_and_state/optimization_state.md)：各終了条件が受け取るstate
- [拡張ガイドライン](../extension_guidelines.md)：`Registry`による設定に基づく構築

## 参照

- {py:class}`sl.termination.Termination`
- {py:class}`sl.termination.TerminationCondition`
- {py:func}`saealib.max_fe`
- {py:func}`saealib.max_gen`
- {py:func}`saealib.f_target`
- {py:func}`saealib.stalled`
- {py:func}`saealib.max_steps`
