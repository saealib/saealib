---
primary_layer: layer2
related_layers: [layer3]
page_type: concept
---

# Termination

`Optimizer`は、交換可能なトップレベルコンポーネントである`Termination`に、最適化をいつ停止するかの判断を委譲します。`Optimizer.set_termination(termination)`で渡します。Stage互換経路（同期パイプライン）では、各世代の終了時に`is_terminated(state) -> bool`が呼び出されます。

## Terminationの役割

`Termination(*conditions)`は1つ以上の条件を受け取り、そのいずれか1つでも真になった時点で終了します（OR結合）。 コンストラクタに複数条件を渡す書き方は、後述する`any_of`と同じ意味になります。

```python
from saealib import Termination, max_fe, max_gen

termination = Termination(max_fe(2000), max_gen(100))
```

クラスメソッドも用意されています。

| クラスメソッド | 意味 |
|---|---|
| `Termination.any_of(*conditions)` | いずれか1つで終了（`Termination(*conditions)`と同義） |
| `Termination.all_of(*conditions)` | 全て満たすまで終了しない |
| `Termination.not_(condition)` | 条件を満たさない間だけ終了しない |

`Termination`と各条件はいずれもコンポーネントです。 条件は役割メソッド`is_terminated(state)`で現在の`OptimizationState`を読み、runが呼ぶのはこのメソッドです。 `condition(ctx)`という呼び出し形は同じstateをそのまま渡す通常の入口として残っています。 `Termination.conditions`は渡された順に子を保持し、runは左から順に評価して、最初に成り立った条件で停止します。 読み取り専用の`condition`プロパティは、条件が1つならその子を、複数なら読み出しのたびに組み立てる左結合のORビューを返します。 値と型は変わりませんが、複数条件では読み出すたびに別のビューになります。 コンストラクタに複数条件を渡す場合も`condition`を読む場合も、子のあいだの素のORを使うため、`__or__`を上書きした条件のサブクラスではその`__or__`メソッドは呼ばれません（サブクラスの条件自体は評価されます）。その上書きを効かせたいときは`Termination(a | b)`と書きます。

## 組み込み終了条件

`Termination`に渡す各条件は、`TerminationCondition`を基底とするコンポーネントです。 組み込みのファクトリ関数はいずれもそのコンポーネントを返します。

| 関数 | 終了条件 |
|---|---|
| `max_fe(value)` | 評価回数が`value`に到達（`ctx.fe >= value`） |
| `max_gen(value)` | 世代数が`value`に到達（`ctx.gen >= value`） |
| `max_steps(value)` | 完了したフロー実行数が`value`に到達（`ctx.step >= value`） |
| `f_target(value)` | アーカイブの最良目的値が`value`に到達。単目的向けで、`ctx.direction`から最小化/最大化を自動判定する。アーカイブが空の間は終了しない |
| `stalled(window, tol=1e-8)` | `window`世代連続で改善が`tol`を超えなければ終了 |

`stalled`は唯一の状態付きの組み込み条件であり、これまでの最良スコアと、それを観測した世代を自身の属性に保持します。 1回の`run`につき1つのインスタンスを使う想定であり、複数の`run`で使い回すと前回の状態が残ってしまいます。 履歴は内部の状態であってruntime parameterではないため、parameterの書き込みで公開もリセットもされません。`window`や`tol`を変更した後の判断は、すでに持っている履歴を使います。

## 実行中のしきい値の変更

`max_fe`、`max_gen`、`max_steps`、`f_target`の`value`と、`stalled`の`window`/`tol`はruntime parameterです。 controllerやoptimizerが確定点で変更でき、変更はrunが次に参照するobservationから適用されます。 これは0.2のdriverが持つ位置と名前による`SetParameter`であり、条件をrunのコンポーネント木に配置して位置で指定します。0.1のruntimeが持つslot/path方式の`SetParameter`は終了条件を対象にしていません。

```python
from saealib.execution.commit import SetParameter

# Termination(max_fe(100) | stalled(10)) placed on the root optimizer
SetParameter("termination.conditions[0].left", "value", 200)
SetParameter("termination.conditions[0].right", "window", 20)
```

構築時のconfigurationと条件のregistry specは変更に追随します。 それ以外の名前への書き込みは拒否され、値も履歴も変わりません。 ルート自身の`termination`の更新は従来どおりで、プレーンな関数を別のプレーンな関数に差し替えられ、木に配置した条件コンポーネント全体はその経路では差し替えられません。

## Terminationの拡張

`TerminationCondition`は抽象基底クラスではなく、任意のcallableを受け取って`|`(OR)/`&`(AND)/`~`(NOT)という演算子オーバーロードを提供する合成用のラッパーです。 `OptimizationState -> bool`を返すプレーンな関数はどこでも自動的に`TerminationCondition`へ変換されるため、独自の終了条件を追加するのに基底クラスを継承する必要はありません。

```python
from saealib import Termination, max_fe


def my_condition(ctx):
    f = ctx.archive.get("f")
    return f is not None and len(f) > 0 and f.min() < 1e-6


termination = Termination(max_fe(2000), my_condition)
```

名前や説明文を明示的に持たせたい場合や、構築時のconfigurationを出力する場合（後述の「コピー、registry spec、チェックポイント」を参照）は、`TerminationCondition(func, name=..., doc=...)`で明示的にラップします。

`TerminationCondition`のサブクラスが独自の`is_terminated(self, state)`を定義すると、そのメソッドが判定を引き継ぎ、ラップしたcallableは使われません。条件は役割メソッド`is_terminated`で評価され、サブクラスのメソッドがそれに一致するためです。callableに判定させたい場合は、そのメソッドの名前を変えるか、`TerminationCondition(func)`で関数を直接ラップします。

`TerminationCondition`と`Termination`はコンポーネントなので、他のコンポーネントと同じく`rng`、`problem`、`pending`を予約します。サブクラスが独自に持つ値は別の名前で保持します。

複数の条件は演算子で宣言的に組み合わせられます。 演算子の結果も、書いた順にoperandを子として保持するコンポーネントです。 平坦化は行わず、2か所で共有されたoperandを複製することもありません。

```python
from saealib import max_fe, max_gen, stalled

both = max_fe(2000) & max_gen(100)  # continues until both are met
either = max_gen(100) | max_fe(2000)  # stops on whichever comes first
not_stalled = ~stalled(20)  # while not stalled
```

ORは左が偽のときに右のoperandを評価し、ANDは左が真のときに評価します。そのため2か所で共有されたoperand（たとえば`condition | condition`）は、まず左の位置で評価され、右の位置にはORなら左が偽のとき、ANDなら左が真のときに届きます。 そのような木は、1つのコンポーネントが2か所を占めることになるため、0.2のコンポーネントruntimeが構築時に拒否し、registry specも拒否されます。どちらの規則も、未束縛の条件に対する素の`condition(state)`呼び出しには掛からず、そこでは短絡だけが起きます。

## コピー、registry spec、チェックポイント

条件はコンポーネントの通常の規則に従います。

- deepcopyは子と`stalled`の履歴を複製します。`Termination`の浅いコピーは子を共有します。
- `max_fe`、`max_gen`、`max_steps`、`f_target`、`stalled`はregistry spec（`to_spec`/`build`）として書けます。しきい値のspecは変更に追随します。
- これらの条件の組み合わせもregistry specとして書けます。operandを共有する組み合わせと、プレーンな関数やlambdaから作った条件は、忠実に再構築できないspecとしてregistryが拒否するため書けません。
- 組み込みの条件は`f_target`と`stalled`を含めてpickleでき、組み合わせもpickleできます。pickleした`stalled`は履歴を保ち、次に同じ判断を返します。
- プレーンな関数から作った`Termination`はコンストラクタの中でラッパーを作るため、その形だけはコンポーネントのconfiguration出力（`Configuration.to_spec`）で表せません。configurationの出力が必要な場合は`Termination(TerminationCondition(func))`のようにラッパーを自分で作ります。
- NPZチェックポイントは条件の履歴を保存しません。新しいoptimizerで再開した`stalled`は履歴なしで始まります。

```{note}
`TerminationCondition` のコンストラクタの `spec` 引数は、[Registry](../extension_guidelines.md) がラップしたcallableをプリセットへシリアライズするときに使う内部フィールドであり、通常のユーザーコードで意識する必要はありません。
```

## 関連コンポーネント

- [OptimizationState](../observation_and_state/optimization_state.md)：各終了条件が受け取るstate
- [拡張ガイドライン](../extension_guidelines.md)：`Registry`による設定駆動の構築

## 参照

- {py:class}`saealib.Termination`
- {py:class}`saealib.TerminationCondition`
- {py:func}`saealib.max_fe`
- {py:func}`saealib.max_gen`
- {py:func}`saealib.f_target`
- {py:func}`saealib.stalled`
- {py:func}`saealib.max_steps`
