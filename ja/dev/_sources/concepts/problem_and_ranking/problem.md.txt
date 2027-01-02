---
primary_layer: layer1
related_layers: [layer2, layer3]
page_type: concept
---

# Problem

`Problem`は、目的関数、目的方向、制約、SearchSpaceを一つにまとめます。`Optimizer`と各コンポーネントは、この`Problem`を使って同じ最適化対象を参照します。

ベクトル{term}`表現 <representation>`では、`lb`、`ub`、または`variables`から`VectorSpace`が作られます。非ベクトル表現では、`space`に`SearchSpace`を渡します。`SearchSpace`と{term}`Genome <genome>`の設計は[SearchSpace](search_space.md)で説明します。

## Problemの役割

`Problem` のコンストラクタは次の引数を受け取ります。

```python
Problem(
    func, dim, n_obj, direction, lb=None, ub=None,
    constraints=None, *,
    variables=None, space=None, evaluation_adapter=None,
)
```

**`func`**：評価器が使う目的関数です。ベクトル問題では通常、設計変数の配列を受け取り、非ベクトル問題では評価アダプターが生成したペイロードを受け取ることがあります。整数変数だけの問題では`func`と制約関数に整数配列を渡し、連続・連続と整数・カテゴリを含む問題では浮動小数点配列を渡します（連続と整数の混在で整数が必要な値には`int(x[i])`を使ってください）。整数変数だけの問題では、`Problem.evaluate`/`Problem.evaluate_constraints`に直接渡す設計値、`f`を持つ初期行、保存済みの行が整数値か確認して丸めずに変換します（小数は拒否します）。`ask()`が返した候補と`f`を持たない初期行は、評価の前に整数へ丸めます。`EvaluationAdapter`の出力は変換も丸めもせずそのまま`func`と制約関数へ渡します。**`dim`**：設計変数の次元数です。`space`が`dim`を提供する場合は省略できます。**`n_obj`**：目的関数の数です。

**`direction`**：目的ごとの最適化方向を示す`(n_obj,)`形状の配列です。各要素は`+1`（最大化）または`-1`（最小化）でなければなりません。それ以外の値を渡すと構築時に例外が発生します。

**`lb`**/**`ub`**：ベクトル設計空間の下限と上限です。`variables`も`space`も表現を提供しない場合に必要です。`variables`が指定されると、境界は各変数の範囲から導出されます。組み込みのベクトル用Initializer（`sl.initializer.LHS`、`sl.initializer.Random`、`sl.initializer.Sobol`）は境界の間をサンプリングするため、有限の境界が必要です。有限でない下限または上限を持つ変数があると最初の評価前に`ValidationError`を送出します。`sl.initializer.Genome`が有限の境界を必要とするのは、空間の`sample()`が境界の間を引く場合だけです。有限の境界を与えるか、境界の間をサンプリングしない独自のInitializerを使ってください。

**`constraints`**：制約（`InequalityConstraint`と`EqualityConstraint`）のリストです。定義方法は[制約付き最適化](../../tutorials/constraints.md)で説明します。`Problem`は制約を評価し、制約定義から実行可能性を決めます。違反の集約や順位付けは行いません。

**`variables`**：各設計変数の型を`Variable`のリストで指定します。連続変数だけの問題では省略でき、その場合は各次元が`ContinuousVariable`として扱われます。整数変数とカテゴリ変数を混在させる場合、ここに`IntegerVariable`/`CategoricalVariable`を含めると、[sl.crossover.Crossover](../search_algorithms/crossover.md)/[sl.mutation.Mutation](../search_algorithms/mutation.md)が変数型ごとに異なる演算子を自動的に割り当てます。

**`space`**：Genomeの表現と、サンプリング、検証、比較、距離計算などのサービスを提供する `SearchSpace` です。 `space` を渡し、`variables`、`lb`、`ub` を省略した場合は、`dim` をSearchSpaceから取得します。 非ベクトルのSearchSpaceでは、`lb` と `ub` が存在しない場合があります。

**`evaluation_adapter`**：`GenomeBatch`を目的関数が受け取れる入力へ変換する`EvaluationAdapter`です。表現と目的関数の入力形式が一致しない場合は、`Problem`に明示的に設定します。

```{note}
旧バージョンのチュートリアルには`weight=`という引数を使う例がありますが、現行の`Problem`にこの引数は存在しません。`weight=`を渡すと`ValidationError`になります。
```

`comparator`、`handler`、`cv_aggregator`、`eps_cv`、`eps_obj`引数は0.2.0で削除されました。コンストラクターのキーワードとして渡すと、置き換え先と渡す呼び出しを示す`ValidationError`になります。`Problem`インスタンスの`comparator`、`handler`、`eps_cv`、`eps_obj`へ代入した場合も同じエラーになります。

| 削除した引数 | 置き換え先 |
|---|---|
| `comparator=` | `Optimizer(problem, comparator=...)`、または`minimize(..., comparator=...)` / `maximize(..., comparator=...)` |
| `handler=` | `Optimizer(problem, repair=..., violation_aggregator=..., comparator=...)`。移動する緩和には`sl.controller.EpsilonSchedule`を`Runtime.add_controller()`で登録する |
| `cv_aggregator=` | `Optimizer(problem, violation_aggregator=...)` |
| `eps_cv=` | `Optimizer(problem, comparator=...)`に渡す比較器の規則の`sl.comparator.constraint_rule.FeasibilityFirst(eps_cv=...)`、または`sl.controller.EpsilonSchedule`を`Runtime.add_controller()`で登録する |
| `eps_obj=` | `Optimizer(problem, comparator=...)`に渡す比較器の`eps_obj=...` |

## 生の評価と実行可能性

`Problem`は生の値だけを保持して評価します。

- `Problem.evaluate(x)`は生の目的関数値`f(x)`を返します。
- `Problem.evaluate_constraints(x)`は生の制約値`g(x)`を返します。
- `Problem.evaluate_batch(x)`はバッチ評価に対応している場合に`(f, g)`を返し、そうでなければ`None`を返します。

評価器はこれらの生の`f`と`g`配列を`EvaluationResult`に入れて返します。`cv`は実行側が保存済みの`g`から最適化の[違反集約](constraints.md)を使って導出します。`EvaluationResult`に`cv`フィールドはありません。

`constraints`は`violation_from_value`を通じて実行可能性を決めます。不等式は`g(x) <= threshold`、等式は`|h(x)| <= tolerance`で、既定はそれぞれ`0`と`1e-4`です。
この判定は`cv`の集約方法から独立しており、`Result`、履歴の`best_f`と`feasible_ratio`、学習データのラベル、Paretoアーカイブがすべて適用します。

`repair`は1つの解を有効な変数領域へ射影します。`space=`だけで作った問題では、`Problem.repair(x)`は空間が境界を持つ場合にその境界へ切り詰め、持たない場合は表現を変えずに返します。候補の修復部品と実行側の最終的な切り詰め・丸めは`Optimizer(repair=...)`で設定します。

## Optimizerが持つもの

以前`Problem`にあった3つの設定は`Optimizer`が持ちます。

- **`comparator=`**：解を順位付ける[sl.comparator.Comparator](comparators.md)。子の`constraint_rule`が段と比較値を決めます。
- **`violation_aggregator=`**：制約ごとの違反量から`cv`を作る関数または[sl.problem.ViolationAggregator](constraints.md)。
- **`repair=`**：各候補に適用する修復部品1つ、または部品の並び。すべての部品の後に境界への切り詰めと丸めが入ります。

3つとも`Optimizer`、`minimize`、`maximize`が受け取り、presetに保存でき、実行時の{term}`位置 <position>`（`comparator`、`violation_aggregator`、`repair`、または`repair[0]`、`islands[0].repair`など）から`SetParameter`と`ReplaceComponent`で変更できます。

`direction`は、符号だけを表すsaealib全体で統一された`±1`配列です。
`sl.comparator.Decomposition`が受け取る`weights`は、複数の目的をスカラー値へ集約する非負の重みであり、方向とは独立しています。
`sl.comparator.WeightedSum`と、`weights`を取る獲得関数も同様に、`weights`を負でない重要度として読みます。独自の方向を保持するcomparatorや獲得関数はありません（[sl.comparator.Comparator](comparators.md)を参照）。

`sl.comparator.Decomposition`では`weights`が集約時の配分を表します。
比較器が使う目的関数値のスケールを調整したい場合は、`func`の内部でスケーリングします。サロゲートと獲得関数では、[部品ごとに変換](../surrogate_modeling/transforms.md)できます。
`direction`は符号を、`sl.comparator.Decomposition`の`weights`は集約配分を表します。

## 読み取り専用のProblemビュー

実行は、コンポーネントの`problem`および{term}`観測 <observation>`の`problem`として`ProblemView`を公開します。
ラップした`Problem`の属性と通常のメソッドをライブに読み取り、`direction`と`n_obj`を固定し、配列を読み取り専用にします。
目的評価の直接入口は拒否されます。`evaluate`、`evaluate_batch`、`func`へのアクセスは`AttributeError`を送出し、アクティブなコンポーネントの{term}`ロール <role>`から既定の評価器で呼ぶ計上の経路`self.solve(template, key=..., problem=...)`を案内します。`problem=self.problem`を渡すと子はこの問題の評価件数を共有するため、子には独自の`max_fe`ではなく`max_gen`などの条件を与えてください。子に独自の`max_fe`予算を与えるには`problem=self.problem.derive()`を渡します。
`constraints`は読み取り専用参照のタプルです。
各参照は代入と削除を拒否しつつ、通常の公開メソッドとメンバー（値、違反量、勾配、独自の制約メンバー）および`isinstance`判定用のラップした制約クラスを公開します。これには独自の違反集約とpymooアダプターでの`EqualityConstraint`の判別も含まれます。参照のコピーとディープコピーは参照自身を返すため、参照を属性に保持するコンポーネントも`branch()`でコピーできます。`__call__`のような特殊メソッド、2度の読み取り同士の等価判定、pickle化には対応しません。
`evaluate_constraints`、`space`、`source`、`derive`は従来どおり動作し、`source`と派生問題は通常の`Problem`値です。

保護しないもの：利用者が保持する`Problem`、`source`と派生問題、ユーザーメソッド内の間接評価、および`space`のようなその他の属性は、ビューを通じてライブオブジェクトとして読まれます。
実行に計上する必要のある評価は、実行の評価器または上記の計上される`solve`経路を通してください。

## 不変条件

`direction` は目的ごとに `+1` または `-1` でなければならず、`dim`、変数、探索空間の表現は互いに整合していなければなりません。これらが一致しないと、構築時の検証や評価時の候補処理が失敗します。

## Problemの拡張

### 独自Variableの実装方法

`Variable`(ABC)は、`lb`/`ub`という2つのプロパティと`repair(x)`というメソッドだけを要求します。 組み込みの`ContinuousVariable`/`IntegerVariable`/`CategoricalVariable`は、いずれも自分の定義域へ値を射影するだけの薄い実装であり、これ以外の変数型（周期変数、対数スケール変数など）が必要な場合は`Variable`を直接継承すればよいです。

次の例は、値を切り詰めるのではなく境界で折り返す変数です。 角度のように、上限を超えた値が下限側から連続しているとみなしたい設計変数に使えます。

```python
import saealib as sl
import numpy as np


class PeriodicVariable(sl.Variable):
    def __init__(self, lb: float, ub: float):
        self._lb = float(lb)
        self._ub = float(ub)

    @property
    def lb(self) -> float:
        return self._lb

    @property
    def ub(self) -> float:
        return self._ub

    def repair(self, x):
        span = self._ub - self._lb
        return self._lb + np.mod(np.asarray(x, dtype=float) - self._lb, span)
```

`ContinuousVariable.repair()`が`np.clip`で範囲外の値を境界に留めるのに対し、この実装は`np.mod`で範囲外の値を反対側の境界から巻き戻します。 `Variable`が表す値は、`Population`配列上で扱われる「エンコード済みfloat空間」上の値である点に注意してください。 `CategoricalVariable`のようにカテゴリ値と内部インデックスの対応が必要な変数型では、`repair()`はインデックス空間上で完結させ、実際のカテゴリ値への変換は別のメソッドで行います。

## 外部ライブラリアダプタ

`PymooProblem(pymoo_problem, *, eq_tolerance=1e-4, **problem_kwargs)`は、構築済みの[pymoo](https://pymoo.org/)問題インスタンス（組み込みベンチマークや既存の研究コード）を`Problem`としてラップし、`source`や`hard_max_fe`のような`problem_kwargs`を`Problem.__init__`へそのまま渡します。`eq_tolerance`の既定は等式の許容幅`1e-4`です。
pymooの問題は常に最小化なので`direction`は常に全て`-1`になり、pymooの不等式制約（`G`）は`InequalityConstraint`へ、等式制約（`H`）は`EqualityConstraint`へ、いずれも符号を変えずにそのままマッピングされます。

pymooの問題はバッチ評価（`_evaluate(X, out)`）を前提としており、`PymooProblem.evaluate_batch`はラップした問題自身の`evaluate(X, return_as_dictionary=True)`をバッチ全体に対して1回だけ呼び出すことで、これを直接活用します。 `sl.evaluator.Serial`は利用可能な場合これを自動的に使用します。 一方、`sl.evaluator.Serial`を介さず`Problem.evaluate`/`evaluate_constraints`を直接呼んで個体単位で評価する呼び出し元に対しては、`x`をキーとする1スロットのキャッシュにより、候補ごとにpymoo呼び出しは正確に1回で済みます。`evaluate_constraints()`と`evaluate()`は同じ`x`に対して連続して呼ばれるため、キャッシュがなければ制約の数だけpymoo呼び出しが発生し、さらに目的関数の分も加わってしまいます。

`pymoo` extraのインストールについては[インストール](../../getting_started/installation.md)を参照してください。

## 関連コンポーネント

- [sl.comparator.Comparator](comparators.md)：`Optimizer`の`comparator`引数で解の比較方法を差し替える
- [制約と違反の集約](constraints.md)：実行可能性、`violation_aggregator`、`sl.repair.Repair`、制約規則
- [sl.crossover.Crossover](../search_algorithms/crossover.md) / [sl.mutation.Mutation](../search_algorithms/mutation.md)：`variables`で定義した変数型ごとに適用される演算子
- [制約付き最適化](../../tutorials/constraints.md)：制約の定義方法と修復・違反集約の設定

## 参照

- {py:class}`saealib.Problem`
- {py:class}`saealib.PymooProblem`
- {py:class}`saealib.Variable`
- {py:class}`saealib.ContinuousVariable`
- {py:class}`saealib.IntegerVariable`
- {py:class}`saealib.CategoricalVariable`
