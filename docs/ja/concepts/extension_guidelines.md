---
primary_layer: cross
related_layers: [layer3, layer4]
page_type: guide
---

# 拡張ガイドライン

このページは、既存コンポーネントの軽量な差し替え、独自コンポーネント、実行時コントローラー、コールバックを扱います。
拡張は、既存コンポーネントの差し替え、コンポーネント{term}`ロール <role>`の実装、フレームワークの拡張に分かれます。

- 既存ロールのコンポーネントを追加する場合は[既存の契約に独自コンポーネントを追加する](../tutorials/custom_components.md)を参照してください。
- コントローラーや置換時の遷移を追加する場合は[フレームワークを拡張する](../framework/extensions.md)を参照してください。

import経路の規則は[標準インポート](../api/imports.md)にまとめています。

## 拡張点を選ぶ

変更したい振る舞いを所有する最も浅い境界を選びます。
新しいロールやランタイムの振る舞いが必要な場合だけフレームワークへ進みます。既存のロールで表せる差し替えはチュートリアルの手順で実装します。

| 変えたいこと | 主な境界 | 概念 | APIリファレンス |
|---|---|---|---|
| 候補生成や個体更新を変える | `sl.algorithm.Algorithm` | [sl.algorithm.Algorithm](search_algorithms/algorithm.md) | [Algorithms](../api/algorithms.md) |
| 交叉、変異、選択を変える | 演算子 | [sl.crossover.Crossover](search_algorithms/crossover.md)、[sl.mutation.Mutation](search_algorithms/mutation.md) | [Operators](../api/operators.md) |
| 予測モデルや学習データを変える | `sl.surrogate.Surrogate`、`sl.surrogate.manager.SurrogateManager` | [sl.surrogate.Surrogate](surrogate_modeling/surrogate.md) | [Surrogate models](../api/surrogate.md) |
| 候補選択や評価順序を変える | `sl.strategy.OptimizationStrategy`、`sl.evaluation_planner.EvaluationPlanner` | [Strategy](execution_and_evaluation/strategies.md) | [Strategies](../api/strategies.md) |
| 外部ライブラリを接続する | 明示的なAdapterまたはEvaluator | [Evaluation](execution_and_evaluation/evaluation.md) | [Evaluation](../api/evaluation.md) |
| 候補{term}`表現 <representation>`や変数制約を追加する | `SearchSpace` | [SearchSpace](problem_and_ranking/search_space.md) | [Space](../api/space.md) |
| 実行時の判断規則を追加する | `sl.controller.Controller` | [Runtime](../framework/runtime.md) | [Execution reference](../api/execution.md) |
| 置換時に列書き込みや評価を足す | `Transition` | [Runtime](../framework/runtime.md) | [Execution reference](../api/execution.md) |

コンポーネント基底クラスとロール定義は`saealib.component`、ランタイムコマンドとハンドルは`saealib.execution`にあります。非公開の実装モジュールを拡張APIとして使いません。

`sl.algorithm.Algorithm`、`sl.strategy.OptimizationStrategy`、`sl.surrogate.Surrogate`、`sl.acquisition.AcquisitionFunction`、`sl.surrogate.manager.SurrogateManager`はそれぞれ差し替え可能なロールです。
独自の探索や予測を実装する場合は対応するドメインコンポーネントを継承し、`Optimizer`コンストラクタに渡すか、実行時に`ReplaceComponent`で置き換えます。
既存コンポーネントの一部だけを変える場合は、次の軽量な拡張機構を使います。

## 選択フック

両方の選択は、比較のために借用する末尾のキーワード専用の必須引数`comparator`と、実行が選択に結び付けた生成器を既定とする`rng`を受け取ります。
`sl.parent_selection.ParentSelection.select`と`sl.survivor_selection.SurvivorSelection.select`はこの規則に従い、独自の上書きも同じシグネチャで宣言します。

```python
import saealib as sl


class MySelection(sl.parent_selection.ParentSelection):
    def select(
        self,
        population,
        n_pair,
        n_parents,
        rng=None,
        *,
        comparator: sl.comparator.Comparator,
    ):
        ...
```

単独呼び出しでは独自の`rng`を渡します。`sl.parent_selection.Sequential`は比較を行わず乱数も引かず、両引数を受け取って無視します。

## 文脈依存フック

一部のフックは文脈のキーワード引数を受け取ります。
`sl.surrogate.training_set.TrainingSet.build`は`(archive, population, candidate_x=None, *, comparator=None, feature_encoder=None)`、`sl.evaluation_planner.EvaluationPlanner.plan`は`(candidates, acquisition)`、`sl.acquisition.AcquisitionFunction.prepare` / `evaluate`は`rng`と文書化されたキーワード専用引数を受け取ります。
`sl.surrogate.manager.SurrogateManager.fit`と`predict`は`population`、`comparator`、`feature_encoder`をキーワード引数として受け取ります。
コンポーネントは所属する最適化のカウンターを`self.progress`から読みます。
独自の上書きでは同じ名前とキーワード専用の種類を宣言します。上書き前に基底クラスのシグネチャを確認してください。ロールメソッドの上書きに既定値の有無にかかわらず`progress`引数があると、クラス定義時に拒否されます。
`sl.surrogate.training_set.TrainingSet.build`を定義するクラスは、`target_kind`も宣言します。[sl.surrogate.training_set.TrainingSet](surrogate_modeling/training_set.md)を参照してください。
`sl.surrogate.manager.SurrogateManager.predict`を定義するクラスは、`predicts`と`provides_uncertainty`も宣言します。[sl.surrogate.manager.SurrogateManager](surrogate_modeling/surrogate_manager.md)を参照してください。
`sl.acquisition.AcquisitionFunction.evaluate`か`sl.acquisition.PointwiseAcquisition.score`を定義するクラスは、`accepts`と`requires_uncertainty`も宣言し、`"objective"`以外の{term}`予測量 <predicted quantity>`を読むときは`quantities`も宣言します。[sl.acquisition.AcquisitionFunction](surrogate_modeling/acquisition_functions.md)を参照してください。

純粋な計算であるフック — `sl.surrogate.Surrogate.fit`/`predict`、交叉・変異の本体、`sl.comparator.Comparator`、`sl.decomposition.Decomposition`、`Variable` — は文脈引数を受け取りません。

## with_post / with_post_fit

[sl.crossover.Crossover](search_algorithms/crossover.md)/[sl.mutation.Mutation](search_algorithms/mutation.md)の`with_post(fn)`と[sl.surrogate.Surrogate](surrogate_modeling/surrogate.md)の`with_post_fit(fn)`は、継承せずに既存インスタンスへ後処理を追加します。
元のインスタンスは変更せず、フックを追加したコピーを返します。

典型的な用途は、`sl.crossover.Crossover`/`sl.mutation.Mutation`への修復関数の追加や、`sl.surrogate.Surrogate`のfit後の処理です。
各コンポーネントページの「拡張フック」節に具体例があります。

## コントローラーとランタイムコマンド

{term}`公開 <publication>`された{term}`観測 <observation>`からパラメータ書き込みやコンポーネント置換を決めるステップには、`sl.controller.Controller`を使います。
`sl.controller.Controller.decide(state)`はコミット済みステップごとに1回実行され、`SetParameter(position, name, value)`または`ReplaceComponent(position, component, transition=None)`コマンドを返します。`runtime.add_controller(controller)`で登録します。
{term}`位置 <position>`は`Optimizer.describe()`が示し、例えば`"strategy.algorithm.crossover"`です。

一度だけの変更には`runtime.request(SetParameter(...))`や`runtime.request(ReplaceComponent(...))`、{term}`保留値 <pending>`には`component.pending.name = value`を使います。
置換時の遷移はPopulation、Archive、ParetoArchiveの列を準備でき、`EvaluateRows`で真の評価を要求できます。
置き換えるアルゴリズムが`sl.algorithm.PSO`のとき、値のない粒子は遷移の後にpbestの位置と値で渡されます。遷移が評価した行は、新しい値のまま渡されます。

```python
import saealib as sl

problem = sl.Problem(
    lambda x: float(sum(v * v for v in x)),
    dim=2,
    n_obj=1,
    direction=[-1.0],
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
)
optimizer = sl.Optimizer(problem, termination=sl.max_fe(12))
with optimizer.create_runtime(seed=0) as runtime:
    runtime.step()
    runtime.request(sl.ReplaceComponent("strategy.algorithm", sl.algorithm.PSO()))
    while runtime.step() is not sl.execution.step_status.StepStatus.FINISHED:
        pass
```

## CallbackManager

[CallbackManager](observation_and_state/callbacks.md)は、イベント発火時にハンドラーを呼び出す観測機構です。
`candidates`のようなイベントフィールドは観測用であり、再代入しても実行の入力は変わりません。
{term}`データフロー <flow>`の後処理には`with_post()` / `with_post_fit()`、構成変更には`sl.controller.Controller`または`runtime.request()`、置換時の列や評価の処理には`Transition`を選びます。

コールバックは観測専用であり、ハンドラーからランタイムコマンドを返すことはできません。
コールバックは`runtime.callbacks`に実行前または実行中に登録します。
例外を送出したコールバックは呼び出し元へ伝播し、`ConfigurationCommittedEvent`のような観測通知はすでに完了した公開を拒否できません。
公開後は、同じイベントの後続ハンドラーとその公開の残りのイベントがすべて実行されてから最初の例外が再送出され、後続の失敗はノートとして付加されます。ハンドラーがクローズを要求すると残りのハンドラーとイベントは実行されません。
公開前のイベントとロールメソッドの例外はフェイルファストのままです。

## Registry

`saealib.registry`は、名前（文字列）やspec（`{"type": "Name", "params": {...}}`）から実インスタンスを構築する仕組みです。
組み込みコンポーネントは`crossover.Uniform`や`surrogate.manager.Local`のような公開モジュール修飾名を使い、初回参照時に名前のモジュールをimportします。エラー、警告、診断、その他のメッセージでも組み込みコンポーネントは同じ経路で示し、独自コンポーネントはクラス名を示します。`@register()`で登録した独自コンポーネントはクラス名、または`register(name=...)`に渡した名前を使います。
`with_post`/`sl.controller.Controller`/`CallbackManager`が実行中の振る舞いを変える機構であるのに対し、Registryはコンポーネントを文字列や設定ファイルから組み立てるための機構であり、目的が異なります。
クラスを直接importせず、プリセットYAMLや`minimize`に渡すプリセットで設定に基づく構築を行う場面で使います。

**`register(name=None)`**（デコレーター）：クラスや関数をレジストリに登録します。
独自の`sl.algorithm.Algorithm`/`sl.surrogate.Surrogate`サブクラスに`@register()`を付けると、クラス名で参照できます。
別のクラスが使っている名前を登録すると`ValidationError`が発生します。ノートブックのセルの再実行のように同じクラスを定義し直した場合は、登録が置き換わります。

```python
import saealib as sl


@sl.register()
class MyCustomSurrogate(sl.surrogate.Surrogate):
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, train_x, train_y):
        raise NotImplementedError

    def predict(self, test_x):
        raise NotImplementedError
```

`get`、`build`、`to_spec`はトップレベルには公開されていないため、`sl.registry.get`、`sl.registry.build`、`sl.registry.to_spec`を使います。

**`get(name)`**：登録済みの名前、組み込みの公開モジュール修飾名、または未登録なら`"module.submodule.ClassName"`形式のドット付きパスを解決します。

**`build(spec)`**：specを再帰的に実際のインスタンスへ構築します。
spec内の値が入れ子のspecなら再帰的に構築します。
`{"callable": "dotted.path"}`の形は関数や組み込み関数自体を（呼ばずに）解決します。

**`to_spec(obj)`**：`build()`の逆で、コンストラクタのシグネチャと同名属性を読み、再帰的にspecへシリアライズします。
`sl.termination.TerminationCondition`のように`_registry_spec`属性を持つクラスは、汎用のリフレクションではなくその属性を返します。
これは`save_preset()`が使う経路です。
`Optimizer`では`to_spec()`と`save_preset()`が共有値の初期値（実行中の値ではない）を書き、tupleと配列のdtype・shapeをYAMLを通して保ちます。`longdouble`または`clongdouble`の配列は、`shared_values_not_serializable`コードの`ConfigurationError`で拒否されます。自前のコンストラクタと共有値を持つ派生クラスでは保存時にそれを書く引数でもう1回実行し、同じ共有値を戻さなければ`shared_values_not_serializable`で拒否します。`shared`が空の場合や書けなかった引数が引数にある場合は検査を省くため（`fill`にはマーカーの位置をキーとして元の値を渡します）、構築後に変更された引数は読み込み後の共有値を変えることがあります。
保存するプリセットYAMLは`schema_version: 4`を使い、スキーマバージョン4の文書は書かれたまま使います。`load_preset()`、`minimize()`、`maximize()`、`Optimizer.from_problem_file(..., preset=...)`は、保存されたスキーマバージョン1〜3（省略時は1）を読み込み、検証の前に読み込み境界で一度だけ移行表の以前のコンポーネント名を現在の名前に置き換えます。`feedback_builder`キーは、その引数を改名した戦略のコンストラクタだけで`feedback`に改名し、登録した独自コンポーネントは自分の名前と引数を保ちます。修飾のない名前は基準で登録されていた62個の短い名前だけを変換し、それらの名前は組み込みコンポーネント用に予約されたままです。直すのは名前だけで、変更された引数や振る舞いは従来どおり通常のエラーになります。乱数ストリームはコンポーネントの位置から作られるため、乱数を使う独自のフィードバックは、`strategy.feedback_builder`から`strategy.feedback`に移った後は同じシードでも異なる値を返すことがあります。プリセットの保存は常にスキーマバージョン4を書きます。

実験設定YAMLとHDF5試行のメタデータは、読み込み時に以前の`history_channels`キーを`record`に変換し、両方のキーを含む文書を拒否します。試行の`meta.json`には`record`を書きますが、ライブラリは読まず変換もしません。`Configuration.to_spec()`と`registry.to_spec()`はスキーマバージョンを持たない単独の出力を作ります。`build_from_spec()`、`registry.build()`、`registry.get()`は以前の名前を変換せず、既知の以前の名前では移行の案内を示す`ValidationError`を送出します。

```python
import saealib as sl

obj = sl.registry.build({"type": "MyCustomSurrogate", "params": {"alpha": 2.0}})
sl.registry.get("MyCustomSurrogate")  # -> the MyCustomSurrogate class
sl.registry.to_spec(obj)  # -> {"type": "MyCustomSurrogate", "params": {"alpha": 2.0}}
```

## どの機構を使うか

| やりたいこと | 使う機構 |
|---|---|
| 既存の演算子やサロゲートに後処理だけ追加する | `with_post` / `with_post_fit` |
| 公開された観測からパラメータやコンポーネントを変える | `sl.controller.Controller`、`runtime.request`、`pending` |
| 置換時に列書き込みや評価を追加する | `ReplaceComponent`の`Transition` |
| 外部からの観測、ログ、条件判断 | `CallbackManager` |
| 設定ファイルやプリセットから組み立てる | `Registry` |

## 関連コンポーネント

- [sl.crossover.Crossover](search_algorithms/crossover.md) / [sl.mutation.Mutation](search_algorithms/mutation.md) / [sl.surrogate.Surrogate](surrogate_modeling/surrogate.md)：`with_post`風のフックを持つコンポーネント
- [CallbackManager](observation_and_state/callbacks.md)：イベント一覧と観測機構
- [strategies](execution_and_evaluation/strategies.md)：{term}`提案 <propose>`と結果適用のロール
- [Runtime](../framework/runtime.md)：{term}`コミットポイント <commit point>`、コントローラー、遷移

## 参照

- {py:func}`saealib.register`
- {py:class}`sl.controller.Controller`
- {py:class}`saealib.transition.Transition`
