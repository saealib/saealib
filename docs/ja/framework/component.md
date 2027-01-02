---
primary_layer: layer4
related_layers: [layer3]
page_type: concept
---

# Component

コンポーネントは通常のPythonオブジェクトで、実行時の振る舞いを、それを結び付ける実行から分けます。
`Component`基底クラスは予約済みの実行時属性を定義し、インスタンスがどのように構築されたかを記録します。

## Componentの役割

Componentは、設定可能なオブジェクトと、それを実行する側との境界を担います。
実行の{term}`コレクション <collection>`やコールバックは所有しません。オプティマイザーが作業を記述し、ランタイムが公開するPopulation、Archive、ParetoArchive、{term}`観測 <observation>`を保持します。

`Component`は6つの属性名を予約します。`rng`と`problem`は実行が結び付ける読み取り専用の値で、結び付けられていないコンポーネントで読むと`component_unbound`コードの`ConfigurationError`になります。`pending`は次の{term}`コミットポイント <commit point>`向けの変更を保持するビューです。実行ツリーに結び付けられていないコンポーネントでは読み取りは通常の属性読み取りになり、書き込みは`component_unbound`で拒否されます。実行中は`component.pending.name = value`と`del component.pending.name`で{term}`保留値 <pending>`の変更や取消ができます。`progress`は`step`、`fe`、`gen`、`decision_count`を持ち、派生値の`max_fe`と`ratio`も公開する読み取り専用の`Progress`で、読むたびに、そのコンポーネントの{term}`位置 <position>`を所有する最適化の値として作られます。{term}`結び付き <binding>`の外やまだ始まっていない最適化、列宣言の実行中に`progress`を読むと`component_unbound`または`declaration_reads_bound_name`コードの`ConfigurationError`になります。子の最適化は`step_once()`で、別の最適化の写しは`solve()`または`branch()`で動かすため、子の`Optimizer`の{term}`ロール <role>`メソッドを直接呼び出す形には対応しません。`shared`は最適化がコンポーネント間で共有する値のビューで、`archives`は最適化の名前付きアーカイブのビューです。

サブクラスは設定を通常の属性に保持し、`super().__init__()`を呼ぶ必要はありません。
実行中に変更できる設定は`@runtime_parameters(...)`で宣言します。複数の値を整合させるメソッドは`@updates(...)`で宣言します。
宣言のないコンポーネントは、実行中すべての設定を固定したままにします。

## ロールと振る舞い

振る舞いは、`sl.algorithm.Algorithm`、`sl.strategy.OptimizationStrategy`、`sl.initializer.Initializer`、`sl.surrogate.Surrogate`、`sl.acquisition.AcquisitionFunction`、`sl.evaluator.Evaluator`、`sl.comparator.Comparator`などのコンポーネント基底クラスが定義するロールメソッドが担います。
`saealib.component`の`role_method`、`roles_of`、`register_role`がロール表を公開しますが、利用者は通常、新しいロールを登録せず基底クラスを継承します。
ロールメソッドは互換性のある上書きかを検査され、{term}`ロール境界 <boundary>`を通る呼び出しはランタイムに観測されます。

コンポーネントは、`Population`引数を通して更新する作業中のコレクションを保持しません。戦略はステップの作業用PopulationとArchiveを受け取り、`propose()`では`Proposal`を返し、`apply_results()`では渡されたコレクションを変更せずに次の`Population`を返します。

```python
import numpy as np
import saealib as sl


@sl.runtime_parameters("step_scale")
class ScaledMutation(sl.mutation.Mutation):
    def __init__(self, base_scale=0.1):
        self.base_scale = base_scale
        self.step_scale = 1.0

    def mutate_batch(self, candidates_batch, mutate_range, rng=None):
        rng = rng if rng is not None else self.rng
        span = np.asarray(mutate_range[1]) - np.asarray(mutate_range[0])
        noise = rng.normal(0.0, self.base_scale * self.step_scale * span, candidates_batch.shape)
        return np.clip(candidates_batch + noise, *mutate_range)
```

実行はコンポーネントを有効にしている間`rng`と`problem`を結び付け、`step_scale`への`pending`または`SetParameter`による変更は次のコミットポイントで適用されます。

## 進捗カウンター

コンポーネントは実行中または`standalone`ブロックの中で`self.progress`から所属する最適化のカウンターを読みます。読むたびに`step`、`fe`、`gen`、`decision_count`を持つ新しい`Progress`を作ります。`fe`は提出済みの行数なので、`ask`の中で`solve()`が同じ問題を評価すると`ask`の途中でも進み、非同期評価ではまだ戻っていない行も含み、refill中の同じステップで先に届いた行も含みます。`gen`は終了した世代の数です。終了条件の中では各カウンターは観測の同じカウンターと等しくなります。`max_fe`は終了条件と問題の`source`の連鎖から分かる評価上限で、`ratio`は`min(1, fe / max_fe)`（`max_fe`が`0`なら`1`）です。上限の決まり方、`reads = ("progress.max_fe",)`、島については[sl.termination.Termination](../concepts/execution_and_evaluation/termination.md)を参照してください。

```python
import numpy as np
import saealib as sl


class RecordedMutation(sl.mutation.Polynomial):
    reads = ("progress.max_fe",)

    def mutate_batch(self, candidates_batch, mutate_range, rng=None):
        self.last_progress = self.progress
        self.last_ratio = self.progress.ratio
        return super().mutate_batch(candidates_batch, mutate_range, rng)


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
            RecordedMutation(eta=20),
            sl.parent_selection.Tournament(2),
            sl.survivor_selection.Truncation(),
        )
    ),
    initializer=sl.initializer.Random(4, 4),
    termination=sl.max_fe(12),
)
with optimizer.create_runtime(seed=0) as runtime:
    runtime.step()
    runtime.step()
    mutation = runtime.optimizer.strategy.algorithm.mutation
    counters = mutation.last_progress
    print(
        counters.step,
        counters.fe,
        counters.gen,
        counters.max_fe,
        mutation.last_ratio,
    )
```

## 共有値

`Optimizer(..., shared={"name": value})`は、その最適化のすべてのコンポーネントが`self.shared[name]`として読み書きする初期値を与えます。値に使えるのは、数、文字列、`None`、数値の配列と、これらのtupleです。NumPyのスカラーはPythonの数に変えて保持します。配列は受け取るときに写し、読み取り専用で渡します。コンポーネントは読む名前を`reads`に、書く名前を`writes`にドット付きの名前で宣言します（例えば`"shared.count"`や`"progress.max_fe"`）（既定はどちらも`()`で、書く名前は読むこともできます）。ビューは宣言した名前に対する要素アクセス、`in`、反復、`len`を提供し、宣言していない名前の読み書きは追加すべき行を示す`undeclared_shared_value`コードの`ConfigurationError`になります。配列はその場で変更せず、`self.shared["v"] = self.shared["v"] + 1`のように新しい配列を書きます。精度評価でfoldまたは抜いた行ごとに作られる写しでは`self.rng`、`self.problem`、`self.progress`、`self.shared`、`self.archives`が元の部品と同じように読め、共有値と名前付きアーカイブは写しのコンポーネントが最初に使うときに現在の値から取り、共有配列は写さず読み取り専用で共有し、共有値とアーカイブへの書き込みはその写しの中だけに残ります。

初期値は`Optimizer`に属して変化しません。実行、島、`solve()`/`branch()`の写しはそれぞれ自分の写しから始まります。`solve(..., shared=)`と`branch(..., shared=)`はその写しの初期値だけを置き換えます。渡さない名前は雛形の値を残し、雛形に初期値のない名前は`unknown_shared_value`になり、失敗した呼び出しは雛形の値を変えません。書き込みはまず{term}`トライアル <trial>`用に記録され、ステップの失敗や再試行では最後に公開した値に戻り、実行中のコンポーネントの置き換えでは保たれます。書き込めるのは、ステップ中に実行が呼び出す`mutate_batch`などのメソッドの中と、`standalone`ブロックの中だけです。終了条件やコミットポイントで書き込むと`shared_write_outside_step`になります。非同期評価では、結果の到着順がコンポーネントの書き込み順を決めます。

実行前、置き換え時、および雛形では、初期値のない宣言名を`unknown_shared_value`で拒否し、使われない初期値は許されます。`reads`と`writes`はドット付きの名前のtupleかプロパティでなければならず、クラス定義時に`unknown_declared_value`で拒否されます。組み込みの基底クラスは自分の宣言を常に保ち、サブクラスは自分の宣言を追加します。通常の利用者のクラスどうしでは、サブクラスの値が継承した値を置き換えます。`shared`は`progress`と同じ予約名で、コントローラーからはアクセスできず、`minimize()`と`maximize()`は`shared=`を受け付けません。`Islands`は`shared=`を受け付けません。初期値は各島の`Optimizer`に渡します。`to_spec()`と`save_preset()`はオプティマイザーの共有値の初期値を書き、実行中の値は書きません。`longdouble`または`clongdouble`の配列は、`shared_values_not_serializable`コードの`ConfigurationError`で拒否されます。自前のコンストラクタを持ち共有値を持つ`Optimizer`派生クラスでは、書けなかった引数が引数になければ保存時に書く引数でそのコンストラクタをもう1回実行し、同じ共有値を戻さなければ`shared_values_not_serializable`で拒否します（`fill`にはマーカーの位置をキーとして元の値を渡します）。`shared`が空の場合や書けなかった引数が引数にある場合は検査しないため、構築後に変更された引数は読み込み後の共有値を変えることがあります。

複数のコンポーネントが同じ共有値や同じ手法アーカイブに書けます。コンポーネントはツリー上の位置ごとに最後に読んだ版を記録し、その記録はステップをまたいで残ります。コンポーネントを差し替えるか作り直すと、その位置の記録は消え、最初の置き換えは通ります。別のコンポーネントが変更した後に置き換えると`stale_access_write`コードの`ConfigurationError`になります。一度も読んでいない名前は自由に置き換えられ、読み直すと版が更新されます。失敗したステップでは値と一緒に記録した版も戻ります。古い読み取りで得たローカル変数を残したまま読み直し、その古い値から作った値を代入する間違いは検出できないため、置き換えは現在の値から組み立ててください。

```python
import numpy as np
import saealib as sl


class CountingMutation(sl.mutation.Polynomial):
    writes = ("shared.count",)

    def mutate_batch(self, candidates_batch, mutate_range, rng=None):
        self.shared["count"] = self.shared["count"] + 1
        return super().mutate_batch(candidates_batch, mutate_range, rng)


class RecordingCrossover(sl.crossover.SBX):
    reads = ("shared.count",)

    def crossover_batch(self, parents_batch, bounds=None, rng=None):
        self.last_count = self.shared["count"]
        return super().crossover_batch(parents_batch, bounds, rng)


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
            RecordingCrossover(prob=0.9, eta=15),
            CountingMutation(eta=20),
            sl.parent_selection.Tournament(2),
            sl.survivor_selection.Truncation(),
        )
    ),
    initializer=sl.initializer.Random(4, 4),
    termination=sl.max_gen(2),
    shared={"count": 0},
)
with optimizer.create_runtime(seed=0) as runtime:
    runtime.run()
    algorithm = runtime.optimizer.strategy.algorithm
    print(algorithm.mutation.shared["count"], algorithm.crossover.last_count)
```

次の例は同じ雛形を`shared=`ありとなしの2回解き、各写しの変異が読むオフセットを表示します。

```python
import numpy as np
import saealib as sl


class OffsetMutation(sl.mutation.Polynomial):
    reads = ("shared.offset",)

    def mutate_batch(self, candidates_batch, mutate_range, rng=None):
        self.last_offset = self.shared["offset"]
        return super().mutate_batch(
            candidates_batch + self.last_offset, mutate_range, rng
        )


template = sl.Optimizer(
    strategy=sl.strategy.Direct(
        algorithm=sl.algorithm.GA(
            sl.crossover.SBX(prob=0.9, eta=15),
            OffsetMutation(eta=20),
            sl.parent_selection.Tournament(2),
            sl.survivor_selection.Truncation(),
        )
    ),
    initializer=sl.initializer.Random(2, 2),
    termination=sl.max_gen(1),
    shared={"offset": 0.0},
)


class LocalSearch(sl.strategy.OptimizationStrategy):
    requires_surrogate = False
    reads = ("progress.step",)

    def __init__(self, template):
        self.template = template

    def propose(self, population, archive, *, limit, comparator=None):
        if self.progress.step == 1:
            given = self.solve(self.template, key="given", shared={"offset": 0.25})
            kept = self.solve(self.template, key="kept")
            print(
                given.tree.root.strategy.algorithm.mutation.last_offset,
                kept.tree.root.strategy.algorithm.mutation.last_offset,
            )
        return sl.strategy.Proposal(candidates=population.empty_like())

    def apply_results(self, results, population, archive, *, comparator=None):
        return population


problem = sl.Problem(
    lambda x: float(np.sum(np.asarray(x) ** 2)),
    dim=2,
    n_obj=1,
    direction=[-1.0],
    lb=[-1.0, -1.0],
    ub=[1.0, 1.0],
)
optimizer = sl.Optimizer(
    problem,
    strategy=LocalSearch(template),
    initializer=sl.initializer.Random(1, 1),
    termination=sl.max_gen(1),
)
with optimizer.create_runtime(seed=0) as runtime:
    runtime.run()
```

## 名前付きアーカイブ

各最適化は名前付きアーカイブを持ち、コンポーネントは`self.archives[name]`として読み、代入で置き換えます。ライブラリは`main`（答えの関数による真の評価）、`pareto`（非支配の行）、`evaluations`（失敗した行と再評価を含むすべての評価の記録）を更新します。コンポーネントは`reads`または`writes`にドット付きの名前で宣言したアーカイブを読み、手法のアーカイブは`Population`またはアーカイブを`self.archives[name]`に代入して全体を置き換えます。手法のアーカイブは独立した行を持ち、空から始まります。代入した行は写されるので、後で元の集まりを変更してもアーカイブは変わりません。読み取りは凍結したスナップショットを返し、その配列は変更できません。手法のアーカイブは`objective_source`を保つため、予測を含む行も`main`に入れずに保持できます。ライブラリのアーカイブはライブラリだけが更新し、コンポーネントが`writes`に宣言すると実行前に`reserved_archive_name`で拒否されます。宣言された手法のアーカイブに書くコンポーネントがなければ実行前に`missing_archive_writer`で拒否されます。手法のアーカイブを宣言する最後のコンポーネントを取り除くか、動的な宣言を変えて名前が宣言されなくなると、そのアーカイブは観測から隠れますが、行は最適化の中に保たれます。同じ名前を再び宣言すると保たれた行が現れます。代入はアーカイブの重複方針に従って1点1行を保ち、重複する候補IDの別名を記録し、object列のセルを写すので後で入力を変更してもアーカイブは変わりません。別の実行の行は拒否します。同じ点を繰り返す代入では最初の行とその値を残します。`evaluations`を手法のアーカイブに代入すると、アーカイブの重複方針に従って1点1行を保ちます。再試行の後では失敗した行と後で成功した行が同じ候補IDを持つことがあるため、成功した行だけが必要なら`failed`列が付いた行を先に除いてから代入してください。object列のセルは`copy.deepcopy`で写すため、リスト、tuple、配列、辞書もセルの値として保たれ、写せない値は`ValidationError`で拒否されます。候補IDのない集団の行には代入時に番号が付き、{term}`提案 <propose>`が返す候補と同じIDになります。アーカイブ名は最適化ごとに別で、各島、分岐、`solve()`の写しは自分の手法アーカイブを持ち、独立して失敗します。

ライブラリはコンポーネントが宣言した独自列の値を評価した時点で`main`に写します。`tell()`やそれ以降でその列を変更しても、アーカイブの行は変わりません。ライブラリの`evaluations`の記録が使う列名（`request_id`、`sequence`、`attempt`、`status_code`、`failed`、`cost`、`noise`、`function`、`args`）は予約されており、宣言すると`reserved_column_name`で拒否されます。同じ点を評価し直したときは、`main`には最初に受け取った行と独自列の値を残し、受け取ったすべての行と値は`evaluations`に残ります。`evaluations`の`function`列と`args`列は、どの行も`"main"`と`"{}"`です。失敗したステップの評価行はすぐには{term}`公開 <publication>`されず、次のステップが公開されたときに`evaluations`に見えるようになります。部分配達では、`apply_results`が後で候補を変更しても、`main`に記録する独自列の値は評価時点の提案の値になり、`evaluations`と一致します。`archive.resolve(ids)`は候補IDの別名を残っている行IDへたどり、`main`、`pareto`、写した手法アーカイブで使えます。`main`、`pareto`、`evaluations`と手法のアーカイブは`OptimizationState.archives`から読み取り専用ビューとして読めます。`diagnose()`は各コンポーネントのアーカイブと共有値の読み書きを示し、1つの手法アーカイブに複数のコンポーネントが書く宣言を許します。

```python
import numpy as np
import saealib as sl


class TwoArchives(sl.algorithm.Algorithm):
    writes = ("archives.elite",)
    reads = ("archives.main",)

    def ask(self, population, archive, *, n_offspring, comparator):
        if len(self.archives["elite"]) == 0:
            rows = archive.extract(np.flatnonzero(archive.get_array("in_bounds")))
            self.archives["elite"] = rows
        best = self.archives["elite"].get_array("x")[:1]
        proposal = np.clip(
            best + self.rng.normal(0.0, 0.05, size=best.shape), 0.0, 1.0
        )
        candidates = population.empty_like(capacity=1)
        candidates.extend({"x": proposal})
        return candidates

    def tell(self, population, offspring, feedback, *, comparator):
        return population
```

`OptimizationState.archives`はライブラリの`main`、`pareto`、`evaluations`と、その最適化が宣言した手法のアーカイブを持ちます。`standalone(...)`ブロックは最適化を結び付けないため名前付きアーカイブを持たず、そこで`self.archives`を読むと`component_unbound`コードの`ConfigurationError`になります。

## 単独ブロック

`standalone(component, *, problem=None, rng=None, fe=0, gen=0, step=0, decision_count=0, max_fe=None, shared=None)`はコンポーネントとすべての子をブロックの間だけ結び付け、コンポーネントを返し、終了時に必ず結び付きを外します。ブロックのカウンターは渡した値のままです。内側の世代を持つ戦略が動く間は終了した内側世代が`gen`に加算されます。`sl.strategy.GenerationBased.propose`は渡した`gen`から再び始まりますが、`super().propose()`を呼ぶ前に`self.progress.gen`を読む上書きの`propose`は同じブロックの前回提案の終了した内側世代を見ます。ステップごとに新しいブロックを開いてください。実行には影響しません。`shared`はコンポーネントがブロックの終わりまで`self.shared`として読み書きする値を与え、呼び出し側の辞書と配列は変更しません。`max_fe`はコンポーネントが`self.progress.max_fe`と`self.progress.ratio`として読む評価上限を与えます。省略するとこれらの読み取りは`unknown_max_fe`コードの`ConfigurationError`になり、`max_fe=`を案内します。`standalone`は`reads = ("progress.max_fe",)`を宣言したコンポーネントを拒否しません。実行や別のブロックが結び付けているコンポーネントは、何も変更する前に拒否します。`problem`を渡さない場合`self.problem`を読むと`component_unbound`になります。結び付けられた各コンポーネントは、自分に結び付けられた生成器から乱数を引きます。明示的な`seed`を持つコンポーネントはその種から作った新しい生成器を使い、`rng`を無視します。それ以外のコンポーネントは`rng`を使い、`rng`を省略した場合は新しい単独用の生成器を1つ共有します。`problem`を渡さないブロックでは`with_transform`で設定した変換は効きません。ブロック内の`ask`などの候補の番号付けは、渡された個体群だけを見てアーカイブを知らないため、新しい候補IDは同じ実行のアーカイブのIDと重なることがあります。ブロックが例外や結び付きの失敗で終わるときも、各コンポーネントが記憶している方向はブロック前の値に戻ります。

```python
import numpy as np
import saealib as sl

ga = sl.algorithm.GA(
    sl.crossover.SBX(prob=0.9, eta=15),
    sl.mutation.Polynomial(eta=20),
    sl.parent_selection.Tournament(2),
    sl.survivor_selection.Truncation(),
)
bounds = (np.full(2, -1.0), np.full(2, 1.0))
with sl.standalone(
    ga, rng=np.random.default_rng(0), fe=8, gen=3, max_fe=200
) as bound:
    offspring = bound.mutation.mutate_batch(np.zeros((4, 2)), bounds)
    print(bound.mutation.progress, bound.mutation.progress.ratio)
```

## 構築時と利用時

メタクラスは各構築呼び出しを構築子（`__init__`、`__init__`が`object.__init__`のときは`__new__`）のシグネチャに対してスナップショットし、その引数を内部の構築記録に保存します。コピー、ディープコピー、pickleはこの記録をコンポーネントの一部として運び、宣言されていない引数が変更されたコンポーネントを再構築するとき、ランタイムはこの記録から部品を作り直します。

実行、分岐、交差検証の各分割は、コンポーネントのコピーを使います。既定値も一緒にコピーされます。
引数が渡されなかったことを見分けるには、`None`を使います。`None`が有効な値の場合は、モジュールの直下で定義した`enum`のメンバーを使います。

```python
import enum
import saealib as sl


class Scale(enum.Enum):
    AUTO = "auto"


class ScaledCrossover(sl.crossover.BLXAlpha):
    def __init__(self, scale=Scale.AUTO):
        self.scale = scale
        super().__init__(prob=0.9, alpha=0.4 if scale is Scale.AUTO else scale)
```

この目的に`object()`や通常のクラスのインスタンスは使わないでください。コピーは別のオブジェクトになるため、実行中は既定値との`is`比較が偽になります。
独自クラスのインスタンスを既定値にする必要がある場合は、それを保持するモジュール変数の名前を文字列で返す`__reduce__`を定義します。この既定値はコンポーネントのspecから復元できませんが、`enum`のメンバーは復元できます。

コンポーネントは`Optimizer.create_runtime()`が実行用のコピーを準備するときに結び付けられます。その後、コンポーネント自身のロール実行の外から結び付け済みコンポーネントの属性を書くと拒否されます。ルートでは`runtime.optimizer.pending`を、子では位置付きの`SetParameter`または`ReplaceComponent`リクエストを示します。受け付けられた変更は次のコミットポイントで適用されます。

## 外からの集団変更とロールバック

`sl.algorithm.Algorithm.tell()`と`sl.strategy.OptimizationStrategy.apply_results()`は次の`Population`を返し、渡された集団と配列を変更せず、`Population`を返します（`None`は拒否され、候補IDが重複した集団も`duplicate_population_ids`で拒否されます）。`standalone`ブロックでも同じ契約です。同じ解のIDを共有する複数の席（粒子など）は、Populationに重複行を作らず、手法の状態として持ちます。

ロール呼び出しが例外を送出すると、コンポーネントの属性、slots、組み込みコンテナ（`list`、`Counter`・`OrderedDict`・`defaultdict`や独自の属性と更新メソッドを持つ派生クラスを含む`dict`、`set`、`deque`、`bytearray`、`array`）、通常のオブジェクトとその`__slots__`、所有するNumPy生成器、Pythonの`random.Random`の状態、`saealib.population`の`Population`などのオブジェクトが呼び出し境界の値に戻ります。入れ子のコンポーネントの変更と、失敗した呼び出しの中で書かれた`shared`の値も戻ります。`itertools.count`のような反復子や、状態を通常の属性に持たないオブジェクトは戻りません。戻す必要がある場合は現在の位置を通常の整数属性に持ってください。除外されたパッケージ（`sklearn`、`torch`、`scipy`、`deap`、`pymoo`、`joblib`、`xgboost`、`lightgbm`）のオブジェクトが持つ状態は複製も復元もされません。これらのパッケージのクラスを継承した利用者定義クラスのインスタンスも同様です。ロール呼び出しまたはstepの巻き戻しのたびに、組み込みコンテナや通常のオブジェクトを通じてそのようなオブジェクトに到達するコンポーネントの属性をすべて属性名とモジュール付きで示し（例えば`MyStrategy.model (sklearn.linear_model._base)`）、復元されておらず変化した可能性があると告げる`RuntimeWarning`を1回出します。`model.predict`のような束縛メソッド、`functools.partial`、クロージャ、クラス属性といった保持の仕方は名前に含まれません。この警告はオブジェクトが変化したことを証明しません。オブジェクトの内容が変化したかどうかに関係なく出て、成功した呼び出しはオブジェクトの内容を調べません。そのため、学習済みの推定器は巻き戻し時点の係数その他の状態を保ったまま学習済みのまま残ります。`RuntimeWarning`がエラーとして扱われる場合でも、警告が元の失敗に置き換わることはありません。複製できない属性は、失敗した呼び出しがその変更を戻す必要があるときに属性名を示す`uncopyable_attribute`コードの`ConfigurationError`になります。成功した呼び出しは複製可否を調べないため、成功した呼び出しの中で代入したロックなどの複製できないオブジェクトは保たれ、後に失敗した呼び出しがそれを戻す必要があるときに初めて検出されます。内側のロール呼び出しが失敗した場合はその呼び出し自身の変更だけを戻すため、外側のメソッドは例外を捕捉して、それまでの成功した作業を残せます。

ロールバック用の写しは外側のロール境界への入り口で取るため、変更可能な状態はそこで複製されます。大きな書き込み可能な配列、コンテナ、通常のオブジェクトを保持するコンポーネントでは、呼び出しがその状態を変更しなくても、外側の呼び出しごとに複製の費用がかかります。入れ子の境界は外側の写しが持つ未変更の複製を再利用します。不変の値と読み取り専用のNumPy配列はこれらの写しでは複製されないため、変更しない大きな定数配列は読み取り専用（`array.setflags(write=False)`）にして保持すると、境界ごとの複製を避けられます。実行用に用意される写しでもこの読み取り専用の指定は保たれます。

移住や集団の編集のように、メソッドの外で集団の行が置き換わったとき、集団全体から作る状態を持つアルゴリズムは`on_population_change(population, removed, added)`を実装してそこで作り直します。外からの行を受け取れないアルゴリズムは`accepts_population_change = False`（または`_assumptions = {"population.accepts_injected_rows": False}`）を宣言します。島はその構成を実行前に拒否し、行の注入は受け入れ時に拒否されます。フックも拒否宣言も持たず、実行開始後に変化した実行中の状態を保持するコンポーネントは、外から行が変わったときにその属性名を示す`RuntimeWarning`を出します。フックは3引数で呼び出せる必要があり、`accepts_population_change`と`_assumptions`の値はboolでなければなりません。

## 不変条件と診断

予約名はサブクラスで宣言できず、インスタンスにも代入できません。違反は`reserved_attribute`コードの`ConfigurationError`になります。`reads`と`writes`はドット付きの名前のtupleまたはプロパティでなければならず、それ以外の宣言はクラス定義時に`unknown_declared_value`コードの`ConfigurationError`になり、プロパティが返す無効な値は実行前に拒否されます。進捗カウンターを読むコンポーネントは、読むものをすべて（`step`、`fe`、`gen`、`decision_count`、`max_fe`、`ratio`）`reads`にも宣言します（例えば`reads = ("progress.max_fe", "progress.step")`）。ロールメソッドで宣言していない値を読むと`undeclared_access`コードの`ConfigurationError`になります。`create_runtime()`は最初の評価の前に、検出できる宣言の抜け、`check_problem()`の警告、その他の問題に依存する{term}`準備の警告 <preparation>`を通知します。列宣言の実行中に`rng`、`problem`、`progress`、`shared`、`archives`を読むと`declaration_reads_bound_name`になります。`@runtime_parameters`にも`@updates`にも宣言されていない設定でも、`SetParameter`または`pending`では変更できます。実行は構築子の引数からコンポーネントを作り直すため、構築子が復元しない状態は失われますが、宣言された共有値と宣言された手法のアーカイブは保たれます。宣言のない名前で`component.set_params(name=...)`を呼ぶと`parameter_not_settable`コードの`ConfigurationError`になり、結び付け済みコンポーネントの属性への直接代入は`component_write_needs_pending`で拒否されます。

コンポーネントがロールメソッドの中で設定を変えると通常の属性が変わります。ロールバック可能な変更を求める呼び出し側は、`pending`またはランタイムコマンドを使い、検証とコミットポイントでの記録を行います。

## 拡張点

必要な振る舞いを実装するロールの基底クラスを継承し、文書化されたメソッドを実装します。
新しい種類のコンポーネント基底クラスをライブラリ拡張として定義する場合だけ`register_role`を使います。通常のアプリケーションは既存のロールを使います。
置換と同時にPopulationの列を準備したり真の評価を要求したりする場合は、`ReplaceComponent`に`Transition`を渡します。

## 関連ページ

実行のライフサイクルとコミットポイントは[Runtime](runtime.md)、拡張手順は[フレームワーク拡張](extensions.md)を参照してください。
公開型のimport経路は[APIリファレンス](../api/index.md)で確認します。

## 参照

- {py:class}`saealib.component.Component`
- {py:class}`saealib.component.Role`
- {py:class}`saealib.component.RoleMethod`
- {py:class}`saealib.component.runtime_parameters`
- {py:func}`saealib.component.standalone`
