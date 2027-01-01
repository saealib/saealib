---
primary_layer: layer2
page_type: concept
---

# Population

`Population`は、個体と評価結果を扱うドメインデータ構造です。
旧来のベクトル経路では、`x`、`f`、`g`、`cv`列を持つ構造化配列です。
現在のグラフネイティブ経路では、`GenomeBatch`と`SearchSpace`が個体の{term}`表現 <representation>`を定義し、`Population.x`は可能な場合にだけ利用できる互換性ビューです。

`sl.initializer.Initializer` はProblemのSearchSpaceから{term}`Genome <genome>`を生成し、候補IDとともに状態やArchiveへ登録します。
したがって、すべてのProblemを浮動小数点の `x` 配列へ変換できるとは限りません。

## Populationの役割

`Population`は、Genome、目的値、制約値、制約違反、Algorithm固有の補助属性を保持します。
Genomeは、`DenseVectorBatch`、`ObjectBatch`、`PermutationBatch`などの`GenomeBatch`実装で表現できます。
値を安全に数値ベクトルとして取得できるGenomeでは、`x`から数値ビューの値を参照できます。
`Population`のコンストラクタでは、数値ビューサービスを`dense_numeric_view`引数に指定します。
`dense_view`は`dense_numeric_view`の非推奨エイリアスであり、指定すると`DeprecationWarning`が出力されます。

`Population.genomes`は、実行中のPopulationのGenome格納領域から借用する読み取り専用ビューであり、不変スナップショットではありません。
`update_array`など後続のPopulation操作はその格納領域をインプレースで更新できるため、既存の`genomes`ビューから観測される内容も変化する場合があります。

`Population` は通常インスタンスとして使い、独自の個体管理が必要な場合だけサブクラス化します。

属性スキーマは `PopulationAttribute(name, dtype, shape, default)` のリストで定義します。
旧来のベクトル経路では `x`、`f`、`g`、`cv` と、`sl.algorithm.Algorithm.get_required_attrs(problem)` が返す補助属性をこのスキーマへ追加します。
`get_required_attrs` の既定は空です。アルゴリズムが固有の状態を個体群に格納するときだけ属性を宣言します。
Genome-native経路では、GenomeBatchとSearchSpaceの契約が表現の構造を担い、列スキーマだけで個体を表しません。

## Populationが保持するもの

| メソッド | 役割 |
|---|---|
| `get_array(key)` | 属性の生配列を取得する。書き込み禁止のviewを返す |
| `update_array(key, value)` | 属性配列を一括更新する |
| `get(key, default=None)` | 存在しない属性なら`default`を返す、安全な取得 |
| `append(element=None, **kwargs)` | 個体を1件追加する |
| `extend(other)` | 別の`Population`またはdictから個体群をまとめて追加する |
| `extract(indices)` | インデックス配列、boolマスク、スライスで部分集合を新しい`Population`として取り出す。boolマスクは有効な行ごとに1要素必要 |
| `truncate(new_size)` / `delete(index)` / `clear()` | サイズ変更と削除 |
| `reorder(order)` / `argsort(name, reverse=False)` | 並べ替え |
| `empty_like(capacity=None)` | 同じスキーマの空`Population`を作る |
| `set_cache(key, value)` / `get_cache(key)` | 計算結果をPopulation変更まで有効なキャッシュとして保持する |
| `add_columns(specs)` | 列を追加し、既存の行を各定義の既定値で埋める。等しい定義の既存列は変更しない |
| `drop_columns(names)` | 列を削除し、削除した名前を返す。予約列は拒否し、使用中の部品が要求する列は検査しない |
| `pop[i]` / `pop[a:b]` | 単一intなら`Individual`を、sliceなら部分集合の`Population`を返す |
| `len(pop)` | 個体数 |

`objective_source`は個体群とアーカイブが持つ`uint8`列です。値はその行の目的値の出所を表します。`0`は真の評価、`1`はサロゲート予測、`2`は利用できる{term}`観測 <observation>`がなかったときに使う補完値（固有のコードを持たない{term}`フィードバック <feedback>`元にも使う）、`255`は不明または未記録の出所です。`Result.population`は{term}`公開 <publication>`された読み取り専用の個体群なので、`result.population.get_array("objective_source")`でその行のコードを読めます。

PopulationとArchiveには真偽値の`in_bounds`列もあります。受け取る最適化の探索範囲に対して各行を判定し、行の到着時、点の移住時、範囲の変更時に判定し直します。移住した行は送り元の候補IDを保って受け手のPopulationに入り、受け手に同じ点があれば受け手の行を残し、送り元IDを別名として記録します。`resolve(ids)`は候補IDごとに残っている行IDを返し、この別名と再評価の別名をたどります。mainとParetoのArchiveには真の評価だけが入り、予測された行はPopulationだけに残ります。名前付きアーカイブは`main`、`pareto`、`evaluations`と手法が持つアーカイブを加えます。`evaluations`は失敗した行を含むすべての評価を残し、手法のアーカイブは写した独立の行を持ち、予測を含む任意の`objective_source`を保持できます。各最適化、島、別の写しは自分の手法アーカイブを持ちます。候補IDは実行に1つの番号係が振り、実行の外から来た行には新しいIDを振ります。別の実行に属する行は`ReplaceInPopulation`が拒否します。`extract()`や`empty_like()`で作った写しと、外側の結果のためにまとめたArchiveは、元の集まりの別名を保ちます。まとめた答えは点ごとに1行だけを持ち、重複した行IDを受け手に残った行へ対応づけます。移住した行の`cv`は、受け手の制約と違反集約で`g`と`x`から計算し直します。

`set_cache`/`get_cache`によるキャッシュは、`append`/`delete`/`update_array`/`add_columns`/`drop_columns`など個体群を変更する操作を呼ぶたびに自動的に無効化されます。
`drop_columns`は、設計変数・目的関数・制約・制約違反・候補ID・目的値の出所・`in_bounds`の各列を残し、アーカイブでは`key_attr`列と`append`ポリシーのアーカイブの観測列も残します。これらを削除しようとすると`ValidationError`を送出します。使用中の部品が要求する列を削除すると、その列を読む次の`ask`または`tell`が`KeyError`で失敗します。`append`や`truncate`と同じく、どちらの操作も有効な`Individual`ビューを無効化し、同じ個体群の並行変更は未対応です。
`extend()`に`genome`または`genomes`を含む列マッピングを渡すと、行数はそのゲノムから数え、長さの異なる列は`ValidationError`になります。

[sl.comparator.NSGA2](../problem_and_ranking/comparators.md)がフロント分割と混雑度距離の計算結果を世代内で使い回す際に、この仕組みを利用しています。

```python
import saealib as sl
import numpy as np

attrs = [
    sl.PopulationAttribute("x", np.float64, (2,)),
    sl.PopulationAttribute("f", np.float64, (1,)),
    sl.PopulationAttribute("cv", np.float64, ()),
]
pop = sl.Population(attrs, init_capacity=4)
pop.append(x=np.array([0.1, 0.2]), f=np.array([1.0]), cv=0.0)
pop.append(x=np.array([0.3, 0.4]), f=np.array([2.0]), cv=0.0)

pop.x  # design-variable array with shape (2, 2)
pop[0]  # an Individual view of the first individual
pop[0:1]  # a Population containing only the first individual
```

### Individual

`Individual`は`pop[i]`で得られる、単一個体への軽量なビューです。
実データを複製せず、参照元の`Population`と自分のインデックスだけを保持します。

`get_readonly_value(key)`/`update_value(key, value)`で値の読み書きができるほか、`ind.x`/`ind.f = ...`のような属性アクセスでも同じ読み書きができます。
参照元の`Population`の構造（個体数や並び順）が変わった後に古い`Individual`を使うと、無効な参照として例外になります。

## 不変条件

個体属性の配列は同じ個体数とスキーマを共有し、変更操作はキャッシュを無効化します。行数やスキーマが一致しないまま更新すると、個体と評価結果の対応が壊れます。

## Archive

`Archive`は、`ArchiveMixin`を`Population`にミックスインした具象クラスで、評価済み解を重複なく蓄積する目的で使います。

`add(element, **kwargs)`は`append`とほぼ同じ引数を取りますが、重複解を無視する点が異なります。実行がすでにアーカイブにある点とまったく同じ点の真の評価を追加し、その`f`または`g`が保存値と異なる場合、実行ごとに1回`RuntimeWarning`を送出します。アーカイブの許容差の内側で一致しただけの別の点では警告しません。アーカイブと`result()`は最初の値を保持します。
重複判定に使う属性は`key_attr`引数（既定`"x"`）で指定し、`atol`/`rtol`で許容誤差を調整します。
`get_knn(x, k)`はkd-tree（初回呼び出し時に遅延構築される）による近傍検索を、問題の単位で行います。[sl.surrogate.manager.Local](../surrogate_modeling/surrogate_manager.md)の既定`training_set`は、変数を[変換しない](../surrogate_modeling/transforms.md)ときにこれを使います。

```python
import saealib as sl

arc = sl.Archive(attrs, init_capacity=4, key_attr="x")
arc.add(x=np.array([0.1, 0.2]), f=np.array([1.0]), cv=0.0)
arc.add(
    x=np.array([0.1, 0.2]), f=np.array([1.0]), cv=0.0
)  # the duplicate solution is ignored
idx, dist = arc.get_knn(np.array([0.1, 0.2]), k=1)
```

## ParetoArchive

`ParetoArchive`は、`ParetoMixin`を`Population`にミックスインした具象クラスで、非優越解集合を常時維持します。

実行中の`pareto_archive`は、メインアーカイブの非劣解の行を記録します。同じ点は1回だけ現れ、目的値が等しい異なる点は両方残ります。最終的な答えには`result.front()`を使ってください。

新規解を追加するたびに、その解に支配される既存解を削除し、新規解自体が既存解に支配されている場合はその新規解を破棄します。
`f`にNaNを含む行は格納されず、`add`は`-1`を返します。無限大の目的値は値として格納され、そのまま順位付けに使われます。
支配関係の判定は実行可能性優先方式で行われます。
実行可能解は常に実行不可能解を支配し、両方が実行可能な場合にのみ[sl.comparator.dominator.Dominator](../problem_and_ranking/dominance.md)の`dominates`が使われます。
アーカイブがProblemの制約を`constraints`引数で受け取り、行が`g`列を持つ場合、実行可能性は制約定義から決まります。制約ごとの違反量が許容幅の内側ですべて0の行が実行可能であり、`Result`や履歴と同じ判定です。
`Optimizer`はアルゴリズム経由でProblemの制約を渡してアーカイブを作り、checkpointからの復元でも同じ制約を渡します。

`dominator`引数で支配関係の定義を差し替えられます。
制約または`g`列が無い場合、実行可能性は`cv <= eps_cv`にフォールバックします。`eps_cv`の既定値は`0.0`で、実行可能な解だけが0になる集約に対しては制約による判定と一致します。
探索中のε緩和はcomparatorが持ち、アーカイブには書き込まれません。

## Populationの拡張

`ArchiveMixin`/`ParetoMixin`は、`Population`のサブクラスに多重継承でミックスインするという前提で設計されています。
独自の個体群管理ロジックが必要な場合、これらのMixinを組み合わせた新しいクラス（`class MyArchive(ArchiveMixin, Population): ...`）を定義できます。


## 関連コンポーネント

- [sl.initializer.Initializer](../execution_and_evaluation/initialization.md)：`Population`/`Archive`/`ParetoArchive`を実行開始時に構築する
- [OptimizationState](optimization_state.md)：構築後の`Population`/`Archive`/`ParetoArchive`を保持する状態オブジェクト
- [sl.algorithm.Algorithm](../search_algorithms/algorithm.md)：作業用Populationと`FeedbackResult`を消費する
- [sl.comparator.Comparator](../problem_and_ranking/comparators.md)：`set_cache`/`get_cache`によるソート結果の使い回し
- [Dominance](../problem_and_ranking/dominance.md)：`ParetoArchive`が非優越解判定に使う`sl.comparator.dominator.Dominator`
- [sl.surrogate.manager.SurrogateManager](../surrogate_modeling/surrogate_manager.md)：アーカイブからの局所学習データの収集

## 参照

- {py:class}`saealib.Population`
- {py:class}`saealib.Individual`
- {py:class}`saealib.PopulationAttribute`
- {py:class}`saealib.Archive`
- {py:class}`saealib.core.ArchiveMixin`
- {py:class}`saealib.ParetoArchive`
- {py:class}`saealib.core.ParetoMixin`
