---
primary_layer: layer3
related_layers: [layer2, layer4]
page_type: guide
---

# 既存の契約に独自Componentを追加する

前提は、既存のコンポーネントロールに収まる差し替えを実装することです。
:::{admonition} このページでできるようになること
:class: tip

このページを終えると、拡張点を選び、最小の契約を確認し、登録してテストできます。
:::

[拡張ガイドライン](../concepts/extension_guidelines.md)で拡張点の分類を確認します。新しいコントローラーや置換時の振る舞いが必要な場合は、[フレームワーク拡張](../framework/extensions.md)へ進みます。

importの方針は[Canonical Imports](../api/imports.md)にまとめています。

## 拡張点を選ぶ

ビルトインコンポーネントの設定変更で足りるなら、[ビルトインコンポーネントの差し替え](component_swap.md)または[Hook](interface_hooks.md)を使います。新しい探索、予測、評価、生成ロジックが必要な場合は、対応するロールを持つコンポーネントを選びます。

| 変更 | 拡張点 | 最小実装境界 |
|---|---|---|
| 候補を生成し、作業用Populationを更新する | `sl.algorithm.Algorithm` | `ask(population, archive, *, n_offspring, comparator)`と`tell(population, offspring, feedback, *, comparator)` |
| 予測値を候補スコアへ変換する | `sl.acquisition.AcquisitionFunction` | `accepts`、`quantities`、`requires_uncertainty`、および`prepare()`と`evaluate()`、または`sl.acquisition.PointwiseAcquisition.compute_reference()`と`score()` |
| 予測モデル | `sl.surrogate.Surrogate` | `fit()`と`SurrogatePrediction`を返す`predict()` |
| 学習データ | `sl.surrogate.training_set.TrainingSet` | `train_y`の中身を示す`target_kind`と、`TrainingData`を返す`build()` |
| 評価バックエンド | `sl.evaluator.Evaluator` | `evaluate_batch(x, problem) -> EvaluationResult` |
| 違反量を`cv`へ集約する | `sl.problem.ViolationAggregator` | `aggregate(violations, x, g)` |
| 境界切り詰めと丸めの前の候補修復 | `sl.repair.Repair` | `repair(x, *, constraints, lb, ub)` |
| ステップの提案と結果適用 | `sl.strategy.OptimizationStrategy` | `Proposal`を返す`propose()`と作業用Populationを更新する`apply_results()` |
| ステップ0の初期候補 | `sl.initializer.Initializer` | `initial_candidates(population, archive, *, limit) -> Population` |
| 実行時の判断規則 | `sl.controller.Controller` | `SetParameter`/`ReplaceComponent`コマンドを返す`decide(observation)` |

各ロールで必要なメソッドは、[Algorithmの概念](../concepts/search_algorithms/algorithm.md)、[Surrogateの概念](../concepts/surrogate_modeling/surrogate.md)、[Acquisitionの概念](../concepts/surrogate_modeling/acquisition_functions.md)、[Strategyの概念](../concepts/execution_and_evaluation/strategies.md)、[Evaluationリファレンス](../api/evaluation.md)で確認します。似た名前でも契約が同じとは限らないため、境界を確認せずに別コンポーネントのメソッドを再利用してはいけません。

## 最小の契約を確認する

実装前に、基底クラスのメソッドと実行時に参照される属性を確認します。
`sl.algorithm.Algorithm.ask()`は作業用PopulationとArchiveを受け取り候補の`Population`を返し、`tell()`は`offspring`と`FeedbackResult`から作業用Populationを直接更新します。
`sl.surrogate.Surrogate`は配列を受け取り、`PredictedQuantity`を持つ`SurrogatePrediction`を返します。
`sl.evaluator.Evaluator.evaluate_batch(x, problem)`はリクエスト順の`EvaluationResult`を返します。候補IDはランタイムがリクエストに割り当て、結果の`candidate_ids`を指定する場合はリクエストの候補IDと順序どおりに一致しなければなりません。

コンポーネントは`Component`を継承します。実行が予約済みの`rng`と`problem`を結び付け、`pending`はコミットポイントまで保留する変更に使います。
コンポーネントは`Optimizer`コンストラクタ引数で渡すか、実行時に`ReplaceComponent`で置き換えます。
0.1.0のコンポーネントを移植する場合、0.1.0のロールのシグネチャと0.2.0b1での置き換えは{ref}`ロールメソッドの引数 <role-method-arguments>`にあります。初期化器は`initial_candidates(...)`を実装します。0.1.0の古い`initialize(self, provider, problem)`フックだけを定義した初期化器は動作せず、置き換え先を示す`NotImplementedError`になります。

「引数が渡されなかった」ことを表す既定値には、`object()`ではなく`None`か`enum`のメンバーを使います。詳しくは[Component](../framework/component.md)の「構築時と利用時」を参照してください。

## Evaluatorを拡張する

この例は評価処理を独自の同期Evaluatorに置き換えます。実装境界は`evaluate_batch(x, problem) -> EvaluationResult`です。

```python
import numpy as np
import saealib as sl


class BatchSphereEvaluator(sl.evaluator.Evaluator):
    def evaluate_batch(self, x, problem):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        values = np.sum(x**2, axis=1)
        return sl.evaluator.EvaluationResult(
            f=values[:, None],
            g=np.empty((len(x), 0)),
        )
```

独自Evaluatorは`Optimizer.create_runtime(evaluator=...)`に渡します。
`EvaluationResult`が持つのは生の`f`と`g`だけで、`cv`フィールドはありません。`cv`は実行側が最適化の違反集約を使って導出します。
`EvaluationResult`は行数と配列形状を検証します。
ベクトルでないGenomeでは、評価関数に渡すpayloadを`EvaluationAdapter`で定義します。

## 登録または組み込む

コンポーネントのインスタンスは`Optimizer`コンストラクタ（`algorithm=`、`surrogate=`、`acquisition=`、`initializer=`、`strategy=`、`termination=`、`comparator=`、`repair=`、`violation_aggregator=`）または`create_runtime(evaluator=...)`へ直接渡します。
設定ファイルやプリセットが名前でクラスを構築する場合だけ、`@register()`を追加してRegistryに登録します。

```python
import saealib as sl
import numpy as np


@sl.register()
class NamedBatchSphereEvaluator(BatchSphereEvaluator):
    pass


problem = sl.Problem(
    lambda x: np.sum(x**2),
    dim=3,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-5.0] * 3,
    ub=[5.0] * 3,
)
optimizer = sl.Optimizer(problem, termination=sl.max_fe(12))
with optimizer.create_runtime(
    seed=0, evaluator=NamedBatchSphereEvaluator()
) as runtime:
    runtime.run()
    result = runtime.result()
print(result.fe)
```

独自Evaluatorが評価処理を置き換えるか呼び出す場合を除き、`Problem`の目的関数は`Problem.evaluate_batch`で評価されます。
構成は`optimizer.validate()`で検証し、すべての所見は`optimizer.diagnose()`で確認します。

## 最小テストを置く

まず`evaluate_batch()`が返す形状と値を固定した小さな単体テストを書きます。
次に`Optimizer.create_runtime(evaluator=...)`で短い最適化を実行し、検証と実行経路を確認します。
抽象基底クラスの一覧化や実行フレームワークの変更はこのガイドの範囲外です。対応するAPIリファレンスまたはフレームワーク拡張のドキュメントを参照してください。

(port-operators-to-native-saealib-code)=
## 外部OperatorをnativeなComponentへ移植する

[pymooアダプター](external_libraries.md)で外部演算子をラップすると、そのライブラリへのランタイム依存が残ります。pymooアダプターは`sl.algorithm.GA`の既定バッチモードで個体群単位のベクトル化を維持し、ラップした演算子をバッチ全体またはゲート済み部分集合に対して一度だけ呼び出すため、要素ごとの呼び出しオーバーヘッドをなくす目的だけなら通常は移植不要です。ランタイム依存をなくしたい場合や、ソフトウェア論文向けにロジックをsaealibネイティブコードとして直接監査・引用可能にしたい場合に演算子を移植します。中核のロジックは通常変わらず、主な変更は必要に応じた配列形状の調整とsaealibのRNGの使用です。

移植時に間違えやすい点は、個体レベルの確率ゲートを置く場所です。saealibの`sl.algorithm.GA`は`sl.crossover.Crossover.prob`を自ら判定し、ゲートを通過した親グループだけを`crossover_batch()`へ渡します。一方、`sl.mutation.Mutation.mutate_batch()`は行ごとに1つの`self.prob`ゲートを抽選し、通過しなかった行を変更せずに残す必要があります。pymooの組み込みMutationもDEAPの`toolbox.mutate()`（`algorithms.varAnd`の`mutpb`によって外部でゲートされます）もゲートを演算子の外に置くため、移植後のMutationには元のコードになかったゲート配列が通常必要です。

### pymooから移植する

独自のpymoo `sl.mutation.Mutation`は通常、batch全体の`X`（形状`(n_individuals, dim)`）に対してベクトル化します。

```python
import numpy as np
from pymoo.core.mutation import Mutation as PymooMutationBase


class MyPymooMutation(PymooMutationBase):
    def __init__(self, sigma=1.0):
        super().__init__()
        self.sigma = sigma

    def _do(self, problem, X, random_state=None, **kwargs):
        rng = random_state if random_state is not None else np.random.default_rng()
        Xp = X.copy()
        mask = rng.random(Xp.shape) < 0.5
        Xp[mask] += rng.normal(0, self.sigma, size=Xp.shape)[mask]
        return Xp
```

nativeなsaealib `sl.mutation.Mutation`へ移植しても、batch軸は維持されます。`_do()`本体は`mutate_batch()`へほぼそのまま対応し、主な追加はsaealibの行ごとの`prob`ゲートです。

```python
import numpy as np
import saealib as sl


class MyMutation(sl.mutation.Mutation):
    def __init__(self, prob=1.0, *, sigma=1.0, prob_var=0.5):
        self.prob = prob
        self.sigma = sigma
        self.prob_var = prob_var

    def mutate_batch(self, candidates_batch, mutate_range, rng=None):
        rng = rng if rng is not None else self.rng
        candidates_batch = np.asarray(candidates_batch, dtype=float)
        n, dim = candidates_batch.shape
        gate = rng.random(n) < self.prob
        result = candidates_batch.copy()
        if not np.any(gate):
            return result

        selected = result[gate]
        mask = rng.random((len(selected), dim)) < self.prob_var
        noise = rng.normal(0, self.sigma, size=selected.shape)
        selected[mask] += noise[mask]
        result[gate] = selected
        return result
```

### DEAPから移植する

DEAPのOperatorは一度に1個体または1組の親を処理するため、nativeなsaealibへの移植では先頭にbatch軸を追加し、その軸に沿ってベクトル化する必要があります。独自の交叉は次のようになります。

```python
import random


def my_cx(ind1, ind2, swap_rate=0.5):
    for i in range(len(ind1)):
        if random.random() < swap_rate:
            ind1[i], ind2[i] = ind2[i], ind1[i]
    return ind1, ind2
```

親の組と次元の両方に対してベクトル化することで、nativeな`sl.crossover.Crossover`になります。また、`random.random()`をsaealibから渡される`rng`に置き換え、DEAPが暗黙に持つグローバルRNG状態を、実行ごとのsaealibの`np.random.Generator`（`optimizer.create_runtime(seed=...)`で再現可能）に置き換えます。

```python
import numpy as np
import saealib as sl


class MyCrossover(sl.crossover.Crossover):
    def __init__(self, prob, swap_rate=0.5):
        self.prob = prob
        self.swap_rate = swap_rate

    def crossover_batch(self, parents_batch, bounds=None, rng=None):
        rng = rng if rng is not None else self.rng
        n_pair, _, dim = parents_batch.shape
        p1, p2 = parents_batch[:, 0, :], parents_batch[:, 1, :]
        mask = rng.random((n_pair, dim)) < self.swap_rate
        c1 = np.where(mask, p2, p1)
        c2 = np.where(mask, p1, p2)
        return np.stack((c1, c2), axis=1)
```

`toolbox.mate`は`varAnd`の`cxpb`によって外部からゲートされ、saealibの`sl.algorithm.GA`と一致するため、突然変異とは異なり、ここで追加のゲートは不要です。

### AlgorithmとProblemの移植

検索アルゴリズム全体（生存選択、アーカイブ管理、DEのようなインデックスに結び付いた状態）の移植は、同じ意味で機械的な書き換えではありません。`sl.algorithm.Algorithm.ask()`/`tell()`をゼロから再実装することになります。pymooでは、[外部ライブラリとの連携](external_libraries.md)で説明しているエンジンモードの`sl.algorithm.Pymoo`アダプターが書き換えなしで対応します。他のライブラリについては、ネイティブな`sl.algorithm.Algorithm`サブクラスに必要な実装を[sl.algorithm.Algorithm](../concepts/search_algorithms/algorithm.md)で確認してください。

## コンポーネントの責務を分ける

既存のロールを拡張する場合は、担当する責務と状態の境界を先に決めます。

| Component | 主な責務 | 状態境界 |
|---|---|---|
| `sl.algorithm.Algorithm` | 候補を生成し、作業用Populationを更新する | 作業用`Population`/`Archive`、`FeedbackResult` |
| Operator | 交叉、突然変異、親選択、生存選択 | Algorithmから渡される候補配列とRNG |
| `sl.surrogate.Surrogate` | 予測モデルでfit/predictする | Archiveからの学習配列と`SurrogatePrediction` |
| `sl.strategy.OptimizationStrategy` | 提案、評価計画、結果適用 | `Proposal`と`ProposalResults`、作業コレクション |
| `sl.evaluator.Evaluator` | 候補を評価する | `EvaluationRequest`と生の`f`・`g`を持つ`EvaluationResult` |
| `sl.repair.Repair` | 境界切り詰めと丸めの前に1候補を修復する | 1つの解と問題の制約・境界 |
| `sl.problem.ViolationAggregator` | 制約値から行ごとの`cv`を導出する | 行ごとの`(violations, x, g)`配列 |
| `sl.initializer.Initializer` | ステップ0の候補行を提案する | 候補`Population`行と`Progress` |

各コンポーネントを実装する前に、対応するConceptページでロールと組み込み実装を確認します。`sl.algorithm.Algorithm.ask()`/`tell()`、`sl.strategy.OptimizationStrategy.propose()`/`apply_results()`、`sl.evaluator.Evaluator.evaluate_batch()`は異なる境界です。自作のAlgorithm、Evaluator、Repair、違反集約は実行側の内部関数を呼ぶ必要がなく、実行側が文書化された境界で呼び出します。

## 実装と検証

1. `Problem`と`SearchSpace`が返すデータ形式を確認します。
2. 公開名前空間から依存コンポーネントを取得します。
3. 公開済みコレクションを変更せずにロールメソッドを実装します。
4. `Optimizer`コンストラクタで組み合わせるか、子を`ReplaceComponent`で置き換えます。
5. Feedbackの候補ID、評価の出所、`optimizer.validate()`と`optimizer.diagnose()`による検証を確認します。

詳細は[sl.algorithm.Algorithm](../concepts/search_algorithms/algorithm.md)、[sl.strategy.OptimizationStrategy](../concepts/execution_and_evaluation/strategies.md)、[Runtime](../framework/runtime.md)を参照してください。

## 関連するConceptとReference

- [Evaluatorの概念](../concepts/execution_and_evaluation/evaluation.md)
- [拡張ガイドライン](../concepts/extension_guidelines.md)
- [フレームワーク拡張](../framework/extensions.md)
- [Evaluationリファレンス](../api/evaluation.md)
- {py:class}`sl.crossover.Crossover`
- {py:class}`sl.mutation.Mutation`
