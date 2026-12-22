---
primary_layer: layer2
page_type: guide
---

# 再現性とチェックポイント

長時間実行する最適化を再現可能にし、現在のチェックポイント対応を示します。

:::{admonition} このページでできるようになること
:class: tip

このページを終えると、乱数シードで実行を再現でき、現在のチェックポイント境界を理解できます。
:::

高レベルAPIでの一回実行だけで足りる場合は[高レベルAPI](highlevel_api.md)を使い、実行状態を細かく構成する場合は[低レベルAPI](lowlevel_api.md)を参照してください。
このページでは、`Optimizer.create_runtime`による再現性と、実行の保存・再開の現在の対応を扱います。

## 乱数シードで実行を再現する

使用するコンポーネントを指定して`Optimizer`を作り、同じシードを`create_runtime(seed=...)`に渡します。
シードは実行に属します。環境、コンポーネント構成、同じ入力と乱数ストリームに対する決定的な戦略が同じであり、目的関数とその他の評価入力、結果の適用順序と適用のまとまり、終了条件の振る舞いが同じ場合、同じ構成のオプティマイザーから同じシードで作った2つのruntimeは同一の結果を返します。決定的な目的関数、直列評価、時間依存でない終了条件はこの条件を満たします。非同期評価の完了順、OSのスケジューリング、外部の非決定性、タイムアウトはシードで固定できません。現在のランタイムは非同期結果の適用順序とまとまりを記録・再生しません。

```python
import numpy as np
from saealib import (
    CrossoverBLXAlpha,
    GA,
    GaussianKernel,
    IndividualBasedStrategy,
    LHSInitializer,
    LocalSurrogateManager,
    MeanPrediction,
    MutationUniform,
    Optimizer,
    Problem,
    RBFSurrogate,
    SequentialSelection,
    TruncationSelection,
    max_fe,
)


def expensive_func(x):
    return np.sum(x**2)


DIM = 10
SEED = 0

problem = Problem(
    func=expensive_func,
    dim=DIM,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-5.0] * DIM,
    ub=[5.0] * DIM,
)


def build_optimizer(max_fe_value):
    algorithm = GA(
        crossover=CrossoverBLXAlpha(0.7, 0.4),
        mutation=MutationUniform(0.3),
        parent_selection=SequentialSelection(),
        survivor_selection=TruncationSelection(),
    )
    manager = LocalSurrogateManager(RBFSurrogate(kernel=GaussianKernel()))
    strategy = IndividualBasedStrategy(
        evaluation_ratio=0.1,
        algorithm=algorithm,
        surrogate_manager=manager,
        acquisition=MeanPrediction(),
    )
    return Optimizer(
        problem,
        strategy=strategy,
        initializer=LHSInitializer(
            n_init_archive=5 * DIM, n_init_population=4 * DIM, seed=SEED
        ),
        termination=max_fe(max_fe_value),
    )


def run_once(max_fe_value):
    with build_optimizer(max_fe_value).create_runtime(seed=SEED) as runtime:
        runtime.run()
        return runtime.result()


result1 = run_once(100)
result2 = run_once(100)
print(np.allclose(result1.x, result2.x), result1.fe, result2.fe)
```

再現性を保つには、実行ごとに同じ構成で`SurrogateManager`と`AcquisitionFunction`を作り直し、同じシードを`create_runtime`に渡します。`ParEGOAcquisition`/`EHVIAcquisition`のコンストラクタ`rng`と、ラップしたpymooエンジンに設定した`seed`はsaealibの実行外でだけ適用されます。実行内ではコンポーネントの位置ストリームが乱数を供給します。
`LocalSurrogateManager`はacquisition関数を受け取らないため、`Optimizer`または戦略の`acquisition`引数として別に渡します。

## このバージョンのチェックポイント対応

現在のランタイムは実行の保存と再開に対応していません。
`CheckpointCallback`は互換性のために公開されていますが、構築すると`ConfigurationError`を送出します。また`OptimizationState`には`save`や`load`メソッドがありません。
`Optimizer`にも`run_from`や`checkpoint_path`引数はありません。

同じ構成で実験を再実行するには、同じコンポーネント設定で`Optimizer`を作り直し、上記のように同じシードで新しいruntimeを作ります。
実行中に記録した`Result.history_series()`やHistoryチャンネルは完了した実行の解析に利用できますが、再開用の形式ではありません。

## 関連するConceptとReference

- {py:class}`saealib.Optimizer`
- {py:class}`saealib.Runtime`
- {py:class}`saealib.OptimizationState`
- {py:class}`saealib.Result`
- {py:class}`saealib.CheckpointCallback`
- {py:func}`saealib.minimize`
