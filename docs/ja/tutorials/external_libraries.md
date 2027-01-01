---
primary_layer: layer3
page_type: guide
---

# 外部ライブラリの統合

`saealib`は、外部の機械学習ライブラリおよび進化計算ライブラリを、独自の抽象基底クラスの背後に薄くラップしたアダプタを提供します。

アダプタが翻訳するのは`Problem`/`Population`/`ctx`といった`saealib`側のデータ表現だけで、学習アルゴリズムや探索演算子そのものは外部ライブラリの実装をそのまま使います。

サロゲートモデル用にscikit-learn、XGBoost、LightGBM、PyTorchのアダプターを、進化計算ライブラリ用にpymooとDEAPのアダプターを実装しています。
DEAPアダプターは`sl.crossover.Deap`、`sl.mutation.Deap`、`sl.algorithm.DeapGenerateUpdate`で、`deap` extraに含まれます。
外部の進化計算ライブラリへのランタイム依存を取り除きたい場合は、{ref}`saealibネイティブなコードへの演算子の移植 <port-operators-to-native-saealib-code>`で、pymooやDEAP風の演算子をネイティブな`sl.crossover.Crossover`/`sl.mutation.Mutation`サブクラスとして書き直す方法を扱います。

:::{admonition} このページでできるようになること
:class: tip

このページを終えると、外部ライブラリの依存関係を導入し、saealibのアダプター経由でモデルや演算子を利用できます。
:::

ビルトインのモデルや演算子で足りる場合は[高レベルAPI](highlevel_api.md)を使い、独自実装へ移植する場合は[独自コンポーネント](custom_components.md)を参照してください。

## アダプター追加機能のインストール

各アダプタは、対応する`extra`を指定してインストールしたときだけ使えます。

```bash
pip install "saealib[sklearn]"
```

インストール方法とextra一覧の詳細は[インストール](../getting_started/installation.md)を参照してください。

対応する`extra`をインストールしていない状態でアダプタをインポートすると、`ImportError`になります。

## サロゲートアダプターを使う

各アダプタは`saealib`の`sl.surrogate.Surrogate`基底クラスを実装しており、組み込みの`sl.surrogate.RBF`と同じように`surrogate`引数へ渡せます。

| クラス | 対応する`extra` | ラップするモデル |
|--------|--------|--------|
| `sl.surrogate.SklearnGPR` | `sklearn` | ガウス過程回帰 |
| `sl.surrogate.SklearnRFR` | `sklearn` | ランダムフォレスト回帰 |
| `sl.surrogate.SklearnSVM` | `sklearn` | サポートベクター回帰 |
| `sl.surrogate.SklearnNN` | `sklearn` | 多層パーセプトロン |
| `sl.surrogate.SklearnXGB` | `xgboost` | XGBoost回帰 |
| `sl.surrogate.SklearnLGBM` | `lightgbm` | LightGBM回帰 |
| `sl.surrogate.Torch` | `torch` | 任意のPyTorch `nn.Module` |

コンストラクタへのキーワード引数は、そのまま対応するライブラリのモデルへ渡されます。

```python
import numpy as np
import saealib as sl
from saealib import minimize


def expensive_func(x):
    return np.sum(x**2)


DIM = 10

result = minimize(
    expensive_func,
    dim=DIM,
    lb=[-5.0] * DIM,
    ub=[5.0] * DIM,
    surrogate=sl.surrogate.SklearnGPR(),
    max_fe=300,
    seed=0,
)
```

`sl.surrogate.Surrogate`インスタンスを `minimize(..., surrogate=...)` に渡すと、内部で `sl.surrogate.manager.Local` にラップされます。

分類問題向けのアダプタ（実行可能性分類など）や、各アダプタの詳細な引数は[sl.surrogate.Surrogate](../concepts/surrogate_modeling/surrogate.md)を参照してください。

## pymooアダプターを使う

各アダプタは構築済みのpymooオブジェクトをラップし、対応する`saealib`の基底クラスを実装しているため、その基底クラスが期待される場所ならどこにでも渡せます。

| Class | ラップする対象 |
|--------|--------|
| `sl.crossover.Pymoo` | pymooの`sl.crossover.Crossover`（例：`SBX()`） |
| `sl.mutation.Pymoo` | pymooの`sl.mutation.Mutation`（例：`PM()`） |
| `sl.algorithm.Pymoo` | pymooの`sl.algorithm.Algorithm`（例：`NSGA2()`、`DE()`） |
| `PymooProblem` | pymooの`Problem`（ベンチマークや既存の研究コード） |

`sl.crossover.Pymoo`/`sl.mutation.Pymoo`は、そのまま`sl.algorithm.GA`に組み込めます。

```python
import numpy as np
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
import saealib as sl
from saealib import minimize


def expensive_func(x):
    return np.sum(x**2)


DIM = 10

result = minimize(
    expensive_func,
    dim=DIM,
    lb=[-5.0] * DIM,
    ub=[5.0] * DIM,
    algorithm=sl.algorithm.GA(
        crossover=sl.crossover.Pymoo(SBX(eta=15)),
        mutation=sl.mutation.Pymoo(PM(eta=20)),
        parent_selection=sl.parent_selection.Tournament(2),
        survivor_selection=sl.survivor_selection.Truncation(),
    ),
    surrogate="rbf",
    max_fe=300,
    seed=0,
)
```

`sl.algorithm.Pymoo`はpymooアルゴリズム全体の探索・生存選択ロジックをそのまま再利用し、`PymooProblem`は既存のpymoo問題定義をそのまま再利用します。

```python
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.problems import get_problem
from saealib import minimize, PymooProblem
import saealib as sl

problem = PymooProblem(get_problem("zdt1"))
result = minimize(
    problem,
    algorithm=sl.algorithm.Pymoo(NSGA2(pop_size=20)),
    strategy=sl.strategy.Direct(),
    max_fe=200,
    pop_size=20,
    seed=0,
)
```

`sl.algorithm.Pymoo`はエンジンモードで動作します。
ラップしたpymooアルゴリズムが自身の個体群と内部の生存選択状態を保持し、作業用Populationは基準となるデータではなく各世代後にそこから更新されます。ラップしたpymooアルゴリズムに設定した`seed`は、そのエンジンをsaealibの外で直接使う場合にだけ適用されます。アダプター内では、非公開の作業コピーの最初のsetupが、コンポーネントの位置ストリームから引いた1つの整数シードを受け取り、ラップしたエンジン自体は変更されません。実際の意味（実行の保存と再開には非対応、`n_offspring`は無視される、`sl.strategy.PreSelection`の部分的な`tell()`には明示的なオプトインが必要）については[sl.algorithm.Algorithm](../concepts/search_algorithms/algorithm.md)を参照してください。

## DEAPアダプターを使う

`sl.crossover.Deap`と`sl.mutation.Deap`は、DEAPの交叉関数と突然変異関数を`sl.crossover.Crossover`と`sl.mutation.Mutation`として利用します。
`sl.algorithm.DeapGenerateUpdate`は、`generate`と`update`を持つDEAPのStrategy（`deap.cma.Strategy`など）をアルゴリズムとして利用します。
`sl.algorithm.DeapGenerateUpdate`は制約なしの単目的問題のみをサポートし、`sl.crossover.Deap`と`sl.mutation.Deap`は固定長の数値列に対応します。
`sl.algorithm.DeapGenerateUpdate`は、各`generate`（反復を含む）呼び出しと`update`呼び出しの周囲で、Pythonの`random`とNumPyの旧来の大域乱数器の両方をコンポーネントのストリームから初期化し、戦略が例外を送出した場合も含めて終了後に復元します。このプロセス大域の差し替えは同一プロセス内の並行利用では安全ではありません。
`sl.crossover.Deap`と`sl.mutation.Deap`が初期化して復元するのはPythonの`random`だけなので、NumPyの大域乱数器を使う演算子は実行シードに従いません。
これらのアダプターには`deap` extraが必要です。

## 関連コンセプトと参考情報

- {py:class}`sl.surrogate.Surrogate`
- {py:class}`saealib.surrogate.SklearnGPR` / {py:class}`saealib.surrogate.SklearnRFR` / {py:class}`saealib.surrogate.SklearnSVM` / {py:class}`saealib.surrogate.SklearnNN`
- {py:class}`saealib.surrogate.SklearnXGB` / {py:class}`saealib.surrogate.SklearnLGBM`
- {py:class}`saealib.surrogate.Torch`
- {py:class}`saealib.crossover.Pymoo` / {py:class}`saealib.mutation.Pymoo`
- {py:class}`saealib.algorithm.Pymoo`
- {py:class}`saealib.PymooProblem`
- {py:class}`saealib.crossover.Deap` / {py:class}`saealib.mutation.Deap`
- {py:class}`saealib.algorithm.DeapGenerateUpdate`
- {py:func}`saealib.minimize`
