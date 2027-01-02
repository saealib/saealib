---
primary_layer: layer1
---

# インストール

## 動作要件
- Python 3.11–3.15 対応

依存パッケージの正確なバージョンは[pyproject.toml](https://github.com/saealib/saealib/blob/main/pyproject.toml)を参照してください。

## ベータ版のインストール

現在のベータ`0.2.0b1`はプレリリースとして公開されています。新しい環境では、まずこのベータをバージョン固定でインストールします。バージョンを固定すれば`--pre`なしで入り、最小の依存関係のみインストールします。
```bash
pip install "saealib==0.2.0b1"
```
バージョンを固定せずに`pip install --pre saealib`を実行すると最新のプレリリースが入りますが、`--pre`は依存関係のプレリリースも許可します。執筆時点では安定版の`scipy 1.18.1`ではなく`scipy 2.0.0rc1`が選ばれました。
すべての依存関係をフルインストールする場合は次のように行います。
```bash
pip install "saealib[all]==0.2.0b1"
```
0.1.0がすでにインストールされている場合はアップグレードします。`--pre`を付けただけの`pip install --pre saealib`は、すでに要件を満たす0.1.0を残すことがあります。
```bash
pip install --upgrade "saealib==0.2.0b1"
# 最新の対象プレリリースを追う場合（依存関係のプレリリースも許可されます）
pip install --upgrade --pre saealib
```
新しい環境で`--pre`を付けない`pip install saealib`を実行すると、最新の安定版（0.1.0）がインストールされ、このベータはインストールされません。
オプションの指定については[こちら](#install-options)を参照してください。

:::{warning}
このベータの公開名とAPIはベータリリース間で変わる可能性があります。Fidelityプランナー（`sl.evaluation_planner.Fidelity`と`sl.evaluation_planner.FidelityPromotion`）は実行前に拒否され、実行の保存と再開には対応していません。`saealib --help`に表示されるのは`run`だけで、`saealib resume --run ...`を直接実行した場合は同じメッセージで拒否されます。`max_fe`は開始したステップが超えることのある緩い上限で、`Problem.hard_max_fe`は決して超えない厳密な上限です。
:::

## バージョンの指定
バージョンの指定は次のように行います。
```bash
pip install "saealib==X.Y.Z"
# example for this beta:
pip install "saealib==0.2.0b1"
```
最新のプレリリースバージョンは次のように指定します。古いバージョンがすでにインストールされている場合は、どちらのコマンドにも`--upgrade`を付けます。バージョンを固定しない`--pre`は、`scipy 2.0.0rc1`のような依存関係のプレリリースも許可します。
```bash
pip install --pre saealib
```

(install-options)=
## オプションの指定
一部のパッケージは依存関係を追加することで有効になります。依存関係のインストールは次のようにオプションを指定することで同時にインストールできます。
```bash
pip install "saealib[opt1,opt2,...]==0.2.0b1"
# example:
pip install "saealib[sklearn,parallel]==0.2.0b1"
```
すべての依存関係をインストールする場合は次のように指定します。
```bash
pip install "saealib[all]==0.2.0b1"
```
すべてのオプションは次の表に示す通りです。
| オプション | 追加される機能 |
|---|---|
| `sklearn` | scikit-learnベースのサロゲートモデル |
| `xgboost` | XGBoostサロゲートモデル |
| `lightgbm` | LightGBMサロゲートモデル |
| `torch` | PyTorchベースのコンポーネント |
| `pymoo` | `sl.crossover.Pymoo`/`sl.mutation.Pymoo`/`sl.algorithm.Pymoo`/`PymooProblem`アダプタ |
| `parallel` | joblibによる並列評価 |
| `deap` | DEAPのアルゴリズム・オペレータアダプタ |
| `viz` | Matplotlibによる結果・履歴のプロット |
| `tqdm` | 実験スイープ向けのtqdmプログレスバー |
| `rich` | 実験スイープ向けのRichプログレスバー |
| `hdf5` | h5pyによるHDF5形式の試行結果の保存と読み込み |
| `all` | 上記すべてのオプション依存 |

Python 3.15向けのh5pyホイールがまだないため、Python 3.15では`hdf5`オプションはh5pyをインストールしません。

## 例で使う追加パッケージ

`sl.surrogate.SklearnGPR`を使う例（EGO、GP-UCB、MaxUnc）では`sklearn`追加機能が必要です（`pip install "saealib[sklearn]==0.2.0b1"`）。
`examples/`の中で`opfunu`をimportする例（`sample_custom_evaluator.py`、`sample_initial_evaluation_callbacks.py`、`sample_saga_rbf_gb.py`、`sample_saga_rbf_ib.py`、`sample_saga_rbf_novelty_ensemble.py`、`sample_saga_rbf_ps.py`）では`opfunu>=1.2.0`が必要です。
`opfunu`は`pyproject.toml`の開発用の依存関係で、`all`を含むどの追加機能でもインストールされません。その環境に`opfunu`を別途インストールしてください。

## インストールの確認
インストールが完了したら、次のコマンドでバージョンを確認できます。
```bash
python -c "import saealib; print(saealib.__version__)"
```

:::{seealso}
ソースからの開発用インストールについては[CONTRIBUTING.md](https://github.com/saealib/saealib/blob/main/CONTRIBUTING.md)を参照してください。
:::
