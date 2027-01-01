---
primary_layer: layer2
page_type: guide
---

# 進捗のログ記録

標準の`logging`モジュールで最適化の進捗を記録します。

:::{admonition} このページでできるようになること
:class: tip

このページを終えると、Python標準の`logging`モジュールで進捗、警告、独自イベントを記録できるようになります。
:::

基本的な最適化の実行は[高レベルAPI](highlevel_api.md)を使い、世代単位の構成まで調整する場合は[低レベルAPI](lowlevel_api.md)を参照してください。
このページでは、標準loggingの出力先とログレベルを設定し、組み込み・独自のイベントを記録する方法を扱います。

## 既定のログ動作を使う

`Optimizer.create_runtime()`は、実行の`CallbackManager`に`GenerationStartEvent`向けの`logging_generation`を登録します。
`minimize`/`maximize`は`verbose=True`（既定値）のときにそれを残し、`verbose=False`のときに登録を外します。

ただし、このハンドラーは`logging.getLogger(__name__).info(...)`を呼ぶだけなので、Pythonの`logging`モジュールでINFOレベルの出力を有効にしない限り何も表示されません。

```python
import numpy as np
from saealib import minimize


def expensive_func(x):
    return np.sum(x**2)


DIM = 5

# nothing is printed here since logging.basicConfig has not been called yet
result = minimize(
    expensive_func, dim=DIM, lb=[-5.0] * DIM, ub=[5.0] * DIM, max_fe=100, seed=0
)
```

進捗を表示するには、`logging.basicConfig`でINFOレベルを有効にします。

```python
import logging

logging.basicConfig(level=logging.INFO, format="%(message)s")

result = minimize(
    expensive_func, dim=DIM, lb=[-5.0] * DIM, ub=[5.0] * DIM, max_fe=100, seed=0
)
# Generation 0 started. fe: 25. Best f: [14.04274116]
# Generation 1 started. fe: 27. Best f: [14.04274116]
# ...
```

`logging_generation`は目的数に応じて記録内容を切り替えます。単目的では実行可能な最良目的値を記録し、多目的では問題の方向に従う最良の実行可能フロントのサイズと目的ごとの値の範囲を、`Result`と同じ規則で記録します。範囲内の行が無い場合は`n/a`を記録します。

進捗をまったく記録したくない場合は、`verbose=False`を指定してハンドラーを登録しないようにします。

```python
result = minimize(
    expensive_func,
    dim=DIM,
    lb=[-5.0] * DIM,
    ub=[5.0] * DIM,
    max_fe=100,
    seed=0,
    verbose=False,
)
```

## 進捗をファイルへ書く

`saealib`ロガーに`FileHandler`を追加すると、進捗をファイルへ書き出せます。

```python
import logging

file_handler = logging.FileHandler("optimization.log")
file_handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))

saealib_logger = logging.getLogger("saealib")
saealib_logger.addHandler(file_handler)
saealib_logger.setLevel(logging.INFO)

result = minimize(
    expensive_func, dim=DIM, lb=[-5.0] * DIM, ub=[5.0] * DIM, max_fe=100, seed=0
)
```

## 多目的問題のハイパーボリュームを記録する

多目的問題では、`logging_generation_hv(reference_point)`が返すハンドラーを登録すると、世代ごとのハイパーボリュームを記録します。フロントと参照点は問題の方向に合わせて変換されるため、`reference_point`は目的空間でフロントより悪い側の値として渡します。形状は`(n_obj,)`でなければならず（1目的ではスカラーまたは0次元配列も受理します）、INFOログが有効なときに別の形状なら両方の形状を示す`ValidationError`になります。ログが無効なときは何もしません。範囲内の行が無い場合も何も記録しません。

```python
import numpy as np
from saealib import (
    GenerationStartEvent,
    Optimizer,
    logging_generation,
    logging_generation_hv,
    max_fe,
)
from saealib.benchmarks import zdt1

problem = zdt1(n_var=5)
optimizer = Optimizer(problem, termination=max_fe(200))

with optimizer.create_runtime(seed=0) as runtime:
    # remove the default logging_generation and swap in the HV-based one
    runtime.callbacks.unregister(GenerationStartEvent, logging_generation)
    runtime.callbacks.register(
        GenerationStartEvent,
        logging_generation_hv(reference_point=np.array([1.1, 1.1])),
    )
    runtime.run()
# Generation 0. fe: 25. HV: 0.612345
# ...
```

最小化の慣例に従い、`reference_point`は各目的で達成可能な最良値より大きい値にします。

## 警告レベルのログを扱う

一部のコンポーネントは数値的な問題を`logger.warning(...)`で記録します。

たとえば`sl.surrogate.RBF`は、カーネル行列の条件数が悪化すると警告を出します。

saealibは出力ハンドラーを自分で設定せず、`NullHandler`だけを登録するため、既定では何も出力されません。

警告やその他の`saealib`ログを表示するには、Pythonの`logging`モジュールを自分で設定します。たとえばWARNINGレベルを有効にすると、`sl.surrogate.RBF`の条件数警告が表示されます。

```python
import logging
import numpy as np
import saealib as sl

logging.basicConfig(level=logging.WARNING)

surrogate = sl.surrogate.RBF(kernel=sl.surrogate.rbf_kernel.Gaussian(length_scale=1.0), solver="solve")
surrogate.fit(np.array([[0.0], [0.0], [0.0]]), np.array([1.0, 2.0, 3.0]))
```

## 独自のログを追加する

`logging_generation`/`logging_generation_hv`が記録する以外の内容を記録したい場合は、独自のハンドラーを`runtime.callbacks`に登録します。

仕組みの詳細は[CallbackManager](../concepts/observation_and_state/callbacks.md)を参照してください。

## 関連するConceptとReference

- {py:func}`saealib.logging_generation` / {py:func}`saealib.logging_generation_hv`
- {py:class}`saealib.CallbackManager` / {py:class}`saealib.GenerationStartEvent`
- {py:func}`saealib.minimize`
- [診断と観測](../concepts/observation_and_state/diagnostics.md)
