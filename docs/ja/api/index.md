---
primary_layer: cross
related_layers: [layer1, layer2, layer3, layer4]
page_type: entry
---

# APIリファレンス

APIリファレンスは、ルートパッケージと公開名前空間を中心に構成します。
実装モジュールの深いパスはcanonical importとして案内しません。

## APIの公開層

import経路を選ぶときは、次の公開層を使います。

- **ルートの便利API**：日常的に使う入口と共有データ型です。

  ```python
  import saealib as sl

  result = sl.minimize(sl.benchmarks.sphere(n_var=2), max_fe=50, seed=0)
  ```

- **公開名前空間**：責務ごとにまとめたドメインパッケージです。

  ```python
  import saealib as sl

  surrogate = sl.surrogate.RBF(kernel=sl.surrogate.rbf_kernel.Gaussian())
  mutation = sl.mutation.Polynomial(eta=20)
  strategy = sl.strategy.IndividualBased(0.1)
  ```

- **フレームワーク拡張API**：実行を拡張するためのコンポーネント、ロール、構成、ランタイム制御です。

  ```python
  import saealib as sl

  extension = (
      sl.component.Component,
      sl.component.Role,
      sl.component.runtime_parameters,
      sl.component.standalone,
  )
  runtime = (
      sl.execution.ReplaceComponent,
      sl.execution.Runtime,
      sl.execution.SetParameter,
  )
  ```

- これらのファサードより下の実装モジュールは公開APIの代わりに使うものではありません。
  先頭がアンダースコアの非公開モジュールに互換性の保証はありません。

名前空間の公開名は、自動的にルートへ再公開されません。既存のルートimportがあるからといって、すべての名前空間の名前がルート公開名になるわけではありません。

新しいルート公開名は、広く使われ、安定性が見込まれ、一般的なimportを明確に改善する場合に限ります。
それ以外の名前は、対応する公開名前空間に置きます。

以前の名前と設定は[移行ガイド](../migration.md)を参照してください。

```{toctree}
:maxdepth: 2

imports
core
execution
space
feedback
highlevel
optimizer
exceptions
registry
problem
transforms
variables
comparators
decomposition
population
algorithms
operators
surrogate
acquisition
strategies
initialization
evaluation
termination
callbacks
utils
component
controller
diagnostics
experiment
../references
```
