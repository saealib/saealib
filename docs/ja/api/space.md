---
primary_layer: layer4
related_layers: [layer3]
page_type: reference
---

# 探索空間API

SearchSpace APIは、候補表現と空間固有サービスの公開ファサードです。空間の実装モジュールではなく`saealib.space`の名前を使います。

## 空間、サービス、アダプター

### 探索空間

探索空間は`GenomeBatch`表現を提供します。

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.space.SearchSpace
   saealib.space.ServiceRegistry
   saealib.space.ValidationResult
   saealib.space.VectorSpace
   saealib.space.ObjectSpace
   saealib.space.SequenceSpace
   saealib.space.PermutationSpace
```

### SearchSpaceのサービス

サンプリングや検証などのSearchSpaceサービスは、空間が提供する能力です。

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.space.GenomeCodec
   saealib.space.SamplingService
   saealib.space.ValidationService
   saealib.space.BoundsService
   saealib.space.DenseNumericView
```

### アダプター

`EvaluationAdapter`は評価境界のアダプターで、`GenomeBatch`を`Problem.evaluate_batch()`が受け取る評価payloadに変換します。
`FeatureEncoder`は`saealib.space.FeatureEncoder`として公開される`Protocol`です。
`FeatureEncoder`は`SearchSpace.services`のサービスとして登録・解決され、`GenomeBatch`を`FeatureBatch`に変換してサロゲートが学習できる特徴量を決めます。
`FeatureEncoder`はAdapterインスタンスではありません。
`FeatureEncoder`を使う戦略は、実行準備時に`SearchSpace.services`の明示設定を優先してエンコーダを選びます。明示設定がない場合、`VectorSpace`は恒等エンコーディングを選び、選択元と理由をINFOで報告します。`PermutationSpace`と`SequenceSpace`は組み込みの既定エンコーダを使い、明示選択を勧めるWARNINGを報告します。エンコーディングはサロゲートの学習対象を決めますが、このWARNINGは実行を妨げません。
`ObjectSpace`と独自の空間にはエンコーダを推測して割り当てません。選択した戦略が必要とする場合は、空間が`FeatureEncoder`を提供します。診断は`optimizer.diagnose()`で確認できます。`Optimizer.validate()`はERRORの診断だけを返し、`optimizer.diagnose()`はすべての重大度を返します。
`encode_features(space, genomes)`を直接呼ぶ場合も、エンコーダが未登録なら同じ組み込み既定値を使い、Pythonの`UserWarning`を出します。明示エンコーダがあれば警告なしで使い、対応する既定値がない独自空間では`ValidationError`になります。このヘルパーは既定エンコーダを空間へ登録しません。

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.space.FeatureEncoder
```
