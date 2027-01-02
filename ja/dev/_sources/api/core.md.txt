---
primary_layer: cross
related_layers: [layer3, layer4]
page_type: reference
---

# 共有型

`sl.core`は高度な拡張向けの共有フレームワーク型と補助関数をまとめます。
公開経路はここだけで、ルートパッケージからは再公開されません。
`sl.core.CandidateIds`は候補ID配列のための`numpy.ndarray`の別名です。

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.core.ArchiveMixin
   saealib.core.Attribute
   saealib.core.BoundsService
   saealib.core.CloneService
   saealib.core.ComparisonService
   saealib.core.ComponentReference
   saealib.core.ComponentTree
   saealib.core.Configuration
   saealib.core.ConfigurationEntry
   saealib.core.DenseNumericView
   saealib.core.DerivedSamplingService
   saealib.core.DerivedValidationService
   saealib.core.DistanceService
   saealib.core.EquivalenceService
   saealib.core.FingerprintService
   saealib.core.GenomeCodec
   saealib.core.IDAllocator
   saealib.core.Index
   saealib.core.Key
   saealib.core.OptimizationState
   saealib.core.ParetoMixin
   saealib.core.Position
   saealib.core.PositionSegment
   saealib.core.ProblemView
   saealib.core.RoleCallEvent
   saealib.core.SamplingService
   saealib.core.ServiceRegistry
   saealib.core.UnrecordedValue
   saealib.core.UnverifiedValue
   saealib.core.ValidationResult
   saealib.core.ValidationService
   saealib.core.build_from_spec
   saealib.core.build_tree
   saealib.core.capture_configuration
   saealib.core.diagnostic_for
   saealib.core.position_problems
   saealib.core.refuses_injected_rows
   saealib.core.same_evaluated_problem
   saealib.core.settable_parameters
```
