---
primary_layer: layer1
---

# High-Level API

```{eval-rst}
.. autofunction:: saealib.minimize
```

```{eval-rst}
.. autofunction:: saealib.maximize
```

Both functions accept `comparator=`, `repair=`, and `violation_aggregator=` and forward them to `Optimizer`.

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.Result
```
