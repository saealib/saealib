"""PyTorch surrogate adapter."""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from saealib.component._bindings import _binding_of
from saealib.exceptions import ValidationError
from saealib.surrogate.base import RegressionSurrogate, _fit_answer
from saealib.surrogate.prediction import SurrogatePrediction

if TYPE_CHECKING:
    import torch


class TorchSurrogate(RegressionSurrogate):
    """
    Surrogate adapter for PyTorch ``nn.Module`` models.

    Wraps any ``torch.nn.Module`` mapping ``(n_samples, n_features)`` to
    ``(n_samples, n_obj)``. The instance passed as ``model`` is a template:
    each ``fit`` deep-copies it into a new working module and trains that copy,
    so the template's weights are never changed.

    Parameters
    ----------
    model : torch.nn.Module
        Neural network model. Its output shape must be ``(n_samples, n_obj)``.
    optimizer_cls : type or None
        Optimizer class (e.g. ``torch.optim.Adam``).
        Defaults to ``torch.optim.Adam``.
    optimizer_kwargs : dict or None
        Keyword arguments forwarded to the optimizer constructor.
        Defaults to ``{}``.
    loss_fn : callable or None
        Loss function. Defaults to ``torch.nn.MSELoss()``.
    epochs : int
        Number of training epochs per ``fit`` call. Default: 100.

    Raises
    ------
    ImportError
        If PyTorch is not installed.
    ValidationError
        If ``model`` cannot be deep-copied.

    Notes
    -----
    Tested with PyTorch 2.12.0 on CPU.

    The supported range is CPU ``torch.nn.Module`` models with float32 input
    ``(n_samples, n_features)`` and output ``(n_samples, n_obj)``. Before the
    first ``fit``, ``predict`` runs the template model itself.

    CUDA models, concurrent ``fit`` calls in one process, and randomness at
    model construction are not covered. The component state cannot be written
    to a portable checkpoint.

    A fit on a component bound to a run draws one seed from the component's
    position stream, seeds only torch's CPU generator for the training, and
    restores the CPU generator state on success and on exception; CUDA
    generators are neither seeded nor touched. An unbound fit leaves torch's
    global generators unseeded and is not restored.
    """

    _assumptions: ClassVar[dict[str, bool]] = {"state.checkpointable": False}

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer_cls: type | None = None,
        optimizer_kwargs: dict | None = None,
        loss_fn: Callable[..., Any] | None = None,
        epochs: int = 100,
    ) -> None:
        try:
            import torch  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "PyTorch is required for TorchSurrogate. "
                "Install it with: pip install saealib[torch]"
            ) from e
        try:
            copy.deepcopy(model)
        except Exception as e:
            raise ValidationError(
                "TorchSurrogate requires a model that can be deep-copied, but "
                f"copying the 'model' argument failed: {e}"
            ) from e
        self.model = model
        self._model: torch.nn.Module | None = None
        self.optimizer_cls = optimizer_cls
        self.optimizer_kwargs = optimizer_kwargs or {}
        self.loss_fn = loss_fn
        self.epochs = epochs
        self.n_obj: int | None = None

    @staticmethod
    def _module_output_width(module: Any) -> int | None:
        """Return the readable output width of ``module``, or ``None``."""
        import torch.nn as nn

        if isinstance(module, nn.Sequential):
            for child in reversed(module):
                if child is None:
                    continue
                width = TorchSurrogate._module_output_width(child)
                if width is not None:
                    return width
            return None
        out_features = getattr(module, "out_features", None)
        if isinstance(out_features, int) and not isinstance(out_features, bool):
            return out_features
        for child in reversed(list(module.children())):
            width = TorchSurrogate._module_output_width(child)
            if width is not None:
                return width
        return None

    def check_fit(self, data: Any) -> bool | str | None:
        """Refuse a target column count the readable output layer cannot return."""
        width = self._module_output_width(self.model)
        if width is None:
            return _fit_answer(self, None)
        requested = len(data.targets)
        if requested != width:
            return _fit_answer(
                self,
                f"output layer returns {width} target column(s), "
                f"but {requested} were requested",
            )
        return _fit_answer(self, None)

    @classmethod
    def _external_configuration(cls, name: str, value: Any) -> tuple[Any, Any] | None:
        if name != "model":
            return None
        import torch

        if not isinstance(value, torch.nn.Module):
            return None
        state = {
            key: (
                item.detach().cpu().numpy().copy()
                if isinstance(item, torch.Tensor)
                else item
            )
            for key, item in value.state_dict().items()
        }
        modules = [
            (
                module_name,
                f"{type(module).__module__}.{type(module).__qualname__}",
                module.extra_repr(),
            )
            for module_name, module in value.named_modules()
        ]
        return {"modules": modules, "state": state}, None

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        """
        Fit a fresh working copy of the template model.

        Parameters
        ----------
        train_x : np.ndarray
            Training input data. shape: (n_samples, n_features)
        train_y : np.ndarray
            Training output data. shape: (n_samples, n_obj) or (n_samples,).
        """
        import torch

        from saealib.execution._random_streams import _external_seed

        bound = _binding_of(self) is not None
        working = copy.deepcopy(self.model)
        working.train()

        arr = np.asarray(train_y, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        n_obj = arr.shape[1]

        device = next(working.parameters()).device
        x_tensor = torch.tensor(train_x, dtype=torch.float32).to(device)
        y_tensor = torch.tensor(arr, dtype=torch.float32).to(device)

        optimizer_cls = self.optimizer_cls or torch.optim.Adam
        optimizer = optimizer_cls(working.parameters(), **self.optimizer_kwargs)
        loss_fn = self.loss_fn or torch.nn.MSELoss()

        with torch.random.fork_rng(devices=[], enabled=bound):
            if bound:
                torch.default_generator.manual_seed(_external_seed(self.rng))
            for _ in range(self.epochs):
                optimizer.zero_grad()
                pred = working(x_tensor)  # type: ignore[operator]  # torch Module.__call__ not typed as callable in stubs
                loss = loss_fn(pred, y_tensor)
                loss.backward()
                optimizer.step()

        self._model = working
        self.n_obj = n_obj

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        """
        Predict using the working model, or the template before any fit.

        Parameters
        ----------
        test_x : np.ndarray
            Input data. shape: (n_samples, n_features) or (n_features,)

        Returns
        -------
        SurrogatePrediction
            prediction.value shape: (n_samples, n_obj)
            prediction.std is None
        """
        import torch

        test = np.asarray(test_x)
        if test.ndim == 1:
            test = test.reshape(1, -1)

        model = self._model if self._model is not None else self.model
        model.eval()
        with torch.no_grad():
            device = next(model.parameters()).device
            x_tensor = torch.tensor(test, dtype=torch.float32).to(device)
            pred = model(x_tensor).detach().cpu().numpy()  # type: ignore[operator]  # torch Module.__call__ not typed as callable in stubs

        if pred.ndim == 1:
            pred = pred.reshape(-1, 1)
        return SurrogatePrediction.objective(value=pred)
