"""
models.model_wrapper
====================
Abstract base class for all model wrappers.

Every concrete wrapper must:

1. Inherit from ``BaseModelWrapper``.
2. Implement ``predict(x)``.
3. Implement ``from_pretrained(checkpoint_path)`` (class method).
4. Implement ``train_from_scratch(train_data, config)`` (class method).

The ``predict`` signature matches the ``ModelInterface`` protocol used by
``CausalEvaluator``, making every wrapper directly usable in the evaluation
loop.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class BaseModelWrapper(ABC):
    """Abstract wrapper that exposes a unified ``predict`` interface.

    Subclasses should call ``super().__init__()`` and set ``self.name``.

    Attributes
    ----------
    name : str
        Human-readable model identifier.
    seq_len : int
        Expected input sequence length.
    pred_len : int
        Forecast horizon.
    n_vars : int
        Number of input/output variables.
    """

    def __init__(self, name: str = "BaseModel") -> None:
        self.name = name
        self.seq_len: int = 96
        self.pred_len: int = 96
        self.n_vars: int = 1
        self._is_fitted: bool = False

    # ------------------------------------------------------------------
    # Core API — must be implemented by every subclass
    # ------------------------------------------------------------------

    @abstractmethod
    def predict(self, x: np.ndarray) -> np.ndarray:
        """Generate a forecast.

        Parameters
        ----------
        x : np.ndarray
            Input window of shape ``(seq_len, n_vars)``.

        Returns
        -------
        np.ndarray
            Forecast of shape ``(pred_len, n_vars)``.
        """
        ...

    @classmethod
    @abstractmethod
    def from_pretrained(cls, checkpoint_path: str | Path, **kwargs: Any) -> "BaseModelWrapper":
        """Load a pretrained model from a checkpoint.

        Parameters
        ----------
        checkpoint_path : str or Path
            Path to the saved model weights / checkpoint directory.
        **kwargs
            Additional model-specific arguments.

        Returns
        -------
        BaseModelWrapper
            Fitted instance ready for ``predict()``.
        """
        ...

    @classmethod
    @abstractmethod
    def train_from_scratch(
        cls,
        train_data: np.ndarray,
        config: dict[str, Any],
    ) -> "BaseModelWrapper":
        """Train a fresh model on ``train_data``.

        Parameters
        ----------
        train_data : np.ndarray
            Shape ``(T, n_vars)``.  Assumed to be already normalised.
        config : dict
            Model and training hyperparameters.

        Returns
        -------
        BaseModelWrapper
            Freshly trained instance.
        """
        ...

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def _check_input(self, x: np.ndarray) -> np.ndarray:
        """Validate input shape and cast to float32.

        Parameters
        ----------
        x : np.ndarray
            Input window.

        Returns
        -------
        np.ndarray
            Validated and cast array.
        """
        if x.ndim != 2:
            raise ValueError(f"Expected 2-D input (seq_len, n_vars), got {x.shape}")
        return x.astype(np.float32)

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"name={self.name!r}, seq_len={self.seq_len}, "
            f"pred_len={self.pred_len}, n_vars={self.n_vars})"
        )
