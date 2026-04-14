"""
models.var_wrapper
==================
Wrapper around statsmodels Vector Autoregression (VAR).

VAR is the classical multivariate time-series baseline.  It explicitly models
linear Granger-causal relationships, so it provides an upper-bound reference
for causal fidelity on datasets where those relationships are linear.

Usage
-----
>>> from models.var_wrapper import VARWrapper
>>> wrapper = VARWrapper.train_from_scratch(train_data, config={"maxlags": 5})
>>> pred = wrapper.predict(test_window)  # (pred_len, n_vars)

Pretrained checkpoints
-----------------------
VAR models are lightweight and fast to train.  We recommend always training
from scratch on the training split of each dataset rather than reusing
checkpoints, because the model is sensitive to the stationarity of the data.
``from_pretrained`` is provided for completeness and saves/loads the fitted
model via joblib.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

try:
    from statsmodels.tsa.vector_ar.var_model import VAR, VARResultsWrapper
    _HAS_STATSMODELS = True
except ImportError:  # pragma: no cover
    _HAS_STATSMODELS = False

try:
    import joblib
    _HAS_JOBLIB = True
except ImportError:  # pragma: no cover
    _HAS_JOBLIB = False

from models.model_wrapper import BaseModelWrapper


class VARWrapper(BaseModelWrapper):
    """Wrapper for a fitted statsmodels VAR model.

    Parameters
    ----------
    fitted_model : VARResultsWrapper
        Fitted VAR results object from statsmodels.
    pred_len : int
        Forecast horizon (number of steps to predict).
    maxlags : int
        Number of lags used when fitting.  Stored for serialisation.
    """

    def __init__(
        self,
        fitted_model: Any,
        pred_len: int = 96,
        maxlags: int = 5,
    ) -> None:
        super().__init__(name="VAR")
        self._model = fitted_model
        self.pred_len = pred_len
        self.maxlags = maxlags
        self.n_vars = fitted_model.k_ar  # number of variables (alias: neqs)
        self._is_fitted = True

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Forecast ``pred_len`` steps from input window ``x``.

        VAR requires at least ``maxlags`` historical observations.  This
        method uses the last ``maxlags`` rows of ``x`` as the initial
        condition.

        Parameters
        ----------
        x : np.ndarray
            Shape ``(seq_len, n_vars)``.

        Returns
        -------
        np.ndarray
            Shape ``(pred_len, n_vars)``.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If the input has fewer rows than ``maxlags``.
        """
        x = self._check_input(x)
        if x.shape[0] < self.maxlags:
            raise ValueError(
                f"Input length {x.shape[0]} is shorter than maxlags={self.maxlags}."
            )
        # Use the last maxlags rows as the initial condition
        y_init = x[-self.maxlags:].astype(float)
        forecast = self._model.forecast(y=y_init, steps=self.pred_len)
        return forecast.astype(np.float32)

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_path: str | Path,
        pred_len: int = 96,
        **kwargs: Any,
    ) -> "VARWrapper":
        """Load a saved VAR model from a joblib checkpoint.

        Parameters
        ----------
        checkpoint_path : str or Path
            Path to a ``.joblib`` file created by ``save()``.
        pred_len : int
            Forecast horizon.

        Returns
        -------
        VARWrapper
        """
        if not _HAS_JOBLIB:
            raise ImportError("joblib is required to load saved VAR models.")
        checkpoint_path = Path(checkpoint_path)
        logger.info("Loading VAR checkpoint from %s", checkpoint_path)
        saved = joblib.load(checkpoint_path)
        instance = cls(
            fitted_model=saved["fitted_model"],
            pred_len=pred_len,
            maxlags=saved.get("maxlags", 5),
        )
        return instance

    @classmethod
    def train_from_scratch(
        cls,
        train_data: np.ndarray,
        config: dict[str, Any] | None = None,
    ) -> "VARWrapper":
        """Fit a VAR model on ``train_data``.

        Parameters
        ----------
        train_data : np.ndarray
            Shape ``(T, n_vars)``.  Should be stationary (consider
            first-differencing if Augmented Dickey–Fuller tests reject).
        config : dict or None
            Keys used:

            * ``maxlags`` (int, default 5) — maximum lag order to consider.
              The actual lag is selected by AIC.
            * ``pred_len`` (int, default 96) — forecast horizon.
            * ``ic`` (str, default ``"aic"``) — information criterion for lag
              selection (``"aic"``, ``"bic"``, ``"hqic"``, ``"fpe"``).

        Returns
        -------
        VARWrapper
        """
        if not _HAS_STATSMODELS:
            raise ImportError("statsmodels is required to train VAR models.")

        config = config or {}
        maxlags: int = config.get("maxlags", 5)
        pred_len: int = config.get("pred_len", 96)
        ic: str = config.get("ic", "aic")

        logger.info(
            "Fitting VAR on data of shape %s (maxlags=%d, ic=%s)", train_data.shape, maxlags, ic
        )
        var_model = VAR(train_data.astype(float))
        fitted = var_model.fit(maxlags=maxlags, ic=ic)
        logger.info("VAR fitted with %d lags (AIC=%.2f)", fitted.k_ar, fitted.aic)

        return cls(fitted_model=fitted, pred_len=pred_len, maxlags=fitted.k_ar)

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def save(self, checkpoint_path: str | Path) -> None:
        """Save the fitted model to a joblib file.

        Parameters
        ----------
        checkpoint_path : str or Path
        """
        if not _HAS_JOBLIB:
            raise ImportError("joblib is required to save VAR models.")
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"fitted_model": self._model, "maxlags": self.maxlags},
            checkpoint_path,
        )
        logger.info("VAR model saved to %s", checkpoint_path)
