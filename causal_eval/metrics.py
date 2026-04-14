"""
causal_eval.metrics
===================
Causal evaluation metrics for time-series forecasters.

Metrics
-------
causal_response_score      : Did the model react to the intervention on causally
                             linked variables?  (Higher = better causal fidelity.)
spurious_response_score    : Did the model react on causally *unlinked* variables?
                             (Lower = better causal fidelity.)
effect_ratio               : How close is the predicted effect size to the true one?
linearity_score            : Does the model's response scale linearly with magnitude?
standard_metrics           : MSE / MAE / RMSE for standard predictive performance.
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
from sklearn.linear_model import LinearRegression

logger = logging.getLogger(__name__)


def causal_response_score(
    predictions_clean: np.ndarray,
    predictions_intervened: np.ndarray,
    expected_response_mask: np.ndarray,
    intervention_magnitude_std: float = 1.0,
) -> float:
    """Measure whether the model responds to interventions on causal variables.

    For each variable marked ``True`` in ``expected_response_mask``, the score
    measures the mean absolute change in predictions between the clean and
    intervened runs, normalised by the intervention size
    (``intervention_magnitude_std``).  The result is clipped to ``[0, 1]``.

    Parameters
    ----------
    predictions_clean : np.ndarray
        Model predictions on unmodified input, shape ``(pred_len, n_vars)``.
    predictions_intervened : np.ndarray
        Model predictions on intervened input, same shape.
    expected_response_mask : np.ndarray
        Boolean array of length ``n_vars``.  ``True`` for variables that are
        causally downstream of the intervention.
    intervention_magnitude_std : float
        The intervention magnitude expressed in units of the intervened
        variable's standard deviation.  Used for normalisation.

    Returns
    -------
    float
        Score in ``[0, 1]``.  Higher is better (model detects causal effects).
        Returns ``0.0`` if no variable is marked as expected to respond.
    """
    if not expected_response_mask.any():
        logger.debug("causal_response_score: no expected-response variables; returning 0.0")
        return 0.0

    diff = np.abs(predictions_intervened - predictions_clean)  # (pred_len, n_vars)
    responding_diff = diff[:, expected_response_mask]          # (pred_len, k)

    mean_change = float(np.mean(responding_diff))
    norm_factor = abs(intervention_magnitude_std) if intervention_magnitude_std != 0 else 1.0
    score = mean_change / norm_factor

    crs = float(np.clip(score, 0.0, 1.0))
    logger.debug("causal_response_score=%.4f (mean_change=%.4f, norm=%.4f)", crs, mean_change, norm_factor)
    return crs


def spurious_response_score(
    predictions_clean: np.ndarray,
    predictions_intervened: np.ndarray,
    expected_response_mask: np.ndarray,
    intervention_magnitude_std: float = 1.0,
) -> float:
    """Measure whether the model wrongly reacts on causally unlinked variables.

    For variables where ``expected_response_mask`` is ``False``, the model
    should ideally produce *identical* predictions for the clean and intervened
    runs.  Any deviation is a spurious (non-causal) response.

    Parameters
    ----------
    predictions_clean : np.ndarray
        Shape ``(pred_len, n_vars)``.
    predictions_intervened : np.ndarray
        Shape ``(pred_len, n_vars)``.
    expected_response_mask : np.ndarray
        Boolean array of length ``n_vars``.  Variables marked ``True`` are
        excluded from this metric.
    intervention_magnitude_std : float
        Used for normalisation (same as in ``causal_response_score``).

    Returns
    -------
    float
        Score in ``[0, 1]``.  **Lower is better** (no spurious reactions).
        Returns ``0.0`` if all variables are expected to respond (no control
        group).
    """
    non_responding_mask = ~expected_response_mask
    if not non_responding_mask.any():
        logger.debug("spurious_response_score: all variables expected to respond; returning 0.0")
        return 0.0

    diff = np.abs(predictions_intervened - predictions_clean)
    spurious_diff = diff[:, non_responding_mask]

    mean_spurious = float(np.mean(spurious_diff))
    norm_factor = abs(intervention_magnitude_std) if intervention_magnitude_std != 0 else 1.0
    srs = float(np.clip(mean_spurious / norm_factor, 0.0, 1.0))

    logger.debug("spurious_response_score=%.4f (mean_spurious=%.4f)", srs, mean_spurious)
    return srs


def effect_ratio(
    predicted_effect: float,
    true_effect: float,
    epsilon: float = 1e-8,
) -> float:
    """Ratio of predicted to true intervention effect size.

    A ratio of ``1.0`` is ideal.  Values below ``1.0`` indicate the model
    under-responds; values above ``1.0`` indicate over-response.

    Parameters
    ----------
    predicted_effect : float
        Mean absolute change in the model's predictions for causally linked
        variables.
    true_effect : float
        Expected change (e.g. the intervention magnitude in the original
        scale).
    epsilon : float
        Small constant added to ``true_effect`` to avoid division by zero.

    Returns
    -------
    float
        ``predicted_effect / (true_effect + epsilon)``.
    """
    if abs(true_effect) < epsilon:
        logger.warning(
            "effect_ratio: true_effect is near zero (%.2e); ratio may be unreliable.", true_effect
        )
    ratio = float(predicted_effect) / (float(true_effect) + epsilon)
    logger.debug("effect_ratio=%.4f (predicted=%.4f, true=%.4f)", ratio, predicted_effect, true_effect)
    return ratio


def linearity_score(
    magnitudes: Sequence[float],
    effects: Sequence[float],
) -> float:
    """Fit a linear regression of effect vs. magnitude and return R².

    A model with genuine causal understanding should respond *linearly* to
    changes in intervention magnitude — the R² of this linear fit is used as
    a proxy for causal linearity.

    Parameters
    ----------
    magnitudes : sequence of float
        Intervention magnitudes (x-axis), e.g. ``[0.05, 0.1, 0.2, 0.5]``.
    effects : sequence of float
        Observed model response at each magnitude (y-axis).  Must have the
        same length as ``magnitudes``.

    Returns
    -------
    float
        R² of the linear fit, in ``[0, 1]``.  ``1.0`` means perfectly linear
        response (best causal indicator).  Returns ``0.0`` if fewer than two
        data points are provided.

    Raises
    ------
    ValueError
        If ``magnitudes`` and ``effects`` have different lengths.
    """
    mags = np.asarray(magnitudes, dtype=float)
    effs = np.asarray(effects, dtype=float)
    if mags.shape != effs.shape:
        raise ValueError(
            f"magnitudes and effects must have the same length, "
            f"got {len(mags)} vs {len(effs)}"
        )
    if len(mags) < 2:
        logger.warning("linearity_score: need at least 2 points; returning 0.0")
        return 0.0

    # Constant effects (zero variance) indicate no response to magnitude — not linear.
    if np.std(effs) < 1e-10:
        logger.debug("linearity_score: constant effects; returning 0.0")
        return 0.0

    reg = LinearRegression().fit(mags.reshape(-1, 1), effs)
    r2 = float(reg.score(mags.reshape(-1, 1), effs))
    r2 = max(0.0, r2)  # R² can be negative for very bad fits; clip to 0
    logger.debug("linearity_score: R²=%.4f", r2)
    return r2


def standard_metrics(
    predictions: np.ndarray,
    ground_truth: np.ndarray,
) -> dict[str, float]:
    """Compute standard predictive accuracy metrics.

    Parameters
    ----------
    predictions : np.ndarray
        Model predictions, shape ``(pred_len, n_vars)`` or ``(pred_len,)``.
    ground_truth : np.ndarray
        True values, same shape as ``predictions``.

    Returns
    -------
    dict[str, float]
        Keys: ``"mse"``, ``"mae"``, ``"rmse"``.

    Raises
    ------
    ValueError
        If shapes do not match.
    """
    if predictions.shape != ground_truth.shape:
        raise ValueError(
            f"Shape mismatch: predictions {predictions.shape} vs "
            f"ground_truth {ground_truth.shape}"
        )
    residuals = predictions - ground_truth
    mse = float(np.mean(residuals ** 2))
    mae = float(np.mean(np.abs(residuals)))
    rmse = float(np.sqrt(mse))
    return {"mse": mse, "mae": mae, "rmse": rmse}
