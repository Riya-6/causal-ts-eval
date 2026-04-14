"""
causal_eval.interventions
=========================
Synthetic causal interventions on multivariate time-series windows.

Three intervention types are supported:

* **step**              : Permanent additive shock from ``start_time`` onward.
* **pulse**             : Temporary shock that reverts after ``duration`` steps.
* **counterfactual_removal** : Hold one variable constant from ``start_time`` onward.

All methods operate on *copies* of the input array and leave the original
untouched.  Only the target variable is modified; all other variables are
preserved exactly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class InterventionResult:
    """Container returned by every intervention method.

    Attributes
    ----------
    data : np.ndarray
        Intervened time-series window of shape ``(seq_len, n_vars)``.
    mask : np.ndarray
        Boolean array of shape ``(seq_len,)`` indicating which timesteps were
        modified (``True``) vs. left unchanged (``False``).
    var_idx : int
        Index of the intervened variable.
    intervention_type : str
        One of ``"step"``, ``"pulse"``, or ``"counterfactual_removal"``.
    magnitude : float
        Magnitude of the intervention (in units of ``std(var)``).  For
        counterfactual removal this is always ``0.0``.
    """

    data: np.ndarray
    mask: np.ndarray
    var_idx: int
    intervention_type: str
    magnitude: float


class Interventions:
    """Apply synthetic causal interventions to multivariate TS windows.

    Parameters
    ----------
    seed : int, optional
        Random seed for reproducibility (currently unused but reserved for
        stochastic extensions).

    Examples
    --------
    >>> iv = Interventions()
    >>> window = np.random.randn(96, 7)
    >>> result = iv.step_intervention(window, var_idx=0, magnitude=0.2, start_time=48)
    >>> result.mask.sum()
    48
    """

    def __init__(self, seed: int = 42) -> None:
        self._rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Public API — single-window interventions
    # ------------------------------------------------------------------

    def step_intervention(
        self,
        data: np.ndarray,
        var_idx: int,
        magnitude: float,
        start_time: int,
    ) -> InterventionResult:
        """Apply a permanent step change to one variable.

        From ``start_time`` onward, the variable at ``var_idx`` is shifted by
        ``magnitude * std(var)`` where ``std`` is computed over the *entire
        window* (pre-intervention).

        Parameters
        ----------
        data : np.ndarray
            Shape ``(seq_len, n_vars)``.
        var_idx : int
            Column index of the variable to intervene on.
        magnitude : float
            Shock size as a multiple of the variable's standard deviation.
        start_time : int
            First timestep (inclusive) at which the intervention is applied.

        Returns
        -------
        InterventionResult
            ``data`` is a copy with the intervention applied; ``mask`` marks
            timesteps ``[start_time, seq_len)``.

        Raises
        ------
        ValueError
            If ``var_idx`` is out of range or ``start_time >= seq_len``.
        """
        self._validate_inputs(data, var_idx, start_time)
        seq_len, n_vars = data.shape

        intervened = data.copy()
        sigma = float(np.std(data[:, var_idx])) or 1.0  # guard against flat var
        shock = magnitude * sigma

        intervened[start_time:, var_idx] += shock

        mask = np.zeros(seq_len, dtype=bool)
        mask[start_time:] = True

        logger.debug(
            "step_intervention: var=%d, magnitude=%.4f, sigma=%.4f, "
            "shock=%.4f, start=%d",
            var_idx, magnitude, sigma, shock, start_time,
        )
        return InterventionResult(
            data=intervened,
            mask=mask,
            var_idx=var_idx,
            intervention_type="step",
            magnitude=magnitude,
        )

    def pulse_intervention(
        self,
        data: np.ndarray,
        var_idx: int,
        magnitude: float,
        start_time: int,
        duration: int,
    ) -> InterventionResult:
        """Apply a temporary pulse shock to one variable.

        The shock ``magnitude * std(var)`` is added for ``duration`` timesteps
        starting at ``start_time``.  After ``start_time + duration`` the
        variable reverts to its original trajectory.

        Parameters
        ----------
        data : np.ndarray
            Shape ``(seq_len, n_vars)``.
        var_idx : int
            Column index of the variable to intervene on.
        magnitude : float
            Shock size as a multiple of the variable's standard deviation.
        start_time : int
            First timestep (inclusive) at which the pulse begins.
        duration : int
            Number of timesteps the pulse lasts.  Clamped to
            ``seq_len - start_time`` if it would exceed the window.

        Returns
        -------
        InterventionResult
        """
        self._validate_inputs(data, var_idx, start_time)
        seq_len, _ = data.shape

        end_time = min(start_time + duration, seq_len)
        intervened = data.copy()
        sigma = float(np.std(data[:, var_idx])) or 1.0
        shock = magnitude * sigma

        intervened[start_time:end_time, var_idx] += shock

        mask = np.zeros(seq_len, dtype=bool)
        mask[start_time:end_time] = True

        logger.debug(
            "pulse_intervention: var=%d, magnitude=%.4f, start=%d, end=%d",
            var_idx, magnitude, start_time, end_time,
        )
        return InterventionResult(
            data=intervened,
            mask=mask,
            var_idx=var_idx,
            intervention_type="pulse",
            magnitude=magnitude,
        )

    def counterfactual_removal(
        self,
        data: np.ndarray,
        var_idx: int,
        start_time: int,
    ) -> InterventionResult:
        """Hold one variable constant from ``start_time`` onward.

        The value of ``data[start_time, var_idx]`` is repeated for all
        subsequent timesteps, effectively "removing" the variable's future
        variation as a counterfactual intervention (do(X = x_0)).

        Parameters
        ----------
        data : np.ndarray
            Shape ``(seq_len, n_vars)``.
        var_idx : int
            Column index of the variable to freeze.
        start_time : int
            Timestep from which the variable is frozen (inclusive).

        Returns
        -------
        InterventionResult
            ``magnitude`` is ``0.0`` (the frozen value is the variable's own
            value at ``start_time``, so the shift at that point is zero).
        """
        self._validate_inputs(data, var_idx, start_time)
        seq_len, _ = data.shape

        intervened = data.copy()
        freeze_value = data[start_time, var_idx]
        intervened[start_time:, var_idx] = freeze_value

        mask = np.zeros(seq_len, dtype=bool)
        mask[start_time:] = True

        logger.debug(
            "counterfactual_removal: var=%d, frozen_value=%.4f, start=%d",
            var_idx, freeze_value, start_time,
        )
        return InterventionResult(
            data=intervened,
            mask=mask,
            var_idx=var_idx,
            intervention_type="counterfactual_removal",
            magnitude=0.0,
        )

    # ------------------------------------------------------------------
    # Batch API
    # ------------------------------------------------------------------

    def batch_intervene(
        self,
        windows: np.ndarray,
        var_idx: int,
        intervention_type: Literal["step", "pulse", "counterfactual_removal"],
        magnitude: float = 0.1,
        start_time: int | None = None,
        duration: int = 12,
    ) -> list[InterventionResult]:
        """Apply the same intervention to a batch of windows.

        Parameters
        ----------
        windows : np.ndarray
            Shape ``(n_windows, seq_len, n_vars)``.
        var_idx : int
            Column index of the variable to intervene on.
        intervention_type : {"step", "pulse", "counterfactual_removal"}
            Which intervention to apply.
        magnitude : float
            Shock magnitude (ignored for ``"counterfactual_removal"``).
        start_time : int or None
            If ``None``, defaults to ``seq_len // 2`` (midpoint).
        duration : int
            Only used for ``"pulse"`` interventions.

        Returns
        -------
        list[InterventionResult]
            One result per window in ``windows``.
        """
        if windows.ndim != 3:
            raise ValueError(
                f"Expected 3-D array of shape (n, seq_len, n_vars), got {windows.shape}"
            )

        n_windows, seq_len, _ = windows.shape
        t = start_time if start_time is not None else seq_len // 2

        results: list[InterventionResult] = []
        for i in range(n_windows):
            if intervention_type == "step":
                result = self.step_intervention(windows[i], var_idx, magnitude, t)
            elif intervention_type == "pulse":
                result = self.pulse_intervention(windows[i], var_idx, magnitude, t, duration)
            elif intervention_type == "counterfactual_removal":
                result = self.counterfactual_removal(windows[i], var_idx, t)
            else:
                raise ValueError(f"Unknown intervention_type: {intervention_type!r}")
            results.append(result)

        logger.info(
            "batch_intervene: type=%s, n_windows=%d, var=%d",
            intervention_type, n_windows, var_idx,
        )
        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_inputs(data: np.ndarray, var_idx: int, start_time: int) -> None:
        if data.ndim != 2:
            raise ValueError(f"data must be 2-D (seq_len, n_vars), got shape {data.shape}")
        seq_len, n_vars = data.shape
        if not (0 <= var_idx < n_vars):
            raise ValueError(f"var_idx {var_idx} out of range for n_vars={n_vars}")
        if not (0 <= start_time < seq_len):
            raise ValueError(f"start_time {start_time} out of range for seq_len={seq_len}")
