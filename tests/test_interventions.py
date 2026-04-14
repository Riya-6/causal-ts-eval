"""
tests/test_interventions.py
===========================
Unit tests for causal_eval.interventions.

Tests verify that:
- Each intervention type modifies *only* the target variable.
- Pulse interventions revert after the specified duration.
- Counterfactual removal keeps the variable constant from start_time onward.
- Intervention magnitudes scale correctly with the variable's std.
- Edge cases (start at 0, start at end, zero magnitude) are handled.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# Make sure the package root is on the path when running tests directly.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from causal_eval.interventions import Interventions, InterventionResult


@pytest.fixture
def iv() -> Interventions:
    return Interventions(seed=0)


@pytest.fixture
def window() -> np.ndarray:
    """Deterministic test window: shape (96, 7), non-zero std per column."""
    rng = np.random.default_rng(42)
    return rng.normal(loc=0.0, scale=1.0, size=(96, 7)).astype(np.float64)


# ---------------------------------------------------------------------------
# Step intervention
# ---------------------------------------------------------------------------


class TestStepIntervention:
    def test_only_target_var_modified(self, iv: Interventions, window: np.ndarray) -> None:
        """All variables except var_idx should remain unchanged."""
        result = iv.step_intervention(window, var_idx=2, magnitude=0.3, start_time=48)
        for j in range(window.shape[1]):
            if j == 2:
                continue
            np.testing.assert_array_equal(result.data[:, j], window[:, j])

    def test_mask_covers_start_to_end(self, iv: Interventions, window: np.ndarray) -> None:
        result = iv.step_intervention(window, var_idx=0, magnitude=0.1, start_time=48)
        assert result.mask[:48].sum() == 0
        assert result.mask[48:].sum() == 48

    def test_intervention_type_label(self, iv: Interventions, window: np.ndarray) -> None:
        result = iv.step_intervention(window, var_idx=0, magnitude=0.1, start_time=10)
        assert result.intervention_type == "step"

    def test_magnitude_scales_with_std(self, iv: Interventions, window: np.ndarray) -> None:
        """The shift on the target variable should be magnitude * std(var)."""
        var_idx = 3
        magnitude = 0.5
        start_time = 30
        sigma = float(np.std(window[:, var_idx]))
        expected_shift = magnitude * sigma

        result = iv.step_intervention(window, var_idx=var_idx, magnitude=magnitude, start_time=start_time)
        actual_shifts = result.data[start_time:, var_idx] - window[start_time:, var_idx]
        np.testing.assert_allclose(actual_shifts, expected_shift, rtol=1e-5)

    def test_original_data_untouched(self, iv: Interventions, window: np.ndarray) -> None:
        original = window.copy()
        iv.step_intervention(window, var_idx=1, magnitude=0.2, start_time=50)
        np.testing.assert_array_equal(window, original)

    def test_start_at_zero(self, iv: Interventions, window: np.ndarray) -> None:
        result = iv.step_intervention(window, var_idx=0, magnitude=0.1, start_time=0)
        assert result.mask.all()

    def test_magnitude_zero(self, iv: Interventions, window: np.ndarray) -> None:
        result = iv.step_intervention(window, var_idx=0, magnitude=0.0, start_time=10)
        np.testing.assert_array_equal(result.data, window)

    def test_invalid_var_idx(self, iv: Interventions, window: np.ndarray) -> None:
        with pytest.raises(ValueError, match="var_idx"):
            iv.step_intervention(window, var_idx=100, magnitude=0.1, start_time=10)

    def test_invalid_start_time(self, iv: Interventions, window: np.ndarray) -> None:
        with pytest.raises(ValueError, match="start_time"):
            iv.step_intervention(window, var_idx=0, magnitude=0.1, start_time=96)


# ---------------------------------------------------------------------------
# Pulse intervention
# ---------------------------------------------------------------------------


class TestPulseIntervention:
    def test_only_target_var_modified(self, iv: Interventions, window: np.ndarray) -> None:
        result = iv.pulse_intervention(window, var_idx=1, magnitude=0.2, start_time=40, duration=12)
        for j in range(window.shape[1]):
            if j == 1:
                continue
            np.testing.assert_array_equal(result.data[:, j], window[:, j])

    def test_reverts_after_duration(self, iv: Interventions, window: np.ndarray) -> None:
        start_time = 30
        duration = 12
        result = iv.pulse_intervention(
            window, var_idx=2, magnitude=0.3, start_time=start_time, duration=duration
        )
        end_time = start_time + duration
        # After the pulse, the target variable should be identical to original
        np.testing.assert_array_equal(
            result.data[end_time:, 2], window[end_time:, 2]
        )

    def test_mask_correct(self, iv: Interventions, window: np.ndarray) -> None:
        start_time, duration = 20, 10
        result = iv.pulse_intervention(
            window, var_idx=0, magnitude=0.1, start_time=start_time, duration=duration
        )
        assert result.mask[:start_time].sum() == 0
        assert result.mask[start_time: start_time + duration].sum() == duration
        assert result.mask[start_time + duration:].sum() == 0

    def test_duration_clamp(self, iv: Interventions, window: np.ndarray) -> None:
        """Duration larger than remaining window should be clamped."""
        result = iv.pulse_intervention(
            window, var_idx=0, magnitude=0.1, start_time=90, duration=100
        )
        assert result.mask.sum() == 6  # 96 - 90

    def test_pulse_during_applies_correct_magnitude(self, iv: Interventions, window: np.ndarray) -> None:
        var_idx = 4
        magnitude = 0.2
        start_time = 20
        duration = 8
        sigma = float(np.std(window[:, var_idx]))
        expected_shift = magnitude * sigma

        result = iv.pulse_intervention(
            window, var_idx=var_idx, magnitude=magnitude, start_time=start_time, duration=duration
        )
        actual_shifts = result.data[start_time: start_time + duration, var_idx] - window[start_time: start_time + duration, var_idx]
        np.testing.assert_allclose(actual_shifts, expected_shift, rtol=1e-5)


# ---------------------------------------------------------------------------
# Counterfactual removal
# ---------------------------------------------------------------------------


class TestCounterfactualRemoval:
    def test_only_target_var_modified(self, iv: Interventions, window: np.ndarray) -> None:
        result = iv.counterfactual_removal(window, var_idx=0, start_time=50)
        for j in range(window.shape[1]):
            if j == 0:
                continue
            np.testing.assert_array_equal(result.data[:, j], window[:, j])

    def test_variable_held_constant(self, iv: Interventions, window: np.ndarray) -> None:
        var_idx, start_time = 3, 40
        result = iv.counterfactual_removal(window, var_idx=var_idx, start_time=start_time)
        freeze_value = window[start_time, var_idx]
        np.testing.assert_array_equal(
            result.data[start_time:, var_idx],
            np.full(96 - start_time, freeze_value),
        )

    def test_pre_intervention_unchanged(self, iv: Interventions, window: np.ndarray) -> None:
        var_idx, start_time = 2, 60
        result = iv.counterfactual_removal(window, var_idx=var_idx, start_time=start_time)
        np.testing.assert_array_equal(result.data[:start_time, var_idx], window[:start_time, var_idx])

    def test_mask_correct(self, iv: Interventions, window: np.ndarray) -> None:
        start_time = 55
        result = iv.counterfactual_removal(window, var_idx=0, start_time=start_time)
        assert result.mask[:start_time].sum() == 0
        assert result.mask[start_time:].all()

    def test_magnitude_is_zero(self, iv: Interventions, window: np.ndarray) -> None:
        result = iv.counterfactual_removal(window, var_idx=1, start_time=30)
        assert result.magnitude == 0.0


# ---------------------------------------------------------------------------
# Batch interface
# ---------------------------------------------------------------------------


class TestBatchIntervene:
    def test_returns_correct_number_of_results(self, iv: Interventions, window: np.ndarray) -> None:
        windows = np.stack([window] * 5)
        results = iv.batch_intervene(windows, var_idx=0, intervention_type="step", magnitude=0.1)
        assert len(results) == 5

    def test_each_result_is_correct_type(self, iv: Interventions, window: np.ndarray) -> None:
        windows = np.stack([window] * 3)
        for result in iv.batch_intervene(windows, var_idx=1, intervention_type="pulse", magnitude=0.2):
            assert isinstance(result, InterventionResult)

    def test_invalid_intervention_type(self, iv: Interventions, window: np.ndarray) -> None:
        windows = np.stack([window] * 2)
        with pytest.raises(ValueError, match="Unknown intervention_type"):
            iv.batch_intervene(windows, var_idx=0, intervention_type="bad_type")

    def test_3d_input_required(self, iv: Interventions, window: np.ndarray) -> None:
        with pytest.raises(ValueError, match="3-D"):
            iv.batch_intervene(window, var_idx=0, intervention_type="step")
