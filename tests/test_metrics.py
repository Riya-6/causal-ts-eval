"""
tests/test_metrics.py
=====================
Unit tests for causal_eval.metrics.

Tests cover:
- ``causal_response_score``: perfect causal model vs. no-response model.
- ``spurious_response_score``: always-responding vs. non-responding model.
- ``effect_ratio``: exact prediction → ratio=1.0; near-zero denominator guard.
- ``linearity_score``: perfectly linear → R²=1.0; degenerate cases.
- ``standard_metrics``: basic MSE/MAE/RMSE correctness.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from causal_eval.metrics import (
    causal_response_score,
    effect_ratio,
    linearity_score,
    spurious_response_score,
    standard_metrics,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_preds(pred_len: int = 96, n_vars: int = 7, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(pred_len, n_vars)).astype(np.float32)


# ---------------------------------------------------------------------------
# causal_response_score
# ---------------------------------------------------------------------------


class TestCausalResponseScore:
    def test_perfect_causal_model_high_score(self) -> None:
        """A model that amplifies exactly the expected response gets score ≈ 1."""
        pred_len, n_vars = 96, 7
        clean = np.zeros((pred_len, n_vars))
        # Variables 0 and 1 are expected to respond
        mask = np.array([True, True, False, False, False, False, False])
        intervention_mag = 1.0
        intervened = clean.copy()
        intervened[:, 0] += intervention_mag  # exactly the intervention size
        intervened[:, 1] += intervention_mag

        score = causal_response_score(clean, intervened, mask, intervention_mag)
        assert score == pytest.approx(1.0, abs=1e-5)

    def test_no_response_gives_zero_score(self) -> None:
        """A model that ignores interventions gets CRS = 0."""
        pred_len, n_vars = 96, 7
        clean = _make_preds(pred_len, n_vars, seed=0)
        mask = np.array([True, True, False, False, False, False, False])
        score = causal_response_score(clean, clean, mask, 1.0)
        assert score == 0.0

    def test_no_expected_response_vars_returns_zero(self) -> None:
        pred_len, n_vars = 96, 7
        clean = _make_preds(pred_len, n_vars)
        intervened = clean + 0.5
        mask = np.zeros(n_vars, dtype=bool)
        score = causal_response_score(clean, intervened, mask, 1.0)
        assert score == 0.0

    def test_score_clipped_to_one(self) -> None:
        """Over-reaction should still return ≤ 1.0."""
        pred_len, n_vars = 10, 3
        clean = np.zeros((pred_len, n_vars))
        intervened = clean.copy()
        intervened[:, 0] += 100.0  # massive over-reaction
        mask = np.array([True, False, False])
        score = causal_response_score(clean, intervened, mask, 1.0)
        assert 0.0 <= score <= 1.0

    def test_random_predictions_within_bounds(self) -> None:
        rng = np.random.default_rng(7)
        clean = rng.normal(size=(96, 7)).astype(np.float32)
        intervened = rng.normal(size=(96, 7)).astype(np.float32)
        mask = rng.integers(0, 2, size=7).astype(bool)
        score = causal_response_score(clean, intervened, mask, 0.5)
        assert 0.0 <= score <= 1.0


# ---------------------------------------------------------------------------
# spurious_response_score
# ---------------------------------------------------------------------------


class TestSpuriousResponseScore:
    def test_all_responding_wrongly_gives_high_score(self) -> None:
        """All variables react despite none being expected to; SRS should be high."""
        pred_len, n_vars = 96, 7
        clean = np.zeros((pred_len, n_vars))
        intervened = clean + 1.0
        mask = np.zeros(n_vars, dtype=bool)  # none expected to respond
        score = spurious_response_score(clean, intervened, mask, 1.0)
        assert score == pytest.approx(1.0, abs=1e-5)

    def test_no_spurious_response_gives_zero(self) -> None:
        """When non-causal variables don't change, SRS = 0."""
        pred_len, n_vars = 96, 7
        clean = _make_preds(pred_len, n_vars)
        mask = np.array([True, True, False, False, False, False, False])
        # Only expected-response vars change (irrelevant for SRS)
        intervened = clean.copy()
        intervened[:, 0] += 1.0
        intervened[:, 1] += 1.0
        score = spurious_response_score(clean, intervened, mask, 1.0)
        assert score == 0.0

    def test_all_expected_to_respond_returns_zero(self) -> None:
        """If all vars are expected to respond, there's no control group."""
        pred_len, n_vars = 96, 7
        clean = _make_preds(pred_len, n_vars)
        intervened = clean + 1.0
        mask = np.ones(n_vars, dtype=bool)
        score = spurious_response_score(clean, intervened, mask, 1.0)
        assert score == 0.0

    def test_score_within_bounds(self) -> None:
        rng = np.random.default_rng(3)
        clean = rng.normal(size=(96, 5)).astype(np.float32)
        intervened = rng.normal(size=(96, 5)).astype(np.float32)
        mask = np.array([True, False, False, True, False])
        score = spurious_response_score(clean, intervened, mask, 0.2)
        assert 0.0 <= score <= 1.0


# ---------------------------------------------------------------------------
# effect_ratio
# ---------------------------------------------------------------------------


class TestEffectRatio:
    def test_exact_prediction_gives_one(self) -> None:
        ratio = effect_ratio(predicted_effect=2.0, true_effect=2.0)
        assert ratio == pytest.approx(1.0, rel=1e-4)

    def test_under_response(self) -> None:
        ratio = effect_ratio(predicted_effect=0.5, true_effect=2.0)
        assert ratio < 1.0

    def test_over_response(self) -> None:
        ratio = effect_ratio(predicted_effect=4.0, true_effect=2.0)
        assert ratio > 1.0

    def test_zero_denominator_no_error(self) -> None:
        ratio = effect_ratio(predicted_effect=1.0, true_effect=0.0)
        # Should not raise; result is large but finite
        assert np.isfinite(ratio)

    def test_both_zero(self) -> None:
        ratio = effect_ratio(predicted_effect=0.0, true_effect=0.0)
        assert np.isfinite(ratio)


# ---------------------------------------------------------------------------
# linearity_score
# ---------------------------------------------------------------------------


class TestLinearityScore:
    def test_perfectly_linear_response(self) -> None:
        magnitudes = [0.05, 0.1, 0.2, 0.5]
        effects = [m * 3.0 for m in magnitudes]  # y = 3x exactly
        r2 = linearity_score(magnitudes, effects)
        assert r2 == pytest.approx(1.0, abs=1e-5)

    def test_constant_response_low_r2(self) -> None:
        magnitudes = [0.05, 0.1, 0.2, 0.5]
        effects = [0.3] * 4  # flat — terrible linear fit
        r2 = linearity_score(magnitudes, effects)
        assert r2 == pytest.approx(0.0, abs=1e-5)

    def test_fewer_than_two_points_returns_zero(self) -> None:
        r2 = linearity_score([0.1], [0.3])
        assert r2 == 0.0

    def test_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            linearity_score([0.1, 0.2], [0.3])

    def test_result_in_zero_one(self) -> None:
        rng = np.random.default_rng(99)
        magnitudes = [0.05, 0.1, 0.2, 0.5]
        effects = rng.normal(size=4).tolist()
        r2 = linearity_score(magnitudes, effects)
        assert 0.0 <= r2 <= 1.0


# ---------------------------------------------------------------------------
# standard_metrics
# ---------------------------------------------------------------------------


class TestStandardMetrics:
    def test_perfect_predictions(self) -> None:
        y = np.random.default_rng(5).normal(size=(96, 7)).astype(np.float32)
        m = standard_metrics(y, y)
        assert m["mse"] == pytest.approx(0.0, abs=1e-6)
        assert m["mae"] == pytest.approx(0.0, abs=1e-6)
        assert m["rmse"] == pytest.approx(0.0, abs=1e-6)

    def test_constant_offset(self) -> None:
        y = np.ones((96, 1), dtype=np.float32)
        pred = y + 2.0
        m = standard_metrics(pred, y)
        assert m["mse"] == pytest.approx(4.0, rel=1e-5)
        assert m["mae"] == pytest.approx(2.0, rel=1e-5)
        assert m["rmse"] == pytest.approx(2.0, rel=1e-5)

    def test_rmse_sqrt_mse(self) -> None:
        pred = _make_preds(seed=1)
        gt = _make_preds(seed=2)
        m = standard_metrics(pred, gt)
        assert m["rmse"] == pytest.approx(np.sqrt(m["mse"]), rel=1e-5)

    def test_shape_mismatch_raises(self) -> None:
        pred = np.ones((96, 7))
        gt = np.ones((96, 5))
        with pytest.raises(ValueError, match="Shape mismatch"):
            standard_metrics(pred, gt)
