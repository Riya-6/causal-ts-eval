"""
causal_eval.evaluator
=====================
Orchestrates the full causal evaluation pipeline.

Usage
-----
>>> from causal_eval import CausalEvaluator
>>> evaluator = CausalEvaluator.from_config("configs/experiment_config.yaml")
>>> evaluator.run(models={"VAR": var_model_instance})
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
import yaml

from causal_eval.ground_truth import GroundTruth
from causal_eval.interventions import Interventions
from causal_eval.metrics import (
    causal_response_score,
    effect_ratio,
    linearity_score,
    spurious_response_score,
    standard_metrics,
)

logger = logging.getLogger(__name__)


class ModelInterface(Protocol):
    """Minimal interface every evaluated model must satisfy."""

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Produce a forecast.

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


class CausalEvaluator:
    """Run the causal evaluation protocol for one or more models.

    Parameters
    ----------
    config : dict
        Parsed experiment config (from ``experiment_config.yaml``).
    output_dir : Path
        Directory where results will be written.

    Attributes
    ----------
    seq_len : int
    pred_len : int
    num_samples : int
    seed : int
    """

    def __init__(self, config: dict[str, Any], output_dir: Path | None = None) -> None:
        self.config = config
        eval_cfg = config.get("evaluation", {})
        self.seq_len: int = eval_cfg.get("seq_len", 96)
        self.pred_len: int = eval_cfg.get("pred_len", 96)
        self.intervention_time_ratio: float = eval_cfg.get("intervention_time_ratio", 0.5)
        self.num_samples: int = eval_cfg.get("num_samples", 200)
        self.seed: int = eval_cfg.get("seed", 42)
        self.output_dir = Path(output_dir or config.get("output_dir", "results"))
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._iv = Interventions(seed=self.seed)
        self._rng = np.random.default_rng(self.seed)

        # Populated during run()
        self.results: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, config_path: str | Path) -> "CausalEvaluator":
        """Instantiate from a YAML config file.

        Parameters
        ----------
        config_path : str or Path
            Path to ``experiment_config.yaml``.

        Returns
        -------
        CausalEvaluator
        """
        config_path = Path(config_path)
        with config_path.open() as fh:
            config = yaml.safe_load(fh)
        logger.info("Loaded config from %s", config_path)
        return cls(config)

    # ------------------------------------------------------------------
    # Main evaluation entry point
    # ------------------------------------------------------------------

    def run(
        self,
        models: dict[str, ModelInterface],
        datasets: dict[str, tuple[np.ndarray, list[str]]],
        ground_truth_graphs: dict[str, GroundTruth],
    ) -> pd.DataFrame:
        """Run the full causal evaluation.

        Parameters
        ----------
        models : dict[str, ModelInterface]
            Mapping of model name → model instance.
        datasets : dict[str, tuple[np.ndarray, list[str]]]
            Mapping of dataset name → ``(data_array, var_names)``.
            ``data_array`` shape: ``(T, n_vars)``.
        ground_truth_graphs : dict[str, GroundTruth]
            Mapping of dataset name → ``GroundTruth`` instance (with at least
            one adjacency matrix already set).

        Returns
        -------
        pd.DataFrame
            Results table with one row per
            (model, dataset, intervention_type, var_idx, sample_idx).
        """
        intervention_cfg = self.config.get("intervention_types", [])
        start_time = int(self.seq_len * self.intervention_time_ratio)

        for dataset_name, (data, var_names) in datasets.items():
            gt = ground_truth_graphs[dataset_name]
            logger.info("Evaluating on dataset: %s", dataset_name)

            # Sample test windows
            windows = self._sample_windows(data)  # (num_samples, seq_len, n_vars)

            for model_name, model in models.items():
                logger.info("  Model: %s", model_name)
                self._evaluate_model(
                    model=model,
                    model_name=model_name,
                    dataset_name=dataset_name,
                    windows=windows,
                    var_names=var_names,
                    gt=gt,
                    intervention_cfg=intervention_cfg,
                    start_time=start_time,
                )

        results_df = pd.DataFrame(self.results)
        self._save_results(results_df)
        return results_df

    # ------------------------------------------------------------------
    # Per-model evaluation
    # ------------------------------------------------------------------

    def _evaluate_model(
        self,
        model: ModelInterface,
        model_name: str,
        dataset_name: str,
        windows: np.ndarray,
        var_names: list[str],
        gt: GroundTruth,
        intervention_cfg: list[dict[str, Any]],
        start_time: int,
    ) -> None:
        n_windows, _, n_vars = windows.shape

        # Choose adjacency matrix (prefer domain knowledge)
        adj = gt.domain_adj if gt.domain_adj is not None else gt.granger_adj
        if adj is None:
            logger.warning("No adjacency matrix for %s; skipping causal metrics.", dataset_name)
            adj = np.zeros((n_vars, n_vars), dtype=int)

        for iv_cfg in intervention_cfg:
            iv_type: str = iv_cfg["name"]
            magnitudes: list[float] = iv_cfg.get("magnitudes", [0.1])
            durations: list[int] = iv_cfg.get("durations", [12])
            is_cf_removal = (iv_type == "counterfactual_removal")

            for var_idx in range(n_vars):
                should_respond, _ = gt.expected_response_mask(var_idx, adj=adj)

                # Collect (magnitude, mean_effect) pairs for linearity score.
                # Only meaningful for additive interventions (step/pulse).
                effects_per_magnitude: dict[float, list[float]] = {m: [] for m in magnitudes}

                for sample_idx in range(n_windows):
                    window = windows[sample_idx]

                    # Clean prediction
                    try:
                        pred_clean = model.predict(window)
                    except Exception as exc:  # noqa: BLE001
                        logger.error("predict() failed: %s", exc)
                        continue

                    # Per-window std of the intervention variable (in normalised space).
                    sigma = float(np.std(window[:, var_idx])) or 1.0
                    # For counterfactual removal the "true effect" is the std of the
                    # suppressed variation after start_time, not magnitude * sigma.
                    if is_cf_removal:
                        post_std = float(np.std(window[start_time:, var_idx])) or sigma

                    for magnitude in magnitudes:
                        # ---- build intervened window ----
                        if iv_type == "step":
                            iv_result = self._iv.step_intervention(
                                window, var_idx, magnitude, start_time
                            )
                        elif iv_type == "pulse":
                            dur = durations[0] if durations else 12
                            iv_result = self._iv.pulse_intervention(
                                window, var_idx, magnitude, start_time, dur
                            )
                        elif is_cf_removal:
                            iv_result = self._iv.counterfactual_removal(
                                window, var_idx, start_time
                            )
                        else:
                            logger.warning("Unknown intervention type: %s", iv_type)
                            continue

                        # ---- intervened prediction ----
                        try:
                            pred_iv = model.predict(iv_result.data)
                        except Exception as exc:  # noqa: BLE001
                            logger.error("predict() on intervened data failed: %s", exc)
                            continue

                        # ---- effective normalisation scale ----
                        # For additive interventions: scale = magnitude * sigma.
                        # For counterfactual removal: scale = std of suppressed variation.
                        if is_cf_removal:
                            iv_scale = post_std
                        else:
                            iv_scale = magnitude * sigma

                        crs = causal_response_score(
                            pred_clean, pred_iv, should_respond, iv_scale
                        )
                        srs = spurious_response_score(
                            pred_clean, pred_iv, should_respond, iv_scale
                        )

                        pred_effect = float(np.mean(
                            np.abs(pred_iv[:, should_respond] - pred_clean[:, should_respond])
                        )) if should_respond.any() else 0.0

                        # effect_ratio is undefined for counterfactual removal
                        # (there is no scalar "true effect size" to compare against).
                        er = float("nan") if is_cf_removal else effect_ratio(
                            pred_effect, iv_scale
                        )

                        if not is_cf_removal:
                            effects_per_magnitude[magnitude].append(pred_effect)

                        row = {
                            "model": model_name,
                            "dataset": dataset_name,
                            "intervention_type": iv_type,
                            "var_idx": var_idx,
                            "var_name": (
                                var_names[var_idx] if var_idx < len(var_names)
                                else str(var_idx)
                            ),
                            "sample_idx": sample_idx,
                            "magnitude": magnitude if not is_cf_removal else float("nan"),
                            "crs": crs,
                            "srs": srs,
                            "effect_ratio": er,
                        }
                        self.results.append(row)

                # ---- linearity score (additive interventions with >= 2 magnitudes only) ----
                if not is_cf_removal and len(magnitudes) >= 2:
                    eff_means = [
                        float(np.mean(effects_per_magnitude[m]))
                        if effects_per_magnitude[m] else 0.0
                        for m in magnitudes
                    ]
                    ls = linearity_score(magnitudes, eff_means)
                    logger.debug(
                        "%s / %s / %s / var%d: linearity_score=%.4f",
                        model_name, dataset_name, iv_type, var_idx, ls,
                    )

    # ------------------------------------------------------------------
    # Aggregation and comparison
    # ------------------------------------------------------------------

    def aggregate(self, results_df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate raw results to per-model-dataset summary statistics.

        Parameters
        ----------
        results_df : pd.DataFrame
            Raw results from ``run()``.

        Returns
        -------
        pd.DataFrame
            Grouped means of ``crs``, ``srs``, ``effect_ratio`` per model/dataset.
        """
        group_cols = ["model", "dataset", "intervention_type"]
        agg = (
            results_df
            .groupby(group_cols)[["crs", "srs", "effect_ratio"]]
            .mean()
            .reset_index()
        )
        return agg

    def compare_models(self, results_df: pd.DataFrame) -> pd.DataFrame:
        """Build the Causal-Predictive Divergence Matrix.

        Returns a DataFrame suitable for the heatmap visualization, with
        models as rows and metrics as columns.

        Parameters
        ----------
        results_df : pd.DataFrame
            Raw results from ``run()``.

        Returns
        -------
        pd.DataFrame
            Shape ``(n_models, n_metrics)``.
        """
        pivot = (
            results_df
            .groupby("model")[["crs", "srs", "effect_ratio"]]
            .mean()
        )
        return pivot

    # ------------------------------------------------------------------
    # I/O helpers
    # ------------------------------------------------------------------

    def _sample_windows(self, data: np.ndarray) -> np.ndarray:
        """Sample ``self.num_samples`` non-overlapping windows from ``data``.

        Parameters
        ----------
        data : np.ndarray
            Shape ``(T, n_vars)``.

        Returns
        -------
        np.ndarray
            Shape ``(num_samples, seq_len, n_vars)``.
        """
        T = data.shape[0]
        window_len = self.seq_len + self.pred_len
        max_start = T - window_len
        if max_start <= 0:
            raise ValueError(
                f"Dataset too short ({T}) for seq_len={self.seq_len} + pred_len={self.pred_len}"
            )
        starts = self._rng.choice(max_start, size=min(self.num_samples, max_start), replace=False)
        windows = np.stack([data[s: s + self.seq_len] for s in starts])
        return windows

    def _save_results(self, results_df: pd.DataFrame) -> None:
        ts = int(time.time())
        csv_path = self.output_dir / f"results_{ts}.csv"
        json_path = self.output_dir / f"results_{ts}.json"
        results_df.to_csv(csv_path, index=False)
        results_df.to_json(json_path, orient="records", indent=2)
        logger.info("Results saved to %s and %s", csv_path, json_path)
