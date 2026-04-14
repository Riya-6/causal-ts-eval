"""
causal_eval — Model-agnostic causal evaluation for time-series forecasters.

Package layout
--------------
interventions   : Synthetic causal interventions (step, pulse, counterfactual).
ground_truth    : Granger / domain-knowledge causal graphs.
metrics         : CRS, SRS, effect ratio, linearity score, standard metrics.
evaluator       : Orchestrator that runs the full evaluation loop.
dataset_loader  : Download, cache, and window standard TS datasets.
visualization   : Publication-quality figures for the Divergence Matrix.
"""

from causal_eval.interventions import Interventions
from causal_eval.ground_truth import GroundTruth
from causal_eval.metrics import (
    causal_response_score,
    spurious_response_score,
    effect_ratio,
    linearity_score,
    standard_metrics,
)
from causal_eval.evaluator import CausalEvaluator
from causal_eval.dataset_loader import DatasetLoader

__version__ = "0.1.0"
__all__ = [
    "Interventions",
    "GroundTruth",
    "causal_response_score",
    "spurious_response_score",
    "effect_ratio",
    "linearity_score",
    "standard_metrics",
    "CausalEvaluator",
    "DatasetLoader",
]
