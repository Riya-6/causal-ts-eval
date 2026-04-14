#!/usr/bin/env bash
# scripts/reproduce_all.sh
# =========================
# End-to-end reproduction script for Causal-TS-Eval.
#
# Runs every step from raw data download through to figures and LaTeX table.
# Expected runtime: 60–90 minutes on CPU (dominated by DL model training).
#
# Usage:
#   bash scripts/reproduce_all.sh
#
# Optional: set MODELS or DATASETS to restrict the run, e.g.:
#   MODELS="VAR DLinear" bash scripts/reproduce_all.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT}"

MODELS="${MODELS:-VAR DLinear PatchTST iTransformer}"
DATASETS="${DATASETS:-ETTh1 JenaClimate}"

echo "========================================================"
echo "  Causal-TS-Eval  —  full reproduction"
echo "  Models:   ${MODELS}"
echo "  Datasets: ${DATASETS}"
echo "========================================================"

# -----------------------------------------------------------------------
# Step 1 — Download data + compute ground truth causal graphs
# -----------------------------------------------------------------------
echo ""
echo ">>> Step 1: Download data and compute ground truth graphs"
python scripts/generate_ground_truth.py \
    --config configs/experiment_config.yaml \
    --datasets ${DATASETS} \
    --max-lag 10 \
    --output-dir results/ground_truth/

# -----------------------------------------------------------------------
# Step 2 — Train all models on all datasets and run evaluation
# -----------------------------------------------------------------------
echo ""
echo ">>> Step 2: Train models and run causal evaluation"
python scripts/run_evaluation.py \
    --config configs/experiment_config.yaml \
    --models ${MODELS} \
    --datasets ${DATASETS} \
    --output-dir results/ \
    --checkpoint-dir checkpoints/ \
    --gt-dir results/ground_truth/

# -----------------------------------------------------------------------
# Step 3 — Generate publication figures
# -----------------------------------------------------------------------
echo ""
echo ">>> Step 3: Generate figures"
python scripts/generate_figures.py \
    --results-dir results/ \
    --output-dir results/figures/ \
    --gt-dir results/ground_truth/

# -----------------------------------------------------------------------
# Step 4 — Generate extended figures + LaTeX table
# -----------------------------------------------------------------------
echo ""
echo ">>> Step 4: Generate LaTeX table and extended figures"
python scripts/generate_pub_figures.py

echo ""
echo "========================================================"
echo "  Done.  Outputs:"
echo "    results/results_combined_*.csv  — raw metrics"
echo "    results/figures/               — PNG + PDF figures"
echo "    results/figures/divergence_matrix.tex — LaTeX table"
echo "========================================================"
