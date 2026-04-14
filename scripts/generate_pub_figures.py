"""
scripts/generate_pub_figures.py
================================
Generate four publication figures + LaTeX table from saved results.

Figures
-------
1. Divergence Matrix heatmap (MSE, MAE, CRS, SRS, CSI, EffRatio) — 2 datasets
2. CSI bar chart — 4 models × 2 datasets side by side
3. Per-variable CRS heatmap (step only) — 2 datasets
4. Intervention response example — ETTh1, VAR vs iTransformer

Usage
-----
    python scripts/generate_pub_figures.py
"""
from __future__ import annotations
import sys, warnings, logging
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING)

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

matplotlib.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.labelsize": 10, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "figure.dpi": 150,
    "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False,
})

OUT = Path("results/figures")
OUT.mkdir(parents=True, exist_ok=True)

PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
MODEL_ORDER = ["VAR", "iTransformer", "PatchTST", "DLinear"]
MODEL_COLORS = dict(zip(MODEL_ORDER, PALETTE))

def savefig(fig: plt.Figure, stem: str) -> None:
    for ext in ("png", "pdf"):
        p = OUT / f"{stem}.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight")
    print(f"  Saved {stem}.{{png,pdf}}")

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
print("Loading results ...", flush=True)
from causal_eval.dataset_loader import DatasetLoader
from causal_eval.interventions  import Interventions

loader_e = DatasetLoader(data_dir="data")
loader_e.load("ETTh1")
_, _, _ = loader_e.get_split("ETTh1", "train")
test_etth1, _, _ = loader_e.get_split("ETTh1", "test")
vars_etth1 = loader_e.var_names("ETTh1")

loader_j = DatasetLoader(data_dir="data")
loader_j.load("JenaClimate")
_, _, _ = loader_j.get_split("JenaClimate", "train")
test_jena, _, _ = loader_j.get_split("JenaClimate", "test")
vars_jena = loader_j.var_names("JenaClimate")

# Causal results
etth1_df = pd.concat([
    pd.read_csv("results/results_1775930102.csv"),
    pd.read_csv("results/results_1775995556.csv"),
], ignore_index=True)
etth1_df["dataset"] = "ETTh1"

jena_df = pd.read_csv("results/results_combined_1776025560.csv")
jena_df["dataset"] = "JenaClimate"

# ---------------------------------------------------------------------------
# Load model checkpoints (for MSE/MAE and response example)
# ---------------------------------------------------------------------------
print("Loading model checkpoints ...", flush=True)

from models.var_wrapper          import VARWrapper
from models.dlinear_wrapper      import DLinearWrapper
from models.patchtst_wrapper     import PatchTSTWrapper
from models.itransformer_wrapper import iTransformerWrapper

COMMON = dict(seq_len=96, pred_len=96, n_vars=7,
              d_model=64, n_heads=8, e_layers=2, d_ff=128)

models_etth1 = {
    "VAR":          VARWrapper.from_pretrained(
                        "checkpoints/ETTh1_VAR_model.joblib", pred_len=96),
    "DLinear":      DLinearWrapper.from_pretrained(
                        "checkpoints/ETTh1_DLinear_model.pt", **COMMON),
    "PatchTST":     PatchTSTWrapper.from_pretrained(
                        "checkpoints/ETTh1_PatchTST_model.pt",
                        patch_len=16, stride=8, **COMMON),
    "iTransformer": iTransformerWrapper.from_pretrained(
                        "checkpoints/ETTh1_iTransformer_model.pt", **COMMON),
}
models_jena = {
    "VAR":          VARWrapper.from_pretrained(
                        "checkpoints/JenaClimate_VAR_model.joblib", pred_len=96),
    "DLinear":      DLinearWrapper.from_pretrained(
                        "checkpoints/JenaClimate_DLinear_model.pt", **COMMON),
    "PatchTST":     PatchTSTWrapper.from_pretrained(
                        "checkpoints/JenaClimate_PatchTST_model.pt",
                        patch_len=16, stride=8, **COMMON),
    "iTransformer": iTransformerWrapper.from_pretrained(
                        "checkpoints/JenaClimate_iTransformer_model.pt", **COMMON),
}

# ---------------------------------------------------------------------------
# Compute MSE / MAE on test windows (200 samples, same RNG as evaluator)
# ---------------------------------------------------------------------------
def compute_forecast_metrics(
    models: dict, test_data: np.ndarray, n_samples: int = 200, seed: int = 42
) -> pd.DataFrame:
    seq_len, pred_len = 96, 96
    rng = np.random.default_rng(seed)
    max_start = len(test_data) - seq_len - pred_len
    starts = rng.integers(0, max_start, size=n_samples)
    rows = []
    for name, model in models.items():
        mses, maes = [], []
        for s in starts:
            x = test_data[s : s + seq_len]
            y = test_data[s + seq_len : s + seq_len + pred_len]
            yhat = model.predict(x)
            mses.append(np.mean((yhat - y) ** 2))
            maes.append(np.mean(np.abs(yhat - y)))
        rows.append({"model": name, "mse": np.mean(mses), "mae": np.mean(maes)})
    return pd.DataFrame(rows).set_index("model")

print("Computing MSE/MAE (ETTh1) ...", flush=True)
fm_etth1 = compute_forecast_metrics(models_etth1, test_etth1)
print("Computing MSE/MAE (JenaClimate) ...", flush=True)
fm_jena  = compute_forecast_metrics(models_jena,  test_jena)

# ---------------------------------------------------------------------------
# Build pivot tables for all metrics
# ---------------------------------------------------------------------------
def build_pivot(causal_df: pd.DataFrame, fm: pd.DataFrame) -> pd.DataFrame:
    agg = causal_df.groupby("model")[["crs", "srs", "effect_ratio"]].mean()
    agg["csi"] = (agg["crs"] / agg["srs"].replace(0, np.nan)).fillna(0)
    pivot = agg.join(fm[["mse", "mae"]])
    return pivot.reindex([m for m in MODEL_ORDER if m in pivot.index])

pivot_etth1 = build_pivot(etth1_df, fm_etth1)
pivot_jena  = build_pivot(jena_df,  fm_jena)

METRIC_LABELS = {
    "mse":          "MSE",
    "mae":          "MAE",
    "crs":          "CRS (↑)",
    "srs":          "SRS (↓)",
    "csi":          "CSI (↑)",
    "effect_ratio": "Effect\nRatio",
}
METRIC_COLS   = list(METRIC_LABELS.keys())
LOWER_BETTER  = {"mse", "mae", "srs"}


# ===========================================================================
# FIGURE 1 — Divergence Matrix (MSE, MAE, CRS, SRS, CSI, EffRatio)
# ===========================================================================
print("\n[1] Divergence Matrix ...", flush=True)

def _norm_col(series: pd.Series, lower_better: bool) -> pd.Series:
    lo, hi = series.min(), series.max()
    if hi == lo:
        return pd.Series(0.5, index=series.index)
    normed = (series - lo) / (hi - lo)
    return 1 - normed if lower_better else normed

fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
for ax, (pivot, ds_name) in zip(axes, [
    (pivot_etth1, "ETTh1"),
    (pivot_jena,  "JenaClimate"),
]):
    n_models  = len(pivot)
    n_metrics = len(METRIC_COLS)
    cell_vals  = np.zeros((n_models, n_metrics))
    cell_norms = np.zeros((n_models, n_metrics))
    for j, col in enumerate(METRIC_COLS):
        vals = pivot[col]
        cell_vals[:, j]  = vals.values
        cell_norms[:, j] = _norm_col(vals, col in LOWER_BETTER).values

    im = ax.imshow(cell_norms, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(n_metrics))
    ax.set_xticklabels([METRIC_LABELS[c] for c in METRIC_COLS], fontsize=8)
    ax.set_yticks(range(n_models))
    ax.set_yticklabels(pivot.index.tolist(), fontsize=9)
    ax.set_title(ds_name, fontsize=11, fontweight="bold", pad=8)

    for i in range(n_models):
        for j, col in enumerate(METRIC_COLS):
            v = cell_vals[i, j]
            txt = f"{v:.3f}" if col not in ("mse", "mae") else f"{v:.4f}"
            brightness = cell_norms[i, j]
            color = "black" if 0.25 < brightness < 0.75 else (
                "white" if brightness <= 0.25 else "black")
            ax.text(j, i, txt, ha="center", va="center",
                    fontsize=7.5, fontweight="bold", color=color)

    # column separator lines
    for j in range(1, n_metrics):
        ax.axvline(j - 0.5, color="white", lw=1.5)
    for i in range(1, n_models):
        ax.axhline(i - 0.5, color="white", lw=0.8)

fig.suptitle("Causal-Predictive Divergence Matrix", fontsize=13,
             fontweight="bold", y=1.02)
plt.colorbar(im, ax=axes, shrink=0.75, label="Normalised score (green = better)")
plt.tight_layout()
savefig(fig, "fig1_divergence_matrix")
plt.close(fig)


# ===========================================================================
# FIGURE 2 — CSI bar chart: 4 models × 2 datasets
# ===========================================================================
print("[2] CSI bar chart ...", flush=True)

csi_data = pd.DataFrame({
    "ETTh1":       pivot_etth1["csi"],
    "JenaClimate": pivot_jena["csi"],
})

x = np.arange(len(MODEL_ORDER))
width = 0.35
fig, ax = plt.subplots(figsize=(7, 4))
b1 = ax.bar(x - width/2, csi_data["ETTh1"],       width, label="ETTh1",
            color="#0072B2", alpha=0.85, edgecolor="white", linewidth=0.8)
b2 = ax.bar(x + width/2, csi_data["JenaClimate"], width, label="JenaClimate",
            color="#E69F00", alpha=0.85, edgecolor="white", linewidth=0.8)

for bar in list(b1) + list(b2):
    h = bar.get_height()
    if h > 0.005:
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.004,
                f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)

ax.set_xticks(x)
ax.set_xticklabels(MODEL_ORDER)
ax.set_ylabel("CSI  =  CRS / SRS  (↑ higher is better)")
ax.set_ylim(0, max(csi_data.values.max() * 1.25, 0.05))
ax.set_title("Causal Selectivity Index by model and dataset", fontweight="bold")
ax.legend(frameon=False)
ax.axhline(0, color="gray", lw=0.5)
plt.tight_layout()
savefig(fig, "fig2_csi_bar")
plt.close(fig)


# ===========================================================================
# FIGURE 3 — Per-variable CRS heatmap (step interventions only)
# ===========================================================================
print("[3] Per-variable CRS heatmap ...", flush=True)

def make_var_crs_pivot(causal_df: pd.DataFrame, var_names: list[str]) -> pd.DataFrame:
    step = causal_df[causal_df["intervention_type"] == "step"]
    piv  = step.groupby(["var_name", "model"])["crs"].mean().unstack("model")
    piv  = piv.reindex(index=var_names,
                       columns=[m for m in MODEL_ORDER if m in piv.columns])
    return piv.fillna(0)

piv_var_etth1 = make_var_crs_pivot(etth1_df, vars_etth1)
piv_var_jena  = make_var_crs_pivot(jena_df,  vars_jena)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, (piv, ds_name) in zip(axes, [
    (piv_var_etth1, "ETTh1"),
    (piv_var_jena,  "JenaClimate"),
]):
    vmax = max(piv_var_etth1.values.max(), piv_var_jena.values.max())
    sns.heatmap(
        piv, ax=ax, cmap="YlOrRd", vmin=0, vmax=vmax,
        annot=True, fmt=".3f", annot_kws={"size": 8, "weight": "bold"},
        linewidths=0.5, linecolor="white",
        cbar_kws={"shrink": 0.8, "label": "CRS"},
    )
    ax.set_title(f"{ds_name} — CRS per intervened variable (step)",
                 fontsize=10, fontweight="bold", pad=8)
    ax.set_xlabel("Model")
    ax.set_ylabel("Intervened variable")
    ax.tick_params(axis="x", rotation=20)
    ax.tick_params(axis="y", rotation=0)

fig.suptitle("Per-variable Causal Response Score — step interventions",
             fontsize=12, fontweight="bold", y=1.01)
plt.tight_layout()
savefig(fig, "fig3_pervar_crs_heatmap")
plt.close(fig)


# ===========================================================================
# FIGURE 4 — Intervention response example (ETTh1, VAR vs iTransformer)
#   Find the window where they diverge most on OT (the most downstream var)
# ===========================================================================
print("[4] Intervention response example ...", flush=True)

SEQ, PRED = 96, 96
rng = np.random.default_rng(42)
starts = rng.integers(0, len(test_etth1) - SEQ - PRED, size=200)

iv       = Interventions(seed=42)
hufl_idx = vars_etth1.index("HUFL")
ot_idx   = vars_etth1.index("OT")
START_T  = SEQ // 2  # intervene at midpoint

best_divergence = -1.0
best_idx        = 0

for s in starts:
    window = test_etth1[s : s + SEQ]
    iv_result = iv.step_intervention(window.copy(), var_idx=hufl_idx,
                                     magnitude=0.2, start_time=START_T)
    intervened = iv_result.data

    delta_var = (models_etth1["VAR"].predict(intervened)
                 - models_etth1["VAR"].predict(window))
    delta_itf = (models_etth1["iTransformer"].predict(intervened)
                 - models_etth1["iTransformer"].predict(window))

    div = abs(delta_var[:, ot_idx].mean() - delta_itf[:, ot_idx].mean())
    if div > best_divergence:
        best_divergence = div
        best_idx = s

# Re-run with the best window
window     = test_etth1[best_idx : best_idx + SEQ]
iv_result  = iv.step_intervention(window.copy(), var_idx=hufl_idx,
                                  magnitude=0.2, start_time=START_T)
intervened = iv_result.data

base_var   = models_etth1["VAR"].predict(window)
intv_var   = models_etth1["VAR"].predict(intervened)
base_itf   = models_etth1["iTransformer"].predict(window)
intv_itf   = models_etth1["iTransformer"].predict(intervened)

t = np.arange(PRED)

fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
plot_vars = [("HUFL", hufl_idx, "intervened"), ("OT", ot_idx, "causal child")]

for col, (vname, vidx, role) in enumerate(plot_vars):
    # top row: raw predictions
    ax = axes[0, col]
    ax.plot(t, base_var[:, vidx],  color="#0072B2", lw=1.5, ls="--",
            label="VAR (baseline)", alpha=0.7)
    ax.plot(t, intv_var[:, vidx],  color="#0072B2", lw=2.0,
            label="VAR (intervened)")
    ax.plot(t, base_itf[:, vidx],  color="#E69F00", lw=1.5, ls="--",
            label="iTransformer (baseline)", alpha=0.7)
    ax.plot(t, intv_itf[:, vidx],  color="#E69F00", lw=2.0,
            label="iTransformer (intervened)")
    ax.set_title(f"{vname}  [{role}] — predictions", fontsize=9, fontweight="bold")
    ax.set_ylabel("Normalised value")
    if col == 0:
        ax.legend(fontsize=7, loc="upper left", frameon=False)

    # bottom row: delta (intervened − baseline)
    ax2 = axes[1, col]
    ax2.fill_between(t, intv_var[:, vidx] - base_var[:, vidx],
                     alpha=0.35, color="#0072B2", label="VAR delta")
    ax2.fill_between(t, intv_itf[:, vidx] - base_itf[:, vidx],
                     alpha=0.35, color="#E69F00", label="iTransformer delta")
    ax2.plot(t, intv_var[:, vidx] - base_var[:, vidx],  color="#0072B2", lw=1.5)
    ax2.plot(t, intv_itf[:, vidx] - base_itf[:, vidx],  color="#E69F00", lw=1.5)
    ax2.axhline(0, color="gray", lw=0.6, ls=":")
    ax2.set_title(f"{vname} — prediction delta (intervened - baseline)", fontsize=9)
    ax2.set_ylabel("Delta (normalised)")
    ax2.set_xlabel("Forecast horizon (steps)")
    if col == 0:
        ax2.legend(fontsize=7, frameon=False)

fig.suptitle(
    "ETTh1: Step intervention on HUFL (+0.2 at t=48)\n"
    "Window chosen to maximise VAR vs iTransformer divergence on OT response",
    fontsize=11, fontweight="bold",
)
plt.tight_layout()
savefig(fig, "fig4_intervention_response")
plt.close(fig)


# ===========================================================================
# LATEX TABLE — Divergence Matrix
# ===========================================================================
print("[LaTeX] Generating table ...", flush=True)

def build_latex(pivot: pd.DataFrame, ds_name: str) -> str:
    cols = METRIC_COLS
    header_labs = [METRIC_LABELS[c].replace("\n", " ") for c in cols]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        f"\\caption{{Causal-Predictive Divergence Matrix — {ds_name}. "
        r"CRS/CSI/Effect Ratio: higher is better ($\uparrow$). "
        r"MSE/MAE/SRS: lower is better ($\downarrow$). "
        r"CSI = CRS/SRS.}",
        f"\\label{{tab:divergence_{ds_name.lower().replace(' ','')}}}",
        r"\begin{tabular}{l" + "r" * len(cols) + r"}",
        r"\toprule",
        "Model & " + " & ".join(header_labs) + r" \\",
        r"\midrule",
    ]
    for model in MODEL_ORDER:
        if model not in pivot.index:
            continue
        row = pivot.loc[model]
        vals = []
        for col in cols:
            v = row[col]
            if col in ("mse", "mae"):
                vals.append(f"{v:.4f}")
            else:
                vals.append(f"{v:.4f}")
        # bold best value per column
        lines.append(f"{model} & " + " & ".join(vals) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)

latex_etth1 = build_latex(pivot_etth1, "ETTh1")
latex_jena  = build_latex(pivot_jena,  "JenaClimate")
latex_path  = OUT / "divergence_matrix.tex"
latex_path.write_text(latex_etth1 + "\n\n" + latex_jena, encoding="utf-8")
print(f"  Saved divergence_matrix.tex")

# ===========================================================================
# Summary
# ===========================================================================
print("\n=== All figures saved ===")
for p in sorted(OUT.glob("fig*.png")):
    print(f"  {p.name:<50s}  {p.stat().st_size // 1024:>4d} KB")
print(f"  {'divergence_matrix.tex':<50s}  {latex_path.stat().st_size // 1024:>4d} KB")
