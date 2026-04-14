"""
causal_eval.visualization
=========================
Publication-quality figures for the causal evaluation results.

Conventions
-----------
* ``save_path`` — stem path (no extension).  Each function saves both PNG
  (300 DPI) and PDF with ``bbox_inches="tight"``.
* Every function returns the ``Figure`` for notebook embedding.
* Figures follow a consistent colour palette and use LaTeX-safe labels.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import matplotlib
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global style
# ---------------------------------------------------------------------------
matplotlib.rcParams.update(
    {
        "font.family":        "DejaVu Sans",
        "font.size":          11,
        "axes.titlesize":     12,
        "axes.titleweight":   "bold",
        "axes.labelsize":     11,
        "xtick.labelsize":    9,
        "ytick.labelsize":    9,
        "legend.fontsize":    9,
        "figure.dpi":         150,
        "savefig.dpi":        300,
        "axes.spines.top":    False,
        "axes.spines.right":  False,
    }
)
sns.set_theme(style="whitegrid", palette="colorblind")

# Colorblind-safe palette (6 models + headroom)
_PALETTE = [
    "#0072B2", "#E69F00", "#009E73",
    "#CC79A7", "#56B4E9", "#D55E00", "#F0E442",
]
_LOWER_IS_BETTER = {"srs", "mse", "mae", "rmse"}

# Readable metric display names
_METRIC_LABELS = {
    "crs":          "CRS (causal response, ↑)",
    "srs":          "SRS (spurious response, ↓)",
    "effect_ratio": "Effect ratio (→ 1.0)",
}

_IV_LABELS = {
    "step":                   "Step",
    "pulse":                  "Pulse",
    "counterfactual_removal": "CF-Removal",
}


def _save(fig: plt.Figure, save_path: str | Path | None) -> None:
    if save_path is None:
        return
    p = Path(save_path).with_suffix("")
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(p) + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(str(p) + ".pdf",            bbox_inches="tight")
    logger.info("Figure saved: %s.{png,pdf}", p)


# ---------------------------------------------------------------------------
# 1.  Causal-Predictive Divergence Matrix
# ---------------------------------------------------------------------------

def plot_divergence_matrix(
    results_df: pd.DataFrame,
    metrics: Sequence[str] = ("crs", "srs", "effect_ratio"),
    dataset_filter: str | None = None,
    iv_filter: str | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Heatmap: models × metrics (one column per metric, colour-coded).

    Green = good end of the scale.  Red = bad end.  Works for any number
    of models and supports optional filtering by dataset / intervention type.

    Parameters
    ----------
    results_df   : raw results DataFrame from ``CausalEvaluator.run()``.
    metrics      : columns to include.
    dataset_filter : if given, restrict to this dataset name.
    iv_filter    : if given, restrict to this intervention_type.
    save_path    : stem path for PNG + PDF output.
    """
    df = results_df.copy()
    if dataset_filter:
        df = df[df["dataset"] == dataset_filter]
    if iv_filter:
        df = df[df["intervention_type"] == iv_filter]

    pivot = df.groupby("model")[list(metrics)].mean()
    pivot = pivot.sort_values("crs", ascending=False)   # best CRS on top

    n_models, n_metrics = pivot.shape
    fig_w = max(2.5 * n_metrics, 6)
    fig_h = max(0.6 * n_models + 1.8, 3.0)
    fig, axes = plt.subplots(1, n_metrics, figsize=(fig_w, fig_h), squeeze=False)

    for ax, col in zip(axes[0], metrics):
        cmap = "RdYlGn_r" if col in _LOWER_IS_BETTER else "RdYlGn"
        g = sns.heatmap(
            pivot[[col]],
            ax=ax,
            annot=True,
            fmt=".3f",
            annot_kws={"size": 10, "weight": "bold"},
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
            linewidths=0.6,
            linecolor="white",
            cbar=True,
            cbar_kws={"shrink": 0.75, "label": ""},
        )
        ax.set_title(_METRIC_LABELS.get(col, col.upper()), fontsize=10, pad=8)
        ax.set_ylabel("Model" if ax is axes[0][0] else "", fontsize=10)
        ax.set_xlabel("")
        ax.tick_params(axis="x", bottom=False, labelbottom=False)

    ds_tag = f" — {dataset_filter}" if dataset_filter else ""
    iv_tag = f" ({_IV_LABELS.get(iv_filter, iv_filter)} only)" if iv_filter else ""
    fig.suptitle(
        f"Causal-Predictive Divergence Matrix{ds_tag}{iv_tag}",
        fontsize=13, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    _save(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# 2.  Per-intervention-type grouped bar chart
# ---------------------------------------------------------------------------

def plot_intervention_breakdown(
    results_df: pd.DataFrame,
    metric: str = "crs",
    dataset_filter: str | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Grouped bar chart: models × intervention types for one metric.

    Parameters
    ----------
    metric        : ``"crs"``, ``"srs"``, or ``"effect_ratio"``.
    dataset_filter : restrict to a single dataset if given.
    """
    df = results_df.copy()
    if dataset_filter:
        df = df[df["dataset"] == dataset_filter]

    iv_types = [iv for iv in ["step", "pulse", "counterfactual_removal"]
                if iv in df["intervention_type"].unique()]
    models   = sorted(df["model"].unique())
    n_models = len(models)
    n_iv     = len(iv_types)

    agg = (
        df.groupby(["model", "intervention_type"])[metric]
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(max(7, 1.5 * n_models * n_iv), 4.5))
    bar_w   = 0.8 / n_iv
    x       = np.arange(n_models)
    colors  = _PALETTE[:n_iv]

    for k, iv in enumerate(iv_types):
        vals = []
        for m in models:
            row = agg[(agg.model == m) & (agg.intervention_type == iv)]
            vals.append(float(row[metric].iloc[0]) if len(row) else 0.0)
        bars = ax.bar(x + k * bar_w - (n_iv - 1) * bar_w / 2, vals,
                      width=bar_w * 0.88, color=colors[k],
                      label=_IV_LABELS.get(iv, iv), zorder=3)
        for bar, v in zip(bars, vals):
            if v > 0.01:
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01,
                        f"{v:.3f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylabel(_METRIC_LABELS.get(metric, metric.upper()), fontsize=10)
    ax.set_ylim(0, min(ax.get_ylim()[1] * 1.15, 1.15))
    ax.legend(title="Intervention", fontsize=9, title_fontsize=9)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.grid(axis="y", alpha=0.4)

    ds_tag = f" — {dataset_filter}" if dataset_filter else ""
    ax.set_title(f"{_METRIC_LABELS.get(metric, metric.upper())} by Intervention Type{ds_tag}",
                 fontsize=12)
    plt.tight_layout()
    _save(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# 3.  Cross-dataset comparison
# ---------------------------------------------------------------------------

def plot_cross_dataset_comparison(
    results_df: pd.DataFrame,
    metrics: Sequence[str] = ("crs", "srs"),
    iv_filter: str = "step",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Side-by-side bar chart comparing models across datasets (step only).

    One subplot per metric, datasets shown as colour-coded bar groups.
    """
    df = results_df[results_df["intervention_type"] == iv_filter].copy()
    datasets = sorted(df["dataset"].unique())
    models   = sorted(df["model"].unique())

    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=(5.5 * n_metrics, 4.5), sharey=False)
    if n_metrics == 1:
        axes = [axes]

    colors   = _PALETTE[:len(datasets)]
    bar_w    = 0.8 / len(datasets)
    x        = np.arange(len(models))

    for ax, metric in zip(axes, metrics):
        for k, ds in enumerate(datasets):
            sub = df[df["dataset"] == ds]
            agg = sub.groupby("model")[metric].mean()
            vals = [float(agg.get(m, 0.0)) for m in models]
            bars = ax.bar(x + k * bar_w - (len(datasets) - 1) * bar_w / 2,
                          vals, width=bar_w * 0.88,
                          color=colors[k], label=ds, zorder=3)
            for bar, v in zip(bars, vals):
                if v > 0.01:
                    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.008,
                            f"{v:.3f}", ha="center", va="bottom", fontsize=7)

        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=9, rotation=20, ha="right")
        ax.set_ylabel(_METRIC_LABELS.get(metric, metric.upper()), fontsize=10)
        ax.set_ylim(0, min(ax.get_ylim()[1] * 1.2, 1.25))
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
        ax.legend(title="Dataset", fontsize=9)
        ax.grid(axis="y", alpha=0.4)
        ax.set_title(f"{_METRIC_LABELS.get(metric, metric.upper())} ({_IV_LABELS.get(iv_filter, iv_filter)})",
                     fontsize=11)

    fig.suptitle("Cross-Dataset Causal Capability Comparison", fontsize=13,
                 fontweight="bold")
    plt.tight_layout()
    _save(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# 4.  Linearity analysis  (extracted directly from results DataFrame)
# ---------------------------------------------------------------------------

def plot_linearity_analysis(
    results_df: pd.DataFrame,
    dataset_filter: str | None = None,
    iv_type: str = "step",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Magnitude → predicted-effect scatter with linear fit per model.

    Extracts data directly from the raw results DataFrame: for each
    (model, magnitude) combination the mean ``effect_ratio`` value is used
    as the observed effect (already normalised by magnitude × sigma, so a
    slope of 1 means perfect proportionality).

    Parameters
    ----------
    results_df    : raw results from ``CausalEvaluator.run()``.
    dataset_filter: restrict to one dataset.
    iv_type       : intervention type to analyse (default ``"step"``).
    """
    df = results_df[results_df["intervention_type"] == iv_type].copy()
    if dataset_filter:
        df = df[df["dataset"] == dataset_filter]
    df = df.dropna(subset=["magnitude", "effect_ratio"])

    models  = sorted(df["model"].unique())
    n       = len(models)
    ncols   = min(3, n)
    nrows   = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(4.8 * ncols, 3.8 * nrows),
                              squeeze=False)
    axes_flat = axes.flatten()
    colors = {m: _PALETTE[i % len(_PALETTE)] for i, m in enumerate(models)}

    for ax, model in zip(axes_flat, models):
        sub  = df[df["model"] == model]
        agg  = sub.groupby("magnitude")["effect_ratio"].agg(["mean", "std"]).reset_index()
        mags = agg["magnitude"].values
        effs = agg["mean"].values
        errs = agg["std"].fillna(0).values

        col = colors[model]
        ax.errorbar(mags, effs, yerr=errs, fmt="o", color=col,
                    capsize=4, capthick=1.5, elinewidth=1.2,
                    markersize=7, zorder=4, label="Mean ± std")

        if len(mags) >= 2:
            reg = LinearRegression().fit(mags.reshape(-1, 1), effs)
            fit_y = reg.predict(np.linspace(0, mags.max() * 1.1, 80).reshape(-1, 1))
            r2    = max(0.0, reg.score(mags.reshape(-1, 1), effs))
            ax.plot(np.linspace(0, mags.max() * 1.1, 80), fit_y,
                    color=col, linewidth=2, linestyle="--", alpha=0.8,
                    label=f"Linear fit (R²={r2:.3f})")
            ax.legend(fontsize=8)

        # Ideal proportionality reference
        x_ref = np.linspace(0, mags.max() * 1.1, 2)
        ax.plot(x_ref, x_ref, color="grey", linewidth=1,
                linestyle=":", alpha=0.6, label="Ideal (slope=1)")

        ax.set_xlabel("Intervention magnitude (σ units)", fontsize=9)
        ax.set_ylabel("Effect ratio", fontsize=9)
        ax.set_title(model, fontsize=11, fontweight="bold")
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)

    for j in range(n, len(axes_flat)):
        axes_flat[j].set_visible(False)

    ds_tag = f" — {dataset_filter}" if dataset_filter else ""
    fig.suptitle(f"Linearity of Causal Response (step interventions){ds_tag}",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# 5.  Radar / spider chart
# ---------------------------------------------------------------------------

def plot_model_comparison_radar(
    results_df: pd.DataFrame,
    model_names: list[str] | None = None,
    metrics: Sequence[str] = ("crs", "srs", "effect_ratio"),
    dataset_filter: str | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Spider chart: each model is a polygon, outward = better."""
    df = results_df.copy()
    if dataset_filter:
        df = df[df["dataset"] == dataset_filter]

    pivot = df.groupby("model")[list(metrics)].mean()
    if model_names:
        pivot = pivot.loc[[m for m in model_names if m in pivot.index]]
    pivot = pivot.sort_index()

    # Invert lower-is-better metrics so outward always means better
    display = pivot.copy()
    for col in metrics:
        if col in _LOWER_IS_BETTER:
            display[col] = (1.0 - display[col].clip(0, 1))

    N      = len(metrics)
    angles = [i / N * 2 * np.pi for i in range(N)]
    angles += angles[:1]

    cat_labels = [_METRIC_LABELS.get(m, m) for m in metrics]

    fig, ax = plt.subplots(figsize=(6.5, 6.5), subplot_kw={"polar": True})
    colors  = _PALETTE[:len(pivot)]

    for (mname, row), color in zip(display.iterrows(), colors):
        vals = row[list(metrics)].tolist()
        vals += vals[:1]
        ax.plot(angles, vals, linewidth=2.2, label=mname, color=color)
        ax.fill(angles, vals, alpha=0.12, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(cat_labels, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=7, color="grey")
    ax.yaxis.set_tick_params(labelsize=7)
    ax.grid(color="grey", alpha=0.3)

    ds_tag = f" ({dataset_filter})" if dataset_filter else ""
    ax.set_title(f"Causal Capability Radar{ds_tag}",
                 fontsize=13, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.42, 1.15), fontsize=9)
    plt.tight_layout()
    _save(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# 6.  Intervention response trace  (single window)
# ---------------------------------------------------------------------------

def plot_intervention_response(
    clean_preds: np.ndarray,
    intervened_preds: np.ndarray,
    var_names: list[str],
    intervention_var: int,
    should_respond_mask: np.ndarray | None = None,
    title: str = "",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Multi-panel: each variable's forecast, clean vs. intervened.

    Border colours: blue = intervened variable, orange = expected response,
    red = unexpected (spurious) response.
    """
    n_vars = clean_preds.shape[1]
    ncols  = min(4, n_vars)
    nrows  = int(np.ceil(n_vars / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 2.8 * nrows))
    axes = np.array(axes).flatten()
    t = np.arange(clean_preds.shape[0])

    for i in range(n_vars):
        ax = axes[i]
        ax.plot(t, clean_preds[:, i], color="#0072B2", linewidth=1.6,
                label="Clean")
        ax.plot(t, intervened_preds[:, i], color="#D55E00", linewidth=1.6,
                linestyle="--", label="Intervened")
        ax.set_title(var_names[i] if i < len(var_names) else f"var_{i}", fontsize=9)

        if i == intervention_var:
            bc, bw = "royalblue", 2.5
        elif should_respond_mask is not None and should_respond_mask[i]:
            bc, bw = "darkorange", 2.0
        elif (should_respond_mask is not None and not should_respond_mask[i]
              and np.abs(intervened_preds[:, i] - clean_preds[:, i]).mean() > 1e-4):
            bc, bw = "crimson", 2.0
        else:
            bc, bw = "lightgrey", 0.8

        for spine in ax.spines.values():
            spine.set_edgecolor(bc)
            spine.set_linewidth(bw)

        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
        ax.tick_params(labelsize=7)

    for j in range(n_vars, len(axes)):
        axes[j].set_visible(False)

    legend_handles = [
        mlines.Line2D([], [], color="#0072B2", label="Clean"),
        mlines.Line2D([], [], color="#D55E00", linestyle="--", label="Intervened"),
        mpatches.Patch(color="royalblue",  label="Intervention var"),
        mpatches.Patch(color="darkorange", label="Expected response"),
        mpatches.Patch(color="crimson",    label="Spurious response"),
    ]
    fig.legend(handles=legend_handles, loc="lower center",
               ncol=5, fontsize=8, bbox_to_anchor=(0.5, -0.03))

    suptitle = title or (
        f"Intervention on '{var_names[intervention_var] if intervention_var < len(var_names) else intervention_var}'"
    )
    fig.suptitle(suptitle, fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# 7.  Causal graph (network diagram)
# ---------------------------------------------------------------------------

def plot_causal_graph(
    adjacency_matrix: np.ndarray,
    var_names: list[str],
    title: str = "Causal Graph",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Directed network diagram of an adjacency matrix."""
    G = nx.DiGraph()
    n = len(var_names)
    G.add_nodes_from(range(n))
    for i in range(n):
        for j in range(n):
            if adjacency_matrix[i, j]:
                G.add_edge(i, j)

    labels = {i: var_names[i] for i in range(n)}
    k_val  = max(1.0, 2.0 / np.sqrt(n))
    pos    = nx.spring_layout(G, seed=42, k=k_val)

    fig_size = max(6, n * 0.9)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.75))

    node_colors = [_PALETTE[0]] * n
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                           node_size=900, alpha=0.9)
    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax,
                            font_size=8, font_color="white", font_weight="bold")
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#444444", arrows=True,
                           arrowsize=18, width=1.5,
                           connectionstyle="arc3,rad=0.12")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    _save(fig, save_path)
    return fig
