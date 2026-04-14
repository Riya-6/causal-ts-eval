"""
scripts/generate_figures.py
===========================
Generate all publication figures from a combined results CSV.

Reads the most recent ``results_combined_*.csv`` (or a specified path)
and writes every figure to ``results/figures/``.

Usage
-----
    python scripts/generate_figures.py
    python scripts/generate_figures.py --results results/results_combined_XYZ.csv
    python scripts/generate_figures.py --results results/results_combined_XYZ.csv \\
        --output-dir results/figures
"""

from __future__ import annotations

import argparse
import io as _io
import logging
import sys
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.logging import RichHandler

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from causal_eval.visualization import (
    plot_causal_graph,
    plot_cross_dataset_comparison,
    plot_divergence_matrix,
    plot_intervention_breakdown,
    plot_linearity_analysis,
    plot_model_comparison_radar,
)

console = Console(
    highlight=False,
    file=_io.TextIOWrapper(
        _io.open(1, "wb"), encoding="utf-8", write_through=True
    ),
)
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[RichHandler(console=console, rich_tracebacks=True)],
)
logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate publication figures.")
    p.add_argument(
        "--results", default=None,
        help="Path to combined results CSV.  "
             "Defaults to the most recent results_combined_*.csv in results/.",
    )
    p.add_argument("--results-dir", default="results")
    p.add_argument("--output-dir",  default="results/figures")
    p.add_argument("--gt-dir",      default="results/ground_truth")
    p.add_argument("--data-dir",    default="data")
    return p.parse_args(argv)


def _load_results(args: argparse.Namespace) -> pd.DataFrame:
    if args.results:
        path = Path(args.results)
    else:
        results_dir = Path(args.results_dir)
        candidates  = sorted(results_dir.glob("results_combined_*.csv"))
        if not candidates:
            candidates = sorted(results_dir.glob("results_*.csv"))
        if not candidates:
            raise FileNotFoundError(
                f"No results CSV found in {results_dir}.  "
                "Run run_evaluation.py first."
            )
        path = candidates[-1]
    console.print(f"Loading results from [cyan]{path}[/cyan]")
    return pd.read_csv(path)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    df   = _load_results(args)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    datasets = sorted(df["dataset"].unique())
    models   = sorted(df["model"].unique())

    console.print(
        f"  Datasets: {datasets}\n"
        f"  Models:   {models}\n"
        f"  Rows:     {len(df):,}"
    )

    # -----------------------------------------------------------------------
    # 1.  Divergence Matrix
    # -----------------------------------------------------------------------
    console.rule("[bold]1. Divergence Matrix")

    plot_divergence_matrix(df, save_path=out / "divergence_matrix_all")
    for ds in datasets:
        plot_divergence_matrix(
            df, dataset_filter=ds,
            save_path=out / f"divergence_matrix_{ds}",
        )
        plot_divergence_matrix(
            df, dataset_filter=ds, iv_filter="step",
            save_path=out / f"divergence_matrix_{ds}_step",
        )

    # -----------------------------------------------------------------------
    # 2.  Intervention breakdown bars
    # -----------------------------------------------------------------------
    console.rule("[bold]2. Intervention Breakdown")

    for ds in datasets:
        for metric in ("crs", "srs"):
            plot_intervention_breakdown(
                df, metric=metric, dataset_filter=ds,
                save_path=out / f"intervention_breakdown_{ds}_{metric}",
            )

    # -----------------------------------------------------------------------
    # 3.  Linearity analysis
    # -----------------------------------------------------------------------
    console.rule("[bold]3. Linearity Analysis")

    for ds in datasets:
        step_df = df[
            (df["dataset"] == ds) & (df["intervention_type"] == "step")
        ].dropna(subset=["magnitude"])
        if step_df["magnitude"].nunique() >= 2:
            plot_linearity_analysis(
                df, dataset_filter=ds, iv_type="step",
                save_path=out / f"linearity_{ds}",
            )
        else:
            console.print(
                f"  [yellow]Skipping linearity for {ds}: "
                "fewer than 2 magnitudes.[/yellow]"
            )

    # -----------------------------------------------------------------------
    # 4.  Cross-dataset comparison
    # -----------------------------------------------------------------------
    if len(datasets) > 1:
        console.rule("[bold]4. Cross-Dataset Comparison")
        plot_cross_dataset_comparison(
            df, metrics=("crs", "srs"), iv_filter="step",
            save_path=out / "cross_dataset_step",
        )
        plot_cross_dataset_comparison(
            df, metrics=("crs",), iv_filter="counterfactual_removal",
            save_path=out / "cross_dataset_cf_removal",
        )

    # -----------------------------------------------------------------------
    # 5.  Radar charts
    # -----------------------------------------------------------------------
    console.rule("[bold]5. Radar Charts")

    plot_model_comparison_radar(df, model_names=models, save_path=out / "radar_all")
    for ds in datasets:
        plot_model_comparison_radar(
            df, model_names=models, dataset_filter=ds,
            save_path=out / f"radar_{ds}",
        )

    # -----------------------------------------------------------------------
    # 6.  Causal graphs from cached .npy files
    # -----------------------------------------------------------------------
    console.rule("[bold]6. Causal Graphs")
    import numpy as np
    from causal_eval.dataset_loader import DatasetLoader

    gt_dir = Path(args.gt_dir)
    loader = DatasetLoader(data_dir=args.data_dir)

    for ds in datasets:
        try:
            loader.load(ds)
            var_names = loader.var_names(ds)
        except Exception as exc:
            console.print(f"  [yellow]{ds}: failed to load var names: {exc}[/yellow]")
            continue

        for kind, label in [("granger_lag5", "Granger"), ("domain_adj", "Domain")]:
            npy = gt_dir / f"{ds}_{kind}.npy"
            if npy.exists():
                adj = np.load(npy)
                plot_causal_graph(
                    adj, var_names,
                    title=f"{ds} {label} graph",
                    save_path=out / f"graph_{ds}_{kind}",
                )

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    console.print(f"\n[bold green]All figures saved to {out.resolve()}[/bold green]")
    _list_files(out)


def _list_files(directory: Path) -> None:
    files = sorted(directory.glob("*.png"))
    console.print(f"\n  {len(files)} PNG files:")
    for f in files:
        console.print(f"    {f.name:<55s} {f.stat().st_size // 1024:>5d} KB")


if __name__ == "__main__":
    main()
