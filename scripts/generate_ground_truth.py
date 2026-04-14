"""
scripts/generate_ground_truth.py
================================
Standalone script: compute and visualise causal ground truth graphs.

Run this *first* to validate the quality of the ground truth before running
the full evaluation.  It:

1. Loads each dataset from ``data/``.
2. Runs Granger causality tests at multiple lag values.
3. Saves the Granger adjacency matrix as a numpy ``.npy`` file.
4. Visualises the Granger and domain-knowledge graphs.
5. Reports Granger vs. domain-knowledge agreement metrics.

Usage
-----
    python scripts/generate_ground_truth.py \\
        --config configs/experiment_config.yaml \\
        --datasets ETTh1 Weather \\
        --max-lag 10 \\
        --output-dir results/ground_truth/
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import yaml
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from causal_eval.dataset_loader import DatasetLoader
from causal_eval.ground_truth import GroundTruth
from causal_eval.visualization import plot_causal_graph

import io as _io
console = Console(highlight=False, file=_io.TextIOWrapper(_io.open(1, "wb"), encoding="utf-8", write_through=True))
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[RichHandler(console=console, rich_tracebacks=True)],
)
logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and verify causal ground truth graphs."
    )
    parser.add_argument("--config", default="configs/experiment_config.yaml")
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--max-lag", type=int, default=10)
    parser.add_argument("--significance-level", type=float, default=0.05)
    parser.add_argument("--output-dir", default="results/ground_truth")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument(
        "--max-samples", type=int, default=10_000,
        help="Max rows fed to Granger tests (random contiguous block if exceeded).",
    )
    parser.add_argument(
        "--no-difference", action="store_true",
        help="Skip first-differencing (use only if data is already stationary).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    with Path(args.config).open() as fh:
        config = yaml.safe_load(fh)

    dataset_cfgs = config.get("datasets", [])
    if args.datasets:
        dataset_cfgs = [d for d in dataset_cfgs if d["name"] in args.datasets]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    loader = DatasetLoader(data_dir=args.data_dir)

    summary_table = Table(title="Ground Truth Summary", show_lines=True)
    summary_table.add_column("Dataset", style="cyan")
    summary_table.add_column("Granger edges", justify="right")
    summary_table.add_column("Domain edges", justify="right")
    summary_table.add_column("Jaccard", justify="right")
    summary_table.add_column("F1", justify="right")

    for ds_cfg in dataset_cfgs:
        ds_name = ds_cfg["name"]
        console.rule(f"[bold blue]{ds_name}")

        try:
            loader.load(ds_name)
        except Exception as exc:
            console.print(f"[red]Load failed: {exc}[/red]")
            continue

        train_data, _, _ = loader.get_split(ds_name, "train", normalise=False)
        var_names = loader.var_names(ds_name)
        gt = GroundTruth(var_names)

        # ------------------------------------------------------------------
        # Data quality report
        # ------------------------------------------------------------------
        n_nan = int(np.isnan(train_data).sum())
        n_inf = int(np.isinf(train_data).sum())
        console.print(
            f"  Train split: {train_data.shape[0]:,} rows × {train_data.shape[1]} vars  "
            f"| NaN: {n_nan}  Inf: {n_inf}"
        )
        for k, name in enumerate(var_names):
            col = train_data[:, k]
            console.print(
                f"    [{k:2d}] {name:<20s}  "
                f"mean={col.mean():8.3f}  std={col.std():7.3f}  "
                f"min={col.min():8.3f}  max={col.max():8.3f}"
            )

        # ------------------------------------------------------------------
        # Granger causality — run at two lag values for robustness
        # ------------------------------------------------------------------
        lags_to_test = sorted({5, args.max_lag})
        console.print(
            f"\n  Running Granger tests (lags={lags_to_test}, "
            f"max_samples={args.max_samples:,}, "
            f"difference={not args.no_difference}) …"
        )
        best_adj: np.ndarray | None = None
        best_pvals: np.ndarray | None = None

        for lag in lags_to_test:
            try:
                adj, pvals = gt.granger_causality_graph(
                    train_data,
                    max_lag=lag,
                    significance_level=args.significance_level,
                    max_samples=args.max_samples,
                    difference=not args.no_difference,
                )
                pos_pvals = pvals[pvals < 1.0]
                pval_str = f"{pos_pvals.min():.4f}" if len(pos_pvals) else "n/a"
                console.print(
                    f"  lag≤{lag:2d}: [bold]{adj.sum()}[/bold] edges  "
                    f"(min p-val {pval_str})"
                )
                np.save(output_dir / f"{ds_name}_granger_lag{lag}.npy", adj)
                np.save(output_dir / f"{ds_name}_granger_pvals_lag{lag}.npy", pvals)
                best_adj = adj
                best_pvals = pvals
            except Exception as exc:
                console.print(f"  [yellow]Granger lag={lag} failed: {exc}[/yellow]")

        if best_adj is not None:
            # Print every significant edge with its p-value for physical verification
            console.print("\n  [bold]Significant Granger edges (cause -> effect, p-value):[/bold]")
            edges_found = False
            for i in range(len(var_names)):
                for j in range(len(var_names)):
                    if best_adj[i, j] == 1:
                        pv = best_pvals[i, j] if best_pvals is not None else float("nan")
                        console.print(
                            f"    {var_names[i]:<20s} -> {var_names[j]:<20s}  p={pv:.4f}"
                        )
                        edges_found = True
            if not edges_found:
                console.print("    (none)")

            plot_causal_graph(
                best_adj, var_names,
                title=f"{ds_name} Granger graph (lag≤{args.max_lag})",
                save_path=output_dir / f"{ds_name}_granger_graph",
            )

        # ------------------------------------------------------------------
        # Domain knowledge graph
        # ------------------------------------------------------------------
        causal_chain = ds_cfg.get("known_causal_chain")
        domain_edges = 0
        jaccard = f1 = "N/A"

        if causal_chain:
            try:
                domain_adj = gt.domain_knowledge_graph(causal_chain)
                domain_edges = int(domain_adj.sum())
                np.save(output_dir / f"{ds_name}_domain_adj.npy", domain_adj)
                plot_causal_graph(
                    domain_adj, var_names,
                    title=f"{ds_name} domain graph",
                    save_path=output_dir / f"{ds_name}_domain_graph",
                )
                if best_adj is not None:
                    comparison = gt.compare_graphs()
                    jaccard = f"{comparison['jaccard']:.3f}"
                    f1 = f"{comparison['f1']:.3f}"
                    console.print(f"\n  Granger vs domain agreement:")
                    for metric, val in comparison.items():
                        console.print(f"    {metric:<12s} = {val:.3f}")
                    # Flag domain edges NOT confirmed by Granger
                    console.print("\n  [bold]Domain edges not confirmed by Granger:[/bold]")
                    flagged = False
                    for i in range(len(var_names)):
                        for j in range(len(var_names)):
                            if domain_adj[i, j] == 1 and best_adj[i, j] == 0:
                                pv = best_pvals[i, j] if best_pvals is not None else float("nan")
                                console.print(
                                    f"    [yellow]{var_names[i]:<20s} -> {var_names[j]:<20s}"
                                    f"  (Granger p={pv:.4f})[/yellow]"
                                )
                                flagged = True
                    if not flagged:
                        console.print("    (all domain edges confirmed by Granger)")
            except Exception as exc:
                console.print(f"  [yellow]Domain graph failed: {exc}[/yellow]")

        granger_edges = int(best_adj.sum()) if best_adj is not None else 0
        summary_table.add_row(ds_name, str(granger_edges), str(domain_edges), str(jaccard), str(f1))

    console.print(summary_table)
    console.print(f"[bold green]Ground truth saved to {output_dir}[/bold green]")


if __name__ == "__main__":
    main()
