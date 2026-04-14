"""
scripts/run_evaluation.py
=========================
Main entry point for the causal evaluation pipeline.

Each model is trained on the *training split of its target dataset*
so evaluation is always in-distribution.  Checkpoints are namespaced
as  ``<checkpoint_dir>/<Dataset>_<Model>_model.{joblib,pt}``.

Usage
-----
    # Full run — train everything from scratch
    python scripts/run_evaluation.py

    # Skip training for models whose checkpoints already exist
    python scripts/run_evaluation.py --no-train

    # Subset
    python scripts/run_evaluation.py \\
        --models VAR DLinear iTransformer \\
        --datasets ETTh1 \\
        --no-train
"""

from __future__ import annotations

import argparse
import io as _io
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from causal_eval.dataset_loader import DatasetLoader
from causal_eval.evaluator import CausalEvaluator
from causal_eval.ground_truth import GroundTruth
from models.var_wrapper import VARWrapper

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


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run the causal evaluation protocol for time-series forecasters."
    )
    p.add_argument("--config",     default="configs/experiment_config.yaml")
    p.add_argument("--models",     nargs="+", default=None,
                   help="Models to evaluate.  Default: all in config.")
    p.add_argument("--datasets",   nargs="+", default=None,
                   help="Datasets.  Default: all in config.")
    p.add_argument("--interventions", nargs="+", default=None)
    p.add_argument("--output-dir", default="results")
    p.add_argument("--data-dir",   default="data")
    p.add_argument("--gt-dir",     default="results/ground_truth",
                   help="Directory with cached Granger .npy files.")
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--no-train",   action="store_true",
                   help="Load from checkpoint; skip training.")
    p.add_argument("--recompute-granger", action="store_true",
                   help="Recompute Granger graphs even if cached.")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Model factory  (one model per dataset)
# ---------------------------------------------------------------------------

_DL_DEFAULTS = {
    "epochs": 10, "batch_size": 64,
    # CPU-friendly sizes shared across all Transformer models
    "d_model": 64, "n_heads": 8, "e_layers": 2, "d_ff": 128,
}


def _ckpt_path(checkpoint_dir: Path, dataset: str, model: str, ext: str) -> Path:
    return checkpoint_dir / f"{dataset}_{model}_model.{ext}"


def load_or_train(
    model_name: str,
    train_data: np.ndarray,
    dataset_name: str,
    eval_cfg: dict,
    checkpoint_dir: Path,
    no_train: bool,
) -> object:
    """Load from checkpoint if it exists (and --no-train), else train."""
    base_cfg = {
        "seq_len":  eval_cfg.get("seq_len",  96),
        "pred_len": eval_cfg.get("pred_len", 96),
    }

    # ------------------------------------------------------------------
    # VAR
    # ------------------------------------------------------------------
    if model_name == "VAR":
        ckpt = _ckpt_path(checkpoint_dir, dataset_name, "VAR", "joblib")
        if no_train and ckpt.exists():
            logger.info("Loading VAR from %s", ckpt)
            return VARWrapper.from_pretrained(ckpt, pred_len=base_cfg["pred_len"])
        logger.info("Training VAR on %s ...", dataset_name)
        w = VARWrapper.train_from_scratch(train_data, config=base_cfg)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        w.save(ckpt)
        return w

    # ------------------------------------------------------------------
    # Deep-learning models  (all share the same _DL_DEFAULTS)
    # ------------------------------------------------------------------
    dl_cfg = {**base_cfg, **_DL_DEFAULTS}

    wrapper_cls_map = {
        "DLinear":      ("models.dlinear_wrapper",      "DLinearWrapper",      "pt"),
        "PatchTST":     ("models.patchtst_wrapper",     "PatchTSTWrapper",     "pt"),
        "iTransformer": ("models.itransformer_wrapper", "iTransformerWrapper", "pt"),
    }

    if model_name not in wrapper_cls_map:
        raise ValueError(f"Unknown model: {model_name!r}")

    mod_path, cls_name, ext = wrapper_cls_map[model_name]
    import importlib
    mod = importlib.import_module(mod_path)
    Cls = getattr(mod, cls_name)

    ckpt = _ckpt_path(checkpoint_dir, dataset_name, model_name, ext)
    if no_train and ckpt.exists():
        logger.info("Loading %s from %s", model_name, ckpt)
        return Cls.from_pretrained(ckpt, **base_cfg)

    logger.info("Training %s on %s ...", model_name, dataset_name)
    w = Cls.train_from_scratch(train_data, config=dl_cfg)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    w.save(ckpt)
    return w


# ---------------------------------------------------------------------------
# Ground truth helpers
# ---------------------------------------------------------------------------

def build_ground_truth(
    ds_cfg: dict,
    train_data: np.ndarray,
    var_names: list[str],
    gt_dir: Path,
    recompute: bool,
) -> GroundTruth:
    ds_name = ds_cfg["name"]
    gt = GroundTruth(var_names)

    # Domain knowledge
    causal_chain = ds_cfg.get("known_causal_chain")
    if causal_chain:
        gt.domain_knowledge_graph(causal_chain)
        console.print(f"  Domain graph: {int(gt.domain_adj.sum())} edges")

    # Granger — load cache or recompute
    cached_adj   = gt_dir / f"{ds_name}_granger_lag5.npy"
    cached_pvals = gt_dir / f"{ds_name}_granger_pvals_lag5.npy"
    if cached_adj.exists() and not recompute:
        gt.granger_adj = np.load(cached_adj)
        if cached_pvals.exists():
            gt.granger_pvalues = np.load(cached_pvals)
        console.print(
            f"  Granger graph: {int(gt.granger_adj.sum())} edges (from cache)"
        )
    else:
        console.print("  Computing Granger causality graph ...")
        try:
            gt.granger_causality_graph(train_data, max_lag=5)
            console.print(f"  Granger graph: {int(gt.granger_adj.sum())} edges")
        except Exception as exc:
            console.print(f"  [yellow]Granger failed: {exc}[/yellow]")

    if gt.domain_adj is not None and gt.granger_adj is not None:
        cmp = gt.compare_graphs()
        console.print(
            f"  Granger vs domain: jaccard={cmp['jaccard']:.3f}  "
            f"f1={cmp['f1']:.3f}"
        )
    return gt


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    with Path(args.config).open() as fh:
        config = yaml.safe_load(fh)

    eval_cfg       = config.get("evaluation", {})
    output_dir     = Path(args.output_dir)
    checkpoint_dir = Path(args.checkpoint_dir)
    gt_dir         = Path(args.gt_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Filter datasets / interventions
    dataset_cfgs = config.get("datasets", [])
    if args.datasets:
        dataset_cfgs = [d for d in dataset_cfgs if d["name"] in args.datasets]

    if args.interventions:
        config["intervention_types"] = [
            iv for iv in config.get("intervention_types", [])
            if iv["name"] in args.interventions
        ]

    # Default model list = all in config
    model_names = args.models or [m["name"] for m in config.get("models", [])]

    loader = DatasetLoader(data_dir=args.data_dir)

    all_results: list[pd.DataFrame] = []

    # -----------------------------------------------------------------------
    # Loop per dataset  —  train models on *this* dataset's train split
    # -----------------------------------------------------------------------
    for ds_cfg in dataset_cfgs:
        ds_name = ds_cfg["name"]
        console.rule(f"[bold blue]Dataset: {ds_name}")

        try:
            loader.load(ds_name)
        except Exception as exc:
            console.print(f"[red]Failed to load {ds_name}: {exc}[/red]")
            continue

        train_data, _, _ = loader.get_split(ds_name, "train")
        test_data,  _, _ = loader.get_split(ds_name, "test")
        var_names = loader.var_names(ds_name)
        console.print(f"  Train: {train_data.shape}   Test: {test_data.shape}")

        gt = build_ground_truth(ds_cfg, train_data, var_names, gt_dir,
                                args.recompute_granger)

        # Train / load models for this dataset
        models: dict = {}
        for model_name in model_names:
            console.rule(f"[bold green]  {ds_name} / {model_name}")
            try:
                model = load_or_train(
                    model_name=model_name,
                    train_data=train_data,
                    dataset_name=ds_name,
                    eval_cfg=eval_cfg,
                    checkpoint_dir=checkpoint_dir,
                    no_train=args.no_train,
                )
                models[model_name] = model
                console.print(f"  [green]{model_name} ready.[/green]")
            except Exception as exc:
                console.print(f"  [red]{model_name} failed: {exc}[/red]")
                import traceback; traceback.print_exc()

        if not models:
            console.print("[yellow]No models loaded for this dataset — skipping.[/yellow]")
            continue

        # Run evaluation for this dataset
        console.rule(f"[bold]Evaluating on {ds_name} ...")
        evaluator = CausalEvaluator(config, output_dir=output_dir)
        df = evaluator.run(
            models=models,
            datasets={ds_name: (test_data, var_names)},
            ground_truth_graphs={ds_name: gt},
        )
        all_results.append(df)

    # -----------------------------------------------------------------------
    # Merge and save combined results
    # -----------------------------------------------------------------------
    if not all_results:
        console.print("[red]No results generated.[/red]")
        return

    combined = pd.concat(all_results, ignore_index=True)
    import time
    ts = int(time.time())
    combined_path = output_dir / f"results_combined_{ts}.csv"
    combined.to_csv(combined_path, index=False)
    combined.to_json(
        output_dir / f"results_combined_{ts}.json",
        orient="records", indent=2,
    )
    console.print(f"[bold green]Combined results saved to {combined_path}[/bold green]")

    # Summary table
    summary = combined.groupby("model")[["crs", "srs", "effect_ratio"]].mean()
    table = Table(title="Causal-Predictive Divergence (all datasets, all interventions)",
                  show_lines=True)
    table.add_column("Model", style="cyan")
    for col in ["crs", "srs", "effect_ratio"]:
        table.add_column(col.upper(), justify="right")
    for mname, row in summary.iterrows():
        table.add_row(mname, *[f"{v:.4f}" for v in row])
    console.print(table)

    console.print("[bold green]Done.[/bold green]")


if __name__ == "__main__":
    main()
