"""Focused iTransformer evaluation on ETTh1 — all 3 intervention types."""
import sys, warnings, logging
import numpy as np
import pandas as pd
import yaml
import glob
from pathlib import Path

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING)

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from causal_eval.dataset_loader import DatasetLoader
from causal_eval.ground_truth   import GroundTruth
from causal_eval.evaluator      import CausalEvaluator

# ── Data ───────────────────────────────────────────────────────────────────────
loader = DatasetLoader(data_dir="data")
loader.load("ETTh1")
train_data, _, _ = loader.get_split("ETTh1", "train")
test_data,  _, _ = loader.get_split("ETTh1", "test")
var_names         = loader.var_names("ETTh1")
print(f"ETTh1  test={test_data.shape}  vars={var_names}", flush=True)

# ── Ground truth ───────────────────────────────────────────────────────────────
with open("configs/experiment_config.yaml") as f:
    full_cfg = yaml.safe_load(f)

ds_cfg = next(d for d in full_cfg["datasets"] if d["name"] == "ETTh1")
gt = GroundTruth(var_names)
gt.domain_knowledge_graph(ds_cfg["known_causal_chain"])

cached_adj   = Path("results/ground_truth/ETTh1_granger_lag5.npy")
cached_pvals = Path("results/ground_truth/ETTh1_granger_pvals_lag5.npy")
if cached_adj.exists():
    gt.granger_adj = np.load(cached_adj)
    if cached_pvals.exists():
        gt.granger_pvalues = np.load(cached_pvals)
    print(f"Granger: {int(gt.granger_adj.sum())} edges (cache)", flush=True)
print(f"Domain : {int(gt.domain_adj.sum())} edges", flush=True)

# ── Load iTransformer ──────────────────────────────────────────────────────────
from models.itransformer_wrapper import iTransformerWrapper
ckpt = "checkpoints/ETTh1_iTransformer_model.pt"
print(f"\nLoading iTransformer from {ckpt} ...", flush=True)
itransformer = iTransformerWrapper.from_pretrained(
    ckpt, seq_len=96, pred_len=96, n_vars=7,
    d_model=64, n_heads=8, e_layers=2, d_ff=128,
)
p = itransformer.predict(test_data[:96])
print(f"Forward-pass OK  output={p.shape}", flush=True)

# ── Evaluate ───────────────────────────────────────────────────────────────────
eval_config = {
    "intervention_types": full_cfg["intervention_types"],
    "evaluation": {
        "seq_len": 96, "pred_len": 96,
        "intervention_time_ratio": 0.5,
        "num_samples": 200, "seed": 42,
    },
    "output_dir": "results",
}

print("\nRunning evaluation (200 samples × all 3 intervention types) ...", flush=True)
evaluator = CausalEvaluator(eval_config, output_dir="results")
df = evaluator.run(
    models={"iTransformer": itransformer},
    datasets={"ETTh1": (test_data, var_names)},
    ground_truth_graphs={"ETTh1": gt},
)
print(f"Done — {len(df):,} rows\n", flush=True)

SEP = "─" * 64

# ── Aggregate ──────────────────────────────────────────────────────────────────
print(SEP)
print("  iTransformer on ETTh1  —  aggregate (all intervention types)")
print(SEP)
agg = df[["crs", "srs", "effect_ratio"]].mean()
print(f"  CRS          {agg['crs']:.4f}   (causal response ↑ higher is better)")
print(f"  SRS          {agg['srs']:.4f}   (spurious response ↓ lower is better)")
print(f"  Effect ratio {agg['effect_ratio']:.4f}  (→ 1.0)")

# ── Per intervention type ──────────────────────────────────────────────────────
print(f"\n{SEP}")
print("  Per-intervention-type breakdown")
print(SEP)
by_iv = df.groupby("intervention_type")[["crs", "srs", "effect_ratio"]].mean().round(4)
# reorder rows
order = ["step", "pulse", "counterfactual_removal"]
by_iv = by_iv.reindex([x for x in order if x in by_iv.index])
print(by_iv.to_string())

# ── Per-variable for STEP ──────────────────────────────────────────────────────
print(f"\n{SEP}")
print("  Per-variable breakdown  (step interventions only)")
print("  Intervened variable → CRS on its causal children, SRS on non-children")
print(SEP)
step = df[df["intervention_type"] == "step"].copy()

# Find the column that holds the intervened variable index
iv_col = next((c for c in ["intervention_var", "var_idx", "intervened_var"] if c in step.columns), None)
if iv_col:
    by_var = step.groupby(iv_col)[["crs", "srs", "effect_ratio"]].mean().round(4)
    # label rows with var names
    by_var.index = [var_names[int(i)] if str(i).isdigit() or isinstance(i, (int, np.integer)) else i
                    for i in by_var.index]
    by_var = by_var.sort_values("crs", ascending=False)
    # annotate causal vs non-causal role
    ot_idx   = var_names.index("OT")
    hufl_idx = var_names.index("HUFL")
    print(by_var.to_string())
    print()
    print("  (OT has 6 downstream neighbors in domain graph; load vars each have 1)")
else:
    print("  [warning: could not find intervention_var column]")
    print(step.columns.tolist())

# ── Comparison ─────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("  Comparison: iTransformer vs VAR / DLinear / PatchTST")
print(SEP)
prior_files = sorted(glob.glob("results/results_*.csv"))
prior_frames = [pd.read_csv(f) for f in prior_files
                if "model" in pd.read_csv(f).columns
                and bool({"VAR","DLinear","PatchTST"} & set(pd.read_csv(f)["model"].unique()))]
if prior_frames:
    prior_df = max(prior_frames, key=len)
    comp = prior_df.groupby("model")[["crs","srs","effect_ratio"]].mean().round(4)
    itf_row = pd.DataFrame(
        [{"crs": agg["crs"], "srs": agg["srs"], "effect_ratio": agg["effect_ratio"]}],
        index=["iTransformer"],
    ).round(4)
    comp = pd.concat([comp, itf_row]).sort_values("crs", ascending=False)
    print(comp.to_string())
    print()
    print("  CRS ranking (↑ = better causal propagation):")
    for rank, (name, row) in enumerate(comp.iterrows(), 1):
        filled = int(row["crs"] * 30)
        bar = "█" * filled + "░" * (30 - filled)
        print(f"  {rank}. {name:<15s}  CRS={row['crs']:.4f}  SRS={row['srs']:.4f}  [{bar}]")
else:
    print("  No prior results found for VAR/DLinear/PatchTST.")
    print(f"  iTransformer only:  CRS={agg['crs']:.4f}  SRS={agg['srs']:.4f}  EffRatio={agg['effect_ratio']:.4f}")

print(SEP)
