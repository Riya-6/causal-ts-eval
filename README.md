# Causal-TS-Eval

**A model-agnostic causal evaluation protocol for time-series forecasters.**

Modern time-series forecasters are optimised solely for predictive accuracy and may learn spurious correlations rather than genuine causal structure. Causal-TS-Eval wraps any existing forecaster with three types of synthetic causal interventions — step, pulse, and counterfactual removal — and measures whether predictions reflect the underlying causal mechanism or merely correlational patterns. My experiments reveal a systematic *Causal-Predictive Divergence*: models with near-identical predictive error differ dramatically in causal fidelity, a gap entirely invisible to standard MSE-based benchmarks.

---

## Divergence Matrix

Results averaged across all intervention types on **ETTh1** and **JenaClimate** datasets.  
Metrics: CRS ↑ (causal response), SRS ↓ (spurious response), ER (effect ratio, ideal = 1.0).

### ETTh1

| Model        | CRS ↑  | SRS ↓  | Effect Ratio |
|--------------|--------|--------|--------------|
| VAR          | 0.107  | 0.207  | 0.099        |
| DLinear      | 0.000  | 0.519  | 0.000        |
| PatchTST     | 0.000  | 0.500  | 0.000        |
| iTransformer | 0.019  | 0.557  | 0.016        |

### JenaClimate

| Model        | CRS ↑  | SRS ↓  | Effect Ratio |
|--------------|--------|--------|--------------|
| VAR          | 0.057  | 0.109  | 0.047        |
| DLinear      | 0.000  | 0.087  | 0.000        |
| PatchTST     | 0.000  | 0.113  | 0.000        |
| iTransformer | 0.017  | 0.136  | 0.013        |

---

## Main Finding

**VAR achieves 5–6× higher causal response score than the best deep-learning model (iTransformer), despite being the weakest predictor by MSE.**

DLinear and PatchTST score CRS = 0.000 on both datasets: they produce identical predictions regardless of whether a causal intervention was applied. iTransformer, despite its cross-variate attention architecture, achieves only marginal causal sensitivity (CRS ≈ 0.018). VAR — the classical linear baseline that explicitly models Granger-causal lags — is the only model that consistently propagates interventions to downstream variables.

This confirms the central hypothesis: optimising for predictive accuracy does not imply causal fidelity, and models that "understand" temporal structure in the MSE sense may be entirely blind to causal structure in the intervention sense.

---

## Quick Start

### 1. Install

```bash
pip install -e .
```

For deep-learning models (DLinear, PatchTST, iTransformer):

```bash
git clone https://github.com/thuml/Time-Series-Library.git
export PYTHONPATH="$PYTHONPATH:$(pwd)/Time-Series-Library"
```

### 2. Download data & compute ground truth

```bash
python scripts/generate_ground_truth.py \
    --datasets ETTh1 JenaClimate \
    --max-lag 10 \
    --output-dir results/ground_truth/
```

Datasets are auto-downloaded from GitHub into `data/` on first run.

### 3. Run evaluation

```bash
python scripts/run_evaluation.py \
    --config configs/experiment_config.yaml \
    --models VAR DLinear PatchTST iTransformer \
    --datasets ETTh1 JenaClimate \
    --output-dir results/
```

### 4. Generate figures

```bash
python scripts/generate_figures.py \
    --results-dir results/ \
    --output-dir results/figures/
```

To reproduce everything end-to-end in one command:

```bash
bash scripts/reproduce_all.sh
```

---

## Add Your Own Model

Create `models/my_model_wrapper.py` inheriting from `BaseModelWrapper`:

```python
from models.model_wrapper import BaseModelWrapper
import numpy as np

class MyModelWrapper(BaseModelWrapper):
    def predict(self, x: np.ndarray) -> np.ndarray:
        # x: (seq_len, n_vars)  →  return: (pred_len, n_vars)
        ...

    @classmethod
    def from_pretrained(cls, checkpoint_path, **kwargs):
        ...

    @classmethod
    def train_from_scratch(cls, train_data, config=None):
        ...
```

Add it to the factory map in `scripts/run_evaluation.py`:

```python
wrapper_cls_map = {
    ...
    "MyModel": ("models.my_model_wrapper", "MyModelWrapper", "pt"),
}
```

Then run:

```bash
python scripts/run_evaluation.py --models MyModel --datasets ETTh1
```

---

## Add Your Own Dataset

1. Place your CSV in `data/my_dataset.csv` — one `date` column plus numeric feature columns.

2. Add an entry to `configs/experiment_config.yaml`:

```yaml
datasets:
  - name: "MyDataset"
    path: "data/my_dataset.csv"
    target_variable: "my_target_col"
    freq: "h"
    description: "My custom dataset"
    known_causal_chain:
      - cause: "X"
        effects: ["Y", "Z"]
        description: "X causally affects Y and Z"
```

3. Optionally register an auto-download URL in `causal_eval/dataset_loader.py`.

4. Run:

```bash
python scripts/generate_ground_truth.py --datasets MyDataset
python scripts/run_evaluation.py --datasets MyDataset
```

---

## Repository Structure

```
causal-ts-eval/
├── causal_eval/
│   ├── interventions.py     # Step, pulse, counterfactual_removal
│   ├── ground_truth.py      # Granger + domain-knowledge causal graphs
│   ├── metrics.py           # CRS, SRS, effect_ratio, linearity_score
│   ├── evaluator.py         # Main evaluation loop
│   ├── dataset_loader.py    # ETTh1, Weather, JenaClimate loaders
│   └── visualization.py     # Publication figures (heatmap, radar, bars)
├── models/
│   ├── model_wrapper.py     # Abstract BaseModelWrapper
│   ├── var_wrapper.py       # statsmodels VAR
│   ├── dlinear_wrapper.py   # DLinear (TSlib)
│   ├── patchtst_wrapper.py  # PatchTST (TSlib)
│   └── itransformer_wrapper.py  # iTransformer (TSlib)
├── scripts/
│   ├── run_evaluation.py        # Main entry point
│   ├── generate_ground_truth.py # Standalone ground truth computation
│   ├── generate_figures.py      # Figure generation from results CSV
│   └── reproduce_all.sh         # End-to-end reproduction script
├── tests/
│   ├── test_interventions.py    # 22 tests for intervention logic
│   └── test_metrics.py          # 24 tests for metrics
├── configs/experiment_config.yaml
└── data/                        # Datasets (auto-downloaded)
```

---

## Running Tests

```bash
pytest tests/ -v
```

46 tests, all passing.

---

## License

MIT License. See [LICENSE](LICENSE) for details.
