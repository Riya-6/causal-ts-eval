"""
models — Wrappers for time-series forecasting models.

Each wrapper inherits from ``BaseModelWrapper`` and implements three methods:

* ``predict(x)``              — (seq_len, n_vars) → (pred_len, n_vars)
* ``from_pretrained(path)``   — load a saved checkpoint
* ``train_from_scratch(data)``— train on a numpy training split

Available wrappers
------------------
BaseModelWrapper     : Abstract base class defining the predict() interface.
VARWrapper           : statsmodels VAR (classical Granger-causal baseline).
DLinearWrapper       : DLinear from Time-Series-Library (TSlib).
PatchTSTWrapper      : PatchTST from TSlib (patch-based Transformer).
iTransformerWrapper  : iTransformer from TSlib (inverted/cross-variate attention).
"""

from models.model_wrapper import BaseModelWrapper
from models.var_wrapper import VARWrapper

__all__ = ["BaseModelWrapper", "VARWrapper"]

# Deep-learning wrappers are imported lazily to avoid errors when TSlib is
# not installed.  They are available as soon as TSlib is on the Python path.
try:
    from models.dlinear_wrapper import DLinearWrapper
    from models.patchtst_wrapper import PatchTSTWrapper
    from models.itransformer_wrapper import iTransformerWrapper

    __all__ += [
        "DLinearWrapper",
        "PatchTSTWrapper",
        "iTransformerWrapper",
    ]
except ImportError:
    pass  # TSlib not installed; deep-learning wrappers unavailable
