"""
models.itransformer_wrapper
===========================
Wrapper for the **iTransformer** model from Time-Series-Library (TSlib).

iTransformer (inverted Transformer) applies self-attention *across variates*
rather than across time, making it explicitly cross-dimensional and a strong
candidate for learning inter-variable causal structure.

Paper
-----
iTransformer: Inverted Transformers Are Effective for Time Series Forecasting.
Liu et al., ICLR 2024.  https://arxiv.org/abs/2310.06625
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

from models.model_wrapper import BaseModelWrapper

_THIS_DIR  = Path(__file__).resolve().parent
_TSLIB_ROOT = _THIS_DIR.parent.parent / "Time-Series-Library"


def _ensure_tslib_on_path() -> bool:
    if not _TSLIB_ROOT.is_dir():
        return False
    if str(_TSLIB_ROOT) not in sys.path:
        sys.path.insert(0, str(_TSLIB_ROOT))
    return True


def _load_tslib_itransformer() -> Any:
    if not _ensure_tslib_on_path():
        raise ImportError(f"TSlib not found at {_TSLIB_ROOT}")
    path = _TSLIB_ROOT / "models" / "iTransformer.py"
    spec = importlib.util.spec_from_file_location("tslib_iTransformer", path)
    mod  = importlib.util.module_from_spec(spec)   # type: ignore[arg-type]
    spec.loader.exec_module(mod)                    # type: ignore[union-attr]
    return mod.Model


class iTransformerWrapper(BaseModelWrapper):
    """Wrapper for iTransformer (TSlib).

    iTransformer uses inverted attention (across variates, not time), so it
    IS cross-channel and expected to propagate inter-variable interventions.
    """

    def __init__(self, model: Any, seq_len: int = 96, pred_len: int = 96,
                 n_vars: int = 7, device: str = "cpu") -> None:
        super().__init__(name="iTransformer")
        self._model = model
        self.seq_len, self.pred_len, self.n_vars = seq_len, pred_len, n_vars
        self._device = device
        self._is_fitted = True

    def predict(self, x: np.ndarray) -> np.ndarray:
        if not _HAS_TORCH:
            raise ImportError("PyTorch is required.")
        x = self._check_input(x)
        tensor = torch.from_numpy(x).unsqueeze(0).to(self._device)
        self._model.eval()
        with torch.no_grad():
            out = self._model(tensor, None, None, None)
        return out.squeeze(0).cpu().numpy().astype(np.float32)

    @classmethod
    def from_pretrained(cls, checkpoint_path: str | Path,
                        seq_len: int = 96, pred_len: int = 96, n_vars: int = 7,
                        d_model: int = 64, n_heads: int = 8, e_layers: int = 2,
                        d_ff: int = 128, dropout: float = 0.1, factor: int = 1,
                        device: str | None = None, **kwargs: Any) -> "iTransformerWrapper":
        if not _HAS_TORCH:
            raise ImportError("PyTorch is required.")
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = cls._build_model(seq_len, pred_len, n_vars, d_model, n_heads,
                                  e_layers, d_ff, dropout, factor)
        state = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state)
        model.to(device)
        logger.info("iTransformer loaded from %s", checkpoint_path)
        return cls(model=model, seq_len=seq_len, pred_len=pred_len,
                   n_vars=n_vars, device=device)

    @classmethod
    def train_from_scratch(cls, train_data: np.ndarray,
                           config: dict[str, Any] | None = None) -> "iTransformerWrapper":
        """Train iTransformer from scratch.

        CPU-friendly defaults: d_model=64, n_heads=8, e_layers=2, d_ff=128.
        """
        if not _HAS_TORCH:
            raise ImportError("PyTorch is required.")
        cfg = config or {}
        seq_len  = cfg.get("seq_len",  96)
        pred_len = cfg.get("pred_len", 96)
        n_vars   = train_data.shape[1]
        d_model  = cfg.get("d_model",  64)
        n_heads  = cfg.get("n_heads",  8)
        e_layers = cfg.get("e_layers", 2)
        d_ff     = cfg.get("d_ff",     128)
        dropout  = cfg.get("dropout",  0.1)
        factor   = cfg.get("factor",   1)
        epochs     = cfg.get("epochs",     10)
        batch_size = cfg.get("batch_size", 64)
        lr         = cfg.get("lr",         1e-4)
        device     = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")

        model = cls._build_model(seq_len, pred_len, n_vars, d_model, n_heads,
                                  e_layers, d_ff, dropout, factor).to(device)
        xs, ys = cls._make_windows(train_data, seq_len, pred_len)
        loader = DataLoader(TensorDataset(xs, ys), batch_size=batch_size, shuffle=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.MSELoss()

        model.train()
        for epoch in range(epochs):
            total = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                loss = criterion(model(xb, None, None, None), yb)
                loss.backward()
                optimizer.step()
                total += loss.item()
            logger.info("iTransformer epoch %d/%d  loss=%.6f",
                        epoch + 1, epochs, total / len(loader))

        logger.info("iTransformer training complete (device=%s)", device)
        return cls(model=model, seq_len=seq_len, pred_len=pred_len,
                   n_vars=n_vars, device=device)

    def save(self, path: str | Path) -> None:
        import torch
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self._model.state_dict(), path)
        logger.info("iTransformer saved to %s", path)

    @staticmethod
    def _build_model(seq_len: int, pred_len: int, n_vars: int,
                     d_model: int, n_heads: int, e_layers: int,
                     d_ff: int, dropout: float, factor: int) -> Any:
        iTransformer = _load_tslib_itransformer()

        class _Cfg:
            task_name  = "long_term_forecast"
            activation = "gelu"
            embed      = "timeF"
            freq       = "h"

        c = _Cfg()
        c.seq_len  = seq_len
        c.pred_len = pred_len
        c.enc_in   = n_vars
        c.d_model  = d_model
        c.n_heads  = n_heads
        c.e_layers = e_layers
        c.d_ff     = d_ff
        c.dropout  = dropout
        c.factor   = factor
        c.output_attention = False

        logger.info("Building iTransformer: seq=%d pred=%d vars=%d "
                    "d_model=%d heads=%d layers=%d",
                    seq_len, pred_len, n_vars, d_model, n_heads, e_layers)
        return iTransformer(c)

    @staticmethod
    def _make_windows(data: np.ndarray, seq_len: int,
                      pred_len: int) -> tuple[Any, Any]:
        import torch
        xs, ys = [], []
        for i in range(len(data) - seq_len - pred_len + 1):
            xs.append(data[i: i + seq_len])
            ys.append(data[i + seq_len: i + seq_len + pred_len])
        return (torch.tensor(np.stack(xs), dtype=torch.float32),
                torch.tensor(np.stack(ys), dtype=torch.float32))
