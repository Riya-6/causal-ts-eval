"""
models.patchtst_wrapper
=======================
Wrapper for the **PatchTST** model from Time-Series-Library (TSlib).

PatchTST divides the input time series into non-overlapping patches and feeds
them into a Transformer encoder, treating patches as tokens.

Paper
-----
A Time Series is Worth 64 Words: Long-term Forecasting with Transformers.
Nie et al., ICLR 2023.
https://arxiv.org/abs/2211.14730

Setup
-----
Clone TSlib into the parent of this project's root:

    git clone https://github.com/thuml/Time-Series-Library.git \\
        <project_parent>/Time-Series-Library

Unlike DLinear, PatchTST has no inline fallback — TSlib is required.

Default hyperparameters (ETTh1, seq_len=96, pred_len=96, CPU-friendly):
    patch_len=16, stride=8, d_model=64, n_heads=8, e_layers=2,
    d_ff=128, dropout=0.1, factor=1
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
except ImportError:  # pragma: no cover
    _HAS_TORCH = False

from models.model_wrapper import BaseModelWrapper

# ---------------------------------------------------------------------------
# TSlib discovery (same root as dlinear_wrapper uses)
# ---------------------------------------------------------------------------
_THIS_DIR = Path(__file__).resolve().parent           # .../causal-ts-eval/models/
_TSLIB_ROOT = _THIS_DIR.parent.parent / "Time-Series-Library"


def _ensure_tslib_on_path() -> bool:
    if not _TSLIB_ROOT.is_dir():
        return False
    if str(_TSLIB_ROOT) not in sys.path:
        sys.path.insert(0, str(_TSLIB_ROOT))
    return True


def _load_tslib_patchtst() -> Any:
    """Load TSlib PatchTST Model class via importlib (avoids models/ package collision)."""
    if not _ensure_tslib_on_path():
        raise ImportError(f"TSlib not found at {_TSLIB_ROOT}")
    path = _TSLIB_ROOT / "models" / "PatchTST.py"
    spec = importlib.util.spec_from_file_location("tslib_PatchTST", path)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod.Model


class PatchTSTWrapper(BaseModelWrapper):
    """Wrapper for PatchTST (TSlib).

    Parameters
    ----------
    model : nn.Module
    seq_len, pred_len, n_vars : int
    device : str
    """

    def __init__(
        self,
        model: Any,
        seq_len: int = 96,
        pred_len: int = 96,
        n_vars: int = 7,
        device: str = "cpu",
    ) -> None:
        super().__init__(name="PatchTST")
        self._model = model
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_vars = n_vars
        self._device = device
        self._is_fitted = True

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Run PatchTST forward pass.

        Parameters
        ----------
        x : np.ndarray
            Shape ``(seq_len, n_vars)``.

        Returns
        -------
        np.ndarray
            Shape ``(pred_len, n_vars)``.
        """
        if not _HAS_TORCH:
            raise ImportError("PyTorch is required.")
        x = self._check_input(x)
        tensor = torch.from_numpy(x).unsqueeze(0).to(self._device)  # (1, seq_len, n_vars)
        self._model.eval()
        with torch.no_grad():
            out = self._model(tensor, None, None, None)  # (1, pred_len, n_vars)
        return out.squeeze(0).cpu().numpy().astype(np.float32)

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_path: str | Path,
        seq_len: int = 96,
        pred_len: int = 96,
        n_vars: int = 7,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 64,
        n_heads: int = 8,
        e_layers: int = 2,
        d_ff: int = 128,
        dropout: float = 0.1,
        factor: int = 1,
        device: str | None = None,
        **kwargs: Any,
    ) -> "PatchTSTWrapper":
        if not _HAS_TORCH:
            raise ImportError("PyTorch is required.")
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = cls._build_model(
            seq_len, pred_len, n_vars, patch_len, stride,
            d_model, n_heads, e_layers, d_ff, dropout, factor,
        )
        state = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state)
        model.to(device)
        logger.info("PatchTST loaded from %s", checkpoint_path)
        return cls(model=model, seq_len=seq_len, pred_len=pred_len, n_vars=n_vars, device=device)

    @classmethod
    def train_from_scratch(
        cls,
        train_data: np.ndarray,
        config: dict[str, Any] | None = None,
    ) -> "PatchTSTWrapper":
        """Train PatchTST from scratch.

        Parameters
        ----------
        train_data : np.ndarray
            Shape ``(T, n_vars)``, already normalised.
        config : dict or None
            Hyperparameters.  CPU-friendly defaults:
            patch_len=16, stride=8, d_model=64, n_heads=8, e_layers=2,
            d_ff=128, dropout=0.1, factor=1, epochs=10, batch_size=64, lr=1e-4.

        Returns
        -------
        PatchTSTWrapper
        """
        if not _HAS_TORCH:
            raise ImportError("PyTorch is required.")
        config = config or {}
        seq_len: int = config.get("seq_len", 96)
        pred_len: int = config.get("pred_len", 96)
        n_vars: int = train_data.shape[1]
        patch_len: int = config.get("patch_len", 16)
        stride: int = config.get("stride", 8)
        d_model: int = config.get("d_model", 64)
        n_heads: int = config.get("n_heads", 8)
        e_layers: int = config.get("e_layers", 2)
        d_ff: int = config.get("d_ff", 128)
        dropout: float = config.get("dropout", 0.1)
        factor: int = config.get("factor", 1)
        epochs: int = config.get("epochs", 10)
        batch_size: int = config.get("batch_size", 64)
        lr: float = config.get("lr", 1e-4)
        device: str = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")

        model = cls._build_model(
            seq_len, pred_len, n_vars, patch_len, stride,
            d_model, n_heads, e_layers, d_ff, dropout, factor,
        ).to(device)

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
                out = model(xb, None, None, None)
                loss = criterion(out, yb)
                loss.backward()
                optimizer.step()
                total += loss.item()
            logger.info(
                "PatchTST epoch %d/%d  loss=%.6f", epoch + 1, epochs, total / len(loader)
            )

        logger.info("PatchTST training complete (device=%s)", device)
        return cls(model=model, seq_len=seq_len, pred_len=pred_len, n_vars=n_vars, device=device)

    def save(self, path: str | Path) -> None:
        """Save model state_dict to a .pt file."""
        import torch
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self._model.state_dict(), path)
        logger.info("PatchTST saved to %s", path)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _build_model(
        seq_len: int, pred_len: int, n_vars: int,
        patch_len: int, stride: int,
        d_model: int, n_heads: int, e_layers: int, d_ff: int,
        dropout: float, factor: int,
    ) -> Any:
        PatchTST = _load_tslib_patchtst()

        class _Cfg:
            task_name = "long_term_forecast"
            activation = "gelu"

        cfg = _Cfg()
        cfg.seq_len = seq_len
        cfg.pred_len = pred_len
        cfg.enc_in = n_vars
        cfg.d_model = d_model
        cfg.n_heads = n_heads
        cfg.e_layers = e_layers
        cfg.d_ff = d_ff
        cfg.dropout = dropout
        cfg.factor = factor

        logger.info(
            "Building PatchTST: seq=%d pred=%d vars=%d "
            "patch=%d stride=%d d_model=%d heads=%d layers=%d",
            seq_len, pred_len, n_vars, patch_len, stride, d_model, n_heads, e_layers,
        )
        return PatchTST(cfg, patch_len=patch_len, stride=stride)

    @staticmethod
    def _make_windows(data: np.ndarray, seq_len: int, pred_len: int) -> tuple[Any, Any]:
        import torch
        T = len(data)
        xs, ys = [], []
        for i in range(T - seq_len - pred_len + 1):
            xs.append(data[i: i + seq_len])
            ys.append(data[i + seq_len: i + seq_len + pred_len])
        return (
            torch.tensor(np.stack(xs), dtype=torch.float32),
            torch.tensor(np.stack(ys), dtype=torch.float32),
        )
