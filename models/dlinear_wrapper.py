"""
models.dlinear_wrapper
======================
Wrapper for the **DLinear** model from Time-Series-Library (TSlib).

DLinear decomposes the input into trend and residual components and applies
a separate linear projection to each, achieving surprisingly strong LTSF
performance with minimal parameters.

Paper
-----
Are Transformers Effective for Time Series Forecasting?
Zeng et al., AAAI 2023.
https://arxiv.org/abs/2205.13504

Setup
-----
Clone TSlib into the parent of this project's root:

    git clone https://github.com/thuml/Time-Series-Library.git \\
        <project_parent>/Time-Series-Library

The wrapper auto-discovers TSlib relative to this file and falls back to a
minimal inline implementation if TSlib is not found.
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
# TSlib discovery
# ---------------------------------------------------------------------------
# We use importlib to load TSlib's DLinear.py directly by file path to avoid
# colliding with our own `models/` package when both are in sys.path.

# TSlib root: sibling of causal-ts-eval's parent, i.e. two levels up from this file.
_THIS_DIR = Path(__file__).resolve().parent          # .../causal-ts-eval/models/
_TSLIB_ROOT = _THIS_DIR.parent.parent / "Time-Series-Library"  # .../causal_eval/Time-Series-Library


def _ensure_tslib_on_path() -> bool:
    """Add TSlib root to sys.path (needed for layers/ imports inside TSlib).
    Returns True if TSlib is found."""
    if not _TSLIB_ROOT.is_dir():
        return False
    if str(_TSLIB_ROOT) not in sys.path:
        sys.path.insert(0, str(_TSLIB_ROOT))
    return True


def _load_tslib_dlinear() -> Any:
    """Load TSlib's DLinear Model class via importlib (no package collision)."""
    if not _ensure_tslib_on_path():
        raise ImportError(f"TSlib not found at {_TSLIB_ROOT}")
    dlinear_path = _TSLIB_ROOT / "models" / "DLinear.py"
    spec = importlib.util.spec_from_file_location("tslib_DLinear", dlinear_path)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod.Model


class DLinearWrapper(BaseModelWrapper):
    """Wrapper for DLinear (TSlib).

    Parameters
    ----------
    model : nn.Module
        Instantiated DLinear model.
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
        super().__init__(name="DLinear")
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
        """Run DLinear forward pass.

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
            raise ImportError("PyTorch is required for DLinearWrapper.predict().")
        x = self._check_input(x)
        tensor = torch.from_numpy(x).unsqueeze(0).to(self._device)  # (1, seq_len, n_vars)
        self._model.eval()
        with torch.no_grad():
            # TSlib DLinear.forward signature: (x_enc, x_mark_enc, x_dec, x_mark_dec)
            out = self._model(tensor, None, None, None)  # (1, pred_len, n_vars)
        return out.squeeze(0).cpu().numpy().astype(np.float32)

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_path: str | Path,
        seq_len: int = 96,
        pred_len: int = 96,
        n_vars: int = 7,
        individual: bool = False,
        moving_avg: int = 25,
        device: str | None = None,
        **kwargs: Any,
    ) -> "DLinearWrapper":
        if not _HAS_TORCH:
            raise ImportError("PyTorch is required.")
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = cls._build_model(seq_len, pred_len, n_vars, individual, moving_avg)
        state = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state)
        model.to(device)
        logger.info("DLinear loaded from %s (device=%s)", checkpoint_path, device)
        return cls(model=model, seq_len=seq_len, pred_len=pred_len, n_vars=n_vars, device=device)

    @classmethod
    def train_from_scratch(
        cls,
        train_data: np.ndarray,
        config: dict[str, Any] | None = None,
    ) -> "DLinearWrapper":
        """Train DLinear from scratch on ``train_data``.

        Parameters
        ----------
        train_data : np.ndarray
            Shape ``(T, n_vars)``, already normalised.
        config : dict or None
            Keys: ``seq_len``, ``pred_len``, ``individual``, ``moving_avg``,
            ``epochs``, ``batch_size``, ``lr``, ``device``.

        Returns
        -------
        DLinearWrapper
        """
        if not _HAS_TORCH:
            raise ImportError("PyTorch is required.")
        config = config or {}
        seq_len: int = config.get("seq_len", 96)
        pred_len: int = config.get("pred_len", 96)
        n_vars: int = train_data.shape[1]
        individual: bool = config.get("individual", False)
        moving_avg: int = config.get("moving_avg", 25)
        epochs: int = config.get("epochs", 10)
        batch_size: int = config.get("batch_size", 32)
        lr: float = config.get("lr", 1e-3)
        device: str = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")

        model = cls._build_model(seq_len, pred_len, n_vars, individual, moving_avg).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.MSELoss()

        xs, ys = cls._make_windows(train_data, seq_len, pred_len)
        loader = DataLoader(TensorDataset(xs, ys), batch_size=batch_size, shuffle=True)

        model.train()
        for epoch in range(epochs):
            total_loss = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                pred = model(xb, None, None, None)
                loss = criterion(pred, yb)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            logger.info(
                "DLinear epoch %d/%d  loss=%.6f", epoch + 1, epochs, total_loss / len(loader)
            )

        logger.info("DLinear training complete (device=%s)", device)
        return cls(model=model, seq_len=seq_len, pred_len=pred_len, n_vars=n_vars, device=device)

    def save(self, path: str | Path) -> None:
        """Save model state_dict to a .pt file."""
        import torch
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self._model.state_dict(), path)
        logger.info("DLinear saved to %s", path)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _build_model(
        seq_len: int,
        pred_len: int,
        n_vars: int,
        individual: bool,
        moving_avg: int,
    ) -> Any:
        """Instantiate DLinear — prefers TSlib, falls back to inline impl."""
        try:
            DLinear = _load_tslib_dlinear()

            class _Cfg:
                task_name = "long_term_forecast"

            cfg = _Cfg()
            cfg.seq_len = seq_len
            cfg.pred_len = pred_len
            cfg.enc_in = n_vars
            cfg.moving_avg = moving_avg
            logger.info("Using TSlib DLinear (tslib=%s)", _TSLIB_ROOT)
            return DLinear(cfg, individual=individual)
        except ImportError:
            logger.warning(
                "TSlib not found at %s; using inline DLinear fallback. "
                "Clone TSlib: git clone https://github.com/thuml/Time-Series-Library.git",
                _TSLIB_ROOT,
            )
            return _MinimalDLinear(seq_len, pred_len, n_vars, individual, moving_avg)

    @staticmethod
    def _make_windows(
        data: np.ndarray, seq_len: int, pred_len: int
    ) -> tuple[Any, Any]:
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


# ---------------------------------------------------------------------------
# Minimal inline DLinear (fallback when TSlib is not present)
# ---------------------------------------------------------------------------

if _HAS_TORCH:
    class _MovingAvg(nn.Module):
        def __init__(self, kernel_size: int, stride: int = 1) -> None:
            super().__init__()
            self.kernel_size = kernel_size
            self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

        def forward(self, x: Any) -> Any:
            front = x[:, :1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
            end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
            x = torch.cat([front, x, end], dim=1)
            return self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)

    class _MinimalDLinear(nn.Module):
        """Minimal DLinear — used when TSlib is absent."""

        def __init__(
            self,
            seq_len: int,
            pred_len: int,
            n_vars: int,
            individual: bool = False,
            moving_avg: int = 25,
        ) -> None:
            super().__init__()
            self.seq_len = seq_len
            self.pred_len = pred_len
            self.decomp = _MovingAvg(moving_avg)
            self.individual = individual

            if individual:
                self.linear_seasonal = nn.ModuleList(
                    [nn.Linear(seq_len, pred_len) for _ in range(n_vars)]
                )
                self.linear_trend = nn.ModuleList(
                    [nn.Linear(seq_len, pred_len) for _ in range(n_vars)]
                )
            else:
                self.linear_seasonal = nn.Linear(seq_len, pred_len)
                self.linear_trend = nn.Linear(seq_len, pred_len)

        def forward(self, x: Any, *args: Any) -> Any:
            trend = self.decomp(x)
            seasonal = x - trend
            if self.individual:
                seasonal_out = torch.stack(
                    [self.linear_seasonal[i](seasonal[:, :, i]) for i in range(seasonal.shape[2])],
                    dim=-1,
                )
                trend_out = torch.stack(
                    [self.linear_trend[i](trend[:, :, i]) for i in range(trend.shape[2])],
                    dim=-1,
                )
            else:
                seasonal_out = self.linear_seasonal(seasonal.permute(0, 2, 1)).permute(0, 2, 1)
                trend_out = self.linear_trend(trend.permute(0, 2, 1)).permute(0, 2, 1)
            return seasonal_out + trend_out
else:
    class _MinimalDLinear:  # type: ignore[no-redef]
        pass
