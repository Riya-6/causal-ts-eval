"""
causal_eval.dataset_loader
==========================
Download, cache, and serve standard time-series datasets.

Supported datasets
------------------
* ETTh1        — Electricity Transformer Temperature (hourly)
* Weather      — 21 meteorological variables (10-min)
* Electricity  — 321 electricity clients (hourly)

Standard train/val/test splits follow the conventions used in the original
PatchTST / iTransformer papers:

    ETTh1 / ETTh2 : 12 months / 4 months / 4 months (≈ 8545 / 2881 / 2881)
    Weather        : 70% / 10% / 20%
    Electricity    : 70% / 10% / 20%
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public dataset registry
# ---------------------------------------------------------------------------

# Working download URLs for benchmark datasets.
# Note: Time-Series-Library stores large CSVs via Git LFS (not raw-accessible).
# ETTh1 → original ETDataset repo (no LFS).
# Weather → Jena Climate 2009–2016 (Max Planck Institute, hosted by TensorFlow)
#           which is the underlying data for the TS-benchmark "weather" split.
#           The loader converts it automatically (see _parse_csv / _clean).
# Electricity → TSlib releases page (not auto-downloadable; place manually).
_DATASET_URLS: dict[str, str] = {
    "ETTh1": (
        "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/"
        "main/ETT-small/ETTh1.csv"
    ),
    # Jena Climate zip — extracted and cleaned to data/weather.csv by the loader
    "Weather": (
        "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"
        "jena_climate_2009_2016.csv.zip"
    ),
}

# Sentinel value used in Jena Climate wind-speed columns to indicate missing data.
_SENTINEL: float = -9999.0

# Canonical split sizes (number of rows).  -1 means "use ratios".
_SPLIT_SIZES: dict[str, dict[str, int]] = {
    "ETTh1":       {"train": 8545, "val": 2881, "test": 2881},
    "ETTh2":       {"train": 8545, "val": 2881, "test": 2881},
    "Weather":     {"train": -1,   "val": -1,   "test": -1},
    "Electricity": {"train": -1,   "val": -1,   "test": -1},
    "JenaClimate": {"train": -1,   "val": -1,   "test": -1},  # 70092 hourly rows, use ratios
}
_SPLIT_RATIOS = {"train": 0.7, "val": 0.1, "test": 0.2}

# Number of rows to keep from the Jena dataset (≈ 1 year at 10-min frequency)
# to stay comparable with the TSlib "weather" benchmark split.
_WEATHER_ROWS = 52560

# Canonical split sizes (number of rows).  -1 means "remainder".
_SPLIT_SIZES: dict[str, dict[str, int]] = {
    "ETTh1":       {"train": 8545, "val": 2881, "test": 2881},
    "ETTh2":       {"train": 8545, "val": 2881, "test": 2881},
    "Weather":     {"train": -1,   "val": -1,   "test": -1},   # use ratios
    "Electricity": {"train": -1,   "val": -1,   "test": -1},
    "JenaClimate": {"train": -1,   "val": -1,   "test": -1},   # 70092 hourly rows
}
_SPLIT_RATIOS = {"train": 0.7, "val": 0.1, "test": 0.2}


class DatasetLoader:
    """Load, cache, split, and window standard TS benchmark datasets.

    Parameters
    ----------
    data_dir : str or Path
        Root directory where downloaded CSVs are cached.

    Examples
    --------
    >>> loader = DatasetLoader("data/")
    >>> df = loader.load("ETTh1")
    >>> train_arr, train_means, train_stds = loader.get_split("ETTh1", "train")
    >>> for x, y in loader.get_windows("ETTh1", "test", seq_len=96, pred_len=96):
    ...     pass  # x: (96, n_vars), y: (96, n_vars)
    """

    def __init__(self, data_dir: str | Path = "data") -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

        # Cache: dataset_name → (DataFrame, split_indices)
        self._dfs: dict[str, pd.DataFrame] = {}
        self._split_indices: dict[str, dict[str, tuple[int, int]]] = {}
        # Normalisation statistics (computed on train split)
        self._means: dict[str, np.ndarray] = {}
        self._stds: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------
    # Loading and downloading
    # ------------------------------------------------------------------

    def load(self, dataset_name: str, force_download: bool = False) -> pd.DataFrame:
        """Load a dataset into memory, downloading it if necessary.

        Parameters
        ----------
        dataset_name : str
            One of ``"ETTh1"``, ``"Weather"``, ``"Electricity"``.
        force_download : bool
            If ``True``, re-download even if the file already exists locally.

        Returns
        -------
        pd.DataFrame
            DataFrame with a ``datetime`` index and one column per variable.
        """
        if dataset_name in self._dfs and not force_download:
            return self._dfs[dataset_name]

        local_path = self.data_dir / f"{dataset_name}.csv"
        if not local_path.exists() or force_download:
            self._download(dataset_name, local_path)

        df = self._parse_csv(local_path)
        self._dfs[dataset_name] = df
        self._compute_splits(dataset_name, df)
        self._fit_normaliser(dataset_name, df)
        logger.info("Loaded %s: shape=%s", dataset_name, df.shape)
        return df

    def _download(self, dataset_name: str, local_path: Path) -> None:
        url = _DATASET_URLS.get(dataset_name)
        if url is None:
            raise ValueError(
                f"Unknown dataset {dataset_name!r}.  "
                f"Known datasets: {list(_DATASET_URLS.keys())}\n"
                f"For 'Electricity', download manually from the TSlib repo and "
                f"place it at {local_path}."
            )
        logger.info("Downloading %s from %s …", dataset_name, url)
        response = requests.get(url, timeout=180)
        response.raise_for_status()

        if url.endswith(".zip"):
            # Jena Climate is a zip — extract the CSV and post-process it.
            import io, zipfile
            with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
                csv_name = next(n for n in zf.namelist() if n.endswith(".csv"))
                raw_bytes = zf.read(csv_name)
            df = self._parse_jena_climate(raw_bytes)
            df.to_csv(local_path)
            logger.info("Saved cleaned Weather CSV to %s (%d rows)", local_path, len(df))
        else:
            local_path.write_bytes(response.content)
            logger.info("Saved to %s", local_path)

    @staticmethod
    def _parse_jena_climate(raw_bytes: bytes) -> pd.DataFrame:
        """Parse and clean the Jena Climate CSV.

        Handles:
        * Day-first date format  ``DD.MM.YYYY HH:MM:SS``
        * -9999 sentinel values in wind-speed columns (forward-filled)
        * Truncation to ``_WEATHER_ROWS`` rows for benchmark parity
        """
        import io
        df = pd.read_csv(io.BytesIO(raw_bytes))
        df["Date Time"] = pd.to_datetime(df["Date Time"], dayfirst=True)
        df = df.set_index("Date Time")
        df.index.name = "date"

        # Clean sentinel values
        df = df.where(df > _SENTINEL, other=np.nan)
        n_bad = df.isnull().sum().sum()
        if n_bad:
            logger.warning("Replaced %d sentinel (-9999) values with NaN; forward-filling.", n_bad)
            df = df.ffill()

        # Trim to benchmark length starting from the first full year boundary
        df = df.iloc[:_WEATHER_ROWS]
        return df

    @staticmethod
    def _parse_csv(path: Path) -> pd.DataFrame:
        """Parse a generic benchmark CSV into a numeric DataFrame with a datetime index."""
        df = pd.read_csv(path)

        # Normalise the first column name — handles files saved with an unnamed index.
        if df.columns[0] in ("", "Unnamed: 0"):
            df = df.rename(columns={df.columns[0]: "date"})

        # Find the date/time column.
        date_col = next(
            (c for c in df.columns
             if c.lower() in ("date", "date time") or c.lower().startswith("date")),
            None,
        )
        if date_col is not None:
            sample = str(df[date_col].iloc[0])
            # Jena Climate uses DD.MM.YYYY; ISO-8601 starts with YYYY.
            dayfirst = not sample[:4].isdigit()
            df[date_col] = pd.to_datetime(df[date_col], dayfirst=dayfirst)
            df = df.set_index(date_col)
            df.index.name = "date"

        df = df.select_dtypes(include=[np.number])

        # Clean any residual sentinel values (e.g. -9999 from Jena wind columns).
        sentinel_mask = df < (_SENTINEL + 1)
        n_bad = int(sentinel_mask.values.sum())
        if n_bad:
            logger.warning(
                "Found %d residual sentinel values in %s; forward-filling.", n_bad, path.name
            )
            df = df.where(~sentinel_mask, other=np.nan).ffill()

        return df

    # ------------------------------------------------------------------
    # Splits
    # ------------------------------------------------------------------

    def _compute_splits(self, dataset_name: str, df: pd.DataFrame) -> None:
        T = len(df)
        sizes = _SPLIT_SIZES.get(dataset_name, {"train": -1, "val": -1, "test": -1})

        if sizes["train"] > 0:
            train_end = sizes["train"]
            val_end = train_end + sizes["val"]
            test_end = val_end + sizes["test"]
        else:
            train_end = int(T * _SPLIT_RATIOS["train"])
            val_end = train_end + int(T * _SPLIT_RATIOS["val"])
            test_end = T

        self._split_indices[dataset_name] = {
            "train": (0, train_end),
            "val":   (train_end, val_end),
            "test":  (val_end, test_end),
        }

    def _fit_normaliser(self, dataset_name: str, df: pd.DataFrame) -> None:
        train_start, train_end = self._split_indices[dataset_name]["train"]
        train_data = df.iloc[train_start:train_end].values.astype(np.float32)
        self._means[dataset_name] = train_data.mean(axis=0)
        self._stds[dataset_name] = train_data.std(axis=0).clip(min=1e-8)

    def get_split(
        self,
        dataset_name: str,
        split: str,
        normalise: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return a split as a numpy array.

        Parameters
        ----------
        dataset_name : str
        split : {"train", "val", "test"}
        normalise : bool
            If ``True``, apply per-variable standardisation using training
            statistics.

        Returns
        -------
        data : np.ndarray
            Shape ``(T_split, n_vars)``.
        means : np.ndarray
            Per-variable training mean (shape ``(n_vars,)``).
        stds : np.ndarray
            Per-variable training std (shape ``(n_vars,)``).
        """
        if dataset_name not in self._dfs:
            self.load(dataset_name)

        df = self._dfs[dataset_name]
        start, end = self._split_indices[dataset_name][split]
        data = df.iloc[start:end].values.astype(np.float32)
        means = self._means[dataset_name]
        stds = self._stds[dataset_name]

        if normalise:
            data = (data - means) / stds

        return data, means, stds

    # ------------------------------------------------------------------
    # Windowing
    # ------------------------------------------------------------------

    def get_windows(
        self,
        dataset_name: str,
        split: str,
        seq_len: int,
        pred_len: int,
        stride: int = 1,
        normalise: bool = True,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield sliding windows from a dataset split.

        Parameters
        ----------
        dataset_name : str
        split : {"train", "val", "test"}
        seq_len : int
            Input sequence length.
        pred_len : int
            Forecast horizon length.
        stride : int
            Step size between consecutive windows.
        normalise : bool
            Apply per-variable standardisation.

        Yields
        ------
        x : np.ndarray
            Input window, shape ``(seq_len, n_vars)``.
        y : np.ndarray
            Target window, shape ``(pred_len, n_vars)``.
        """
        data, _, _ = self.get_split(dataset_name, split, normalise=normalise)
        window_len = seq_len + pred_len
        T = len(data)

        for start in range(0, T - window_len + 1, stride):
            x = data[start: start + seq_len]
            y = data[start + seq_len: start + window_len]
            yield x, y

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def var_names(self, dataset_name: str) -> list[str]:
        """Return the list of variable names for a dataset.

        Parameters
        ----------
        dataset_name : str

        Returns
        -------
        list[str]
        """
        if dataset_name not in self._dfs:
            self.load(dataset_name)
        return list(self._dfs[dataset_name].columns)

    def denormalise(self, dataset_name: str, data: np.ndarray) -> np.ndarray:
        """Reverse the per-variable standardisation.

        Parameters
        ----------
        dataset_name : str
        data : np.ndarray
            Normalised data, shape ``(T, n_vars)``.

        Returns
        -------
        np.ndarray
            Denormalised data, same shape.
        """
        return data * self._stds[dataset_name] + self._means[dataset_name]
