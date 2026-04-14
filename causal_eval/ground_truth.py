"""
causal_eval.ground_truth
========================
Utilities for constructing and comparing causal adjacency matrices.

Two sources of ground truth are supported:

1. **Granger causality** — data-driven, pairwise Granger tests via
   ``statsmodels``.
2. **Domain knowledge** — hand-specified causal chains from the YAML config.

The ``GroundTruth`` class unifies both sources and exposes helper methods to
compute which variables *should* (or *should not*) respond to a given
intervention.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# statsmodels is imported lazily to allow the module to load even if the
# package is absent (tests can mock it).
try:
    from statsmodels.tsa.stattools import grangercausalitytests
    _HAS_STATSMODELS = True
except ImportError:  # pragma: no cover
    _HAS_STATSMODELS = False
    logger.warning("statsmodels not found; Granger causality tests will be unavailable.")


class GroundTruth:
    """Build, store, and compare causal adjacency matrices.

    Parameters
    ----------
    var_names : list[str]
        Ordered list of variable names matching the columns in the dataset.

    Attributes
    ----------
    n_vars : int
        Number of variables.
    granger_adj : np.ndarray or None
        Binary adjacency matrix from Granger causality (set after calling
        ``granger_causality_graph``).
    domain_adj : np.ndarray or None
        Binary adjacency matrix from domain knowledge (set after calling
        ``domain_knowledge_graph``).
    granger_pvalues : np.ndarray or None
        p-value matrix corresponding to ``granger_adj``.
    """

    def __init__(self, var_names: list[str]) -> None:
        self.var_names = var_names
        self.n_vars = len(var_names)
        self.granger_adj: np.ndarray | None = None
        self.domain_adj: np.ndarray | None = None
        self.granger_pvalues: np.ndarray | None = None

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------

    def granger_causality_graph(
        self,
        data: np.ndarray,
        max_lag: int = 5,
        significance_level: float = 0.05,
        max_samples: int = 10_000,
        difference: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute a Granger causal graph via pairwise hypothesis tests.

        For every ordered pair ``(i, j)`` with ``i != j``, this method runs
        the Granger causality F-test from ``statsmodels`` with lags
        ``1 … max_lag`` and records the *minimum* p-value across lags.  If
        that minimum p-value is below ``significance_level``, variable ``i``
        is said to Granger-cause variable ``j`` and ``adj[i, j] = 1``.

        Stationarity
        ------------
        Granger causality requires stationary series.  When ``difference=True``
        (default), the data are first-differenced before testing — a conservative
        but safe choice that removes linear trends without modelling them
        explicitly.  The adjacency interpretation is unchanged: if the *change*
        in X predicts the *change* in Y, X Granger-causes Y.

        Runtime
        -------
        For large datasets the test is run on a random contiguous sub-sequence
        of length ``max_samples`` (default 10 000).  This keeps each pairwise
        regression under a second while preserving temporal autocorrelation.

        Parameters
        ----------
        data : np.ndarray
            Shape ``(T, n_vars)``.
        max_lag : int
            Maximum lag order to test.
        significance_level : float
            Family-wise error rate used for the Bonferroni correction.
            The per-pair threshold applied is ``significance_level / n_pairs``,
            where ``n_pairs = n_vars * (n_vars - 1)``.  Default ``0.05``
            gives a corrected per-pair threshold of roughly ``0.001`` for 7
            variables and ``0.0003`` for 14 variables.
        max_samples : int
            Maximum number of contiguous rows to use.  If ``T > max_samples``
            a random contiguous block is drawn.
        difference : bool
            If ``True``, first-difference each series before testing.

        Returns
        -------
        adj : np.ndarray
            Binary adjacency matrix ``(n_vars, n_vars)``.
            ``adj[i, j] = 1`` iff variable ``i`` Granger-causes variable ``j``.
        pvalues : np.ndarray
            Minimum p-value matrix, same shape.

        Raises
        ------
        RuntimeError
            If ``statsmodels`` is not installed.
        """
        if not _HAS_STATSMODELS:
            raise RuntimeError("statsmodels is required for Granger causality tests.")

        T, n = data.shape
        if n != self.n_vars:
            raise ValueError(
                f"data has {n} columns but GroundTruth was initialised with "
                f"{self.n_vars} variables."
            )

        # --- Subsample if necessary ---
        if T > max_samples:
            # Pick a random contiguous block, but leave room for max_lag rows
            rng = np.random.default_rng(42)
            start = int(rng.integers(0, T - max_samples))
            data = data[start: start + max_samples]
            logger.info(
                "Dataset has %d rows; subsampled contiguous block [%d:%d] "
                "(%d rows) for Granger tests.",
                T, start, start + max_samples, max_samples,
            )
            T = max_samples

        # --- First-difference for stationarity ---
        if difference:
            data = np.diff(data, axis=0)
            logger.debug("First-differenced data for stationarity (now %d rows).", len(data))

        n_pairs = n * (n - 1)
        # Apply Bonferroni correction: threshold = alpha / n_pairs
        corrected_alpha = significance_level / n_pairs
        logger.info(
            "Granger test: n_pairs=%d, nominal alpha=%.4f, "
            "Bonferroni-corrected alpha=%.6f",
            n_pairs, significance_level, corrected_alpha,
        )

        adj = np.zeros((n, n), dtype=int)
        pvalues = np.ones((n, n), dtype=float)
        done = 0

        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                # grangercausalitytests expects column order [effect, cause]
                pair_data = np.column_stack([data[:, j], data[:, i]])
                try:
                    results = grangercausalitytests(pair_data, maxlag=max_lag, verbose=False)
                    # Minimum p-value of the F-test across all lag orders tested
                    min_pval = min(
                        results[lag][0]["ssr_ftest"][1]
                        for lag in range(1, max_lag + 1)
                    )
                    pvalues[i, j] = min_pval
                    if min_pval < corrected_alpha:
                        adj[i, j] = 1
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Granger test failed for pair (%s->%s): %s",
                        self.var_names[i], self.var_names[j], exc,
                    )
                done += 1
                if done % max(1, n_pairs // 10) == 0:
                    logger.info("  Granger progress: %d/%d pairs tested.", done, n_pairs)

        self.granger_adj = adj
        self.granger_pvalues = pvalues
        logger.info(
            "Granger graph: %d/%d directed edges significant "
            "(Bonferroni alpha=%.6f)",
            int(adj.sum()), n_pairs, corrected_alpha,
        )
        return adj, pvalues

    def domain_knowledge_graph(
        self,
        causal_chain_config: list[dict[str, Any]],
    ) -> np.ndarray:
        """Build a causal adjacency matrix from hand-specified causal chains.

        Parameters
        ----------
        causal_chain_config : list[dict]
            List of dicts, each with keys ``"cause"`` (str), ``"effects"``
            (list[str]), and optionally ``"description"`` (str).  Matches the
            structure of ``known_causal_chain`` in the YAML config.

        Returns
        -------
        np.ndarray
            Binary adjacency matrix of shape ``(n_vars, n_vars)``.
            ``adj[i, j] = 1`` iff variable ``i`` is listed as a cause of
            variable ``j`` in the config.

        Raises
        ------
        ValueError
            If a variable name in the config is not found in ``self.var_names``.
        """
        name_to_idx = {name: idx for idx, name in enumerate(self.var_names)}
        adj = np.zeros((self.n_vars, self.n_vars), dtype=int)

        for entry in causal_chain_config:
            cause_name: str = entry["cause"]
            if cause_name not in name_to_idx:
                raise ValueError(
                    f"Cause variable {cause_name!r} not in var_names={self.var_names}"
                )
            cause_idx = name_to_idx[cause_name]
            for effect_name in entry.get("effects", []):
                if effect_name not in name_to_idx:
                    raise ValueError(
                        f"Effect variable {effect_name!r} not in var_names={self.var_names}"
                    )
                effect_idx = name_to_idx[effect_name]
                adj[cause_idx, effect_idx] = 1

        self.domain_adj = adj
        logger.info(
            "Domain-knowledge graph built: %d directed edges.", adj.sum()
        )
        return adj

    # ------------------------------------------------------------------
    # Intervention response masks
    # ------------------------------------------------------------------

    def expected_response_mask(
        self,
        intervention_var_idx: int,
        adj: np.ndarray | None = None,
        include_transitive: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute which variables should (and should not) respond to an intervention.

        Parameters
        ----------
        intervention_var_idx : int
            Index of the variable being intervened on.
        adj : np.ndarray or None
            Adjacency matrix to use.  If ``None``, falls back to
            ``self.domain_adj`` then ``self.granger_adj``.
        include_transitive : bool
            If ``True``, follow transitive (indirect) causal paths using BFS.

        Returns
        -------
        should_respond : np.ndarray
            Boolean array of length ``n_vars``.  ``True`` for variables that
            are expected to change under the intervention (direct + transitive
            causal descendants, excluding the intervened variable itself).
        should_not_respond : np.ndarray
            Boolean array of length ``n_vars``.  ``True`` for variables that
            are causally independent of the intervened variable.
        """
        if adj is None:
            adj = self.domain_adj if self.domain_adj is not None else self.granger_adj
        if adj is None:
            raise RuntimeError(
                "No adjacency matrix available.  Call granger_causality_graph() "
                "or domain_knowledge_graph() first."
            )

        n = self.n_vars
        reachable = np.zeros(n, dtype=bool)

        if include_transitive:
            # BFS over causal descendants
            queue = [intervention_var_idx]
            visited = {intervention_var_idx}
            while queue:
                node = queue.pop(0)
                for successor in range(n):
                    if adj[node, successor] == 1 and successor not in visited:
                        reachable[successor] = True
                        visited.add(successor)
                        queue.append(successor)
        else:
            # Only direct effects
            for j in range(n):
                if adj[intervention_var_idx, j] == 1:
                    reachable[j] = True

        should_respond = reachable.copy()
        should_not_respond = ~reachable
        should_not_respond[intervention_var_idx] = False  # exclude the cause itself

        return should_respond, should_not_respond

    # ------------------------------------------------------------------
    # Graph comparison
    # ------------------------------------------------------------------

    def compare_graphs(
        self,
        adj_a: np.ndarray | None = None,
        adj_b: np.ndarray | None = None,
    ) -> dict[str, float]:
        """Measure agreement between two adjacency matrices.

        If ``adj_a`` / ``adj_b`` are ``None``, defaults to
        ``granger_adj`` and ``domain_adj`` respectively.

        Parameters
        ----------
        adj_a, adj_b : np.ndarray or None
            Binary adjacency matrices of shape ``(n_vars, n_vars)``.

        Returns
        -------
        dict[str, float]
            Keys: ``"jaccard"``, ``"precision"``, ``"recall"``, ``"f1"``.
        """
        if adj_a is None:
            adj_a = self.granger_adj
        if adj_b is None:
            adj_b = self.domain_adj
        if adj_a is None or adj_b is None:
            raise RuntimeError("Both adjacency matrices must be set before comparing.")

        # Flatten off-diagonal entries
        mask = ~np.eye(self.n_vars, dtype=bool)
        a = adj_a[mask].astype(bool)
        b = adj_b[mask].astype(bool)

        intersection = (a & b).sum()
        union = (a | b).sum()
        jaccard = float(intersection) / float(union) if union > 0 else 0.0

        tp = float(intersection)
        fp = float((a & ~b).sum())
        fn = float((~a & b).sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        metrics = {"jaccard": jaccard, "precision": precision, "recall": recall, "f1": f1}
        logger.info("Graph comparison: %s", metrics)
        return metrics

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def to_dataframe(self, adj: np.ndarray) -> pd.DataFrame:
        """Return the adjacency matrix as a labelled DataFrame.

        Parameters
        ----------
        adj : np.ndarray
            Shape ``(n_vars, n_vars)``.

        Returns
        -------
        pd.DataFrame
            Rows = causes, columns = effects.
        """
        return pd.DataFrame(adj, index=self.var_names, columns=self.var_names)
