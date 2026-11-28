"""Drift and monitoring helpers: PSI, MAE per group, the promotion rule."""

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error


def psi(expected, actual, bins: int = 10, eps: float = 1e-6) -> float:
    """Population Stability Index between two samples.

    Bin edges are the quantiles of the `expected` (train) sample, so each
    train bin holds about 1/bins of the rows. Missing values are ignored.
    """
    e = pd.Series(expected).dropna().to_numpy(dtype=float)
    a = pd.Series(actual).dropna().to_numpy(dtype=float)
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # column has (almost) one value: nothing to compare
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    p_e = np.clip(np.histogram(e, edges)[0] / len(e), eps, None)
    p_a = np.clip(np.histogram(a, edges)[0] / len(a), eps, None)
    return float(np.sum((p_a - p_e) * np.log(p_a / p_e)))


def psi_table(train: pd.DataFrame, later: pd.DataFrame, columns: List[str],
              bins: int = 10) -> Dict[str, float]:
    return {c: round(psi(train[c], later[c], bins), 4) for c in columns}


def mae_by_group(df: pd.DataFrame, y_pred, group_col: str, target: str) -> Dict[str, float]:
    """MAE separately for each value of the group column."""
    tmp = pd.DataFrame({"g": df[group_col].to_numpy(),
                        "err": np.abs(df[target].to_numpy() - np.asarray(y_pred))})
    return {str(k): round(float(v), 4) for k, v in tmp.groupby("g")["err"].mean().items()}


def should_promote(mae_v1: float, mae_v2: float, min_improvement: float = 0.12) -> bool:
    """Client rule: promote v2 only if its MAE is at least 12% lower than v1's."""
    return mae_v2 <= mae_v1 * (1 - min_improvement)


def mae(y_true, y_pred) -> float:
    return float(mean_absolute_error(y_true, y_pred))
