"""Force-regression metrics in newtons, using the handbook's definitions (sec. 3.5, 6.6).

If Person 3's shared evaluation script becomes the group standard, use that
for the final comparison; this file only exists so the GNN can be checked on
its own, and follows the same formulas.
"""
from __future__ import annotations

import numpy as np

AXES = ("x", "y", "z")


def force_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """y_true, y_pred: (N, 3) forces in newtons. Returns a flat dict of floats."""
    e = np.asarray(y_pred, float) - np.asarray(y_true, float)
    out = {"n": int(len(e))}
    for k, a in enumerate(AXES):
        out[f"rmse_{a}"] = float(np.sqrt(np.mean(e[:, k] ** 2)))
        out[f"mae_{a}"] = float(np.mean(np.abs(e[:, k])))
        ss_tot = np.sum((y_true[:, k] - y_true[:, k].mean()) ** 2)
        out[f"r2_{a}"] = float(1 - np.sum(e[:, k] ** 2) / ss_tot) if ss_tot > 0 else float("nan")
    out["rmse_t"] = float(np.sqrt(np.mean(e[:, 0] ** 2 + e[:, 1] ** 2)))   # tangential
    out["rmse_all"] = float(np.sqrt(np.mean(e ** 2)))
    out["mae_all"] = float(np.mean(np.abs(e)))
    return out
