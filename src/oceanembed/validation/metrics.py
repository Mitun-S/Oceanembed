"""Error metrics for (N, 15) temperature profiles, NaN-safe.

`r2` is pooled over depth, so the vertical temperature gradient alone gives it a high floor. Read
`r2_by_depth`, `corr_by_depth` or `skill_vs_clim` to judge a model.
"""
from __future__ import annotations

import numpy as np

from oceanembed import config


def _rmse(err: np.ndarray, axis=None):
    return np.sqrt(np.nanmean(err ** 2, axis=axis))


def correlation_by_depth(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Pearson correlation at each depth, over the rows where both arrays are finite."""
    out = np.full(y_true.shape[1], np.nan)
    for k in range(y_true.shape[1]):
        m = np.isfinite(y_true[:, k]) & np.isfinite(y_pred[:, k])
        if m.sum() > 2 and y_true[m, k].std() > 0 and y_pred[m, k].std() > 0:
            out[k] = np.corrcoef(y_true[m, k], y_pred[m, k])[0, 1]
    return out


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_clim: np.ndarray | None = None) -> dict:
    """Score predictions against truth. `y_clim` is the climatology at the same rows, for skill."""
    y_true = np.asarray(y_true, dtype="float64")
    y_pred = np.asarray(y_pred, dtype="float64")
    assert y_true.shape == y_pred.shape and y_true.shape[1] == config.N_DEPTHS, (
        f"expected matching (N, {config.N_DEPTHS}) arrays, got {y_true.shape} and {y_pred.shape}")

    err = y_pred - y_true
    rmse = float(_rmse(err))
    ss_tot = np.nansum((y_true - np.nanmean(y_true)) ** 2)
    tot_d = np.nansum((y_true - np.nanmean(y_true, axis=0)) ** 2, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2_by_depth = np.where(tot_d > 0, 1.0 - np.nansum(err ** 2, axis=0) / tot_d, np.nan)
    corr = correlation_by_depth(y_true, y_pred)

    skill = skill_by_depth = None
    if y_clim is not None:
        y_clim = np.asarray(y_clim, dtype="float64")
        assert y_clim.shape == y_true.shape, f"y_clim must be {y_true.shape}, got {y_clim.shape}"
        # Score climatology only where the prediction was scored, so both use the same points.
        clim_err = np.where(np.isfinite(err), y_clim - y_true, np.nan)
        rmse_clim = float(_rmse(clim_err))
        skill = float(1.0 - rmse / rmse_clim) if rmse_clim > 0 else None
        with np.errstate(divide="ignore", invalid="ignore"):
            skill_by_depth = (1.0 - _rmse(err, 0) / _rmse(clim_err, 0)).tolist()

    return dict(
        rmse=rmse,
        mae=float(np.nanmean(np.abs(err))),
        bias=float(np.nanmean(err)),
        corr=float(np.nanmean(corr)),
        r2=float(1.0 - np.nansum(err ** 2) / ss_tot) if ss_tot > 0 else float("nan"),
        skill_vs_clim=skill,
        rmse_by_depth=_rmse(err, 0).tolist(),
        mae_by_depth=np.nanmean(np.abs(err), axis=0).tolist(),
        bias_by_depth=np.nanmean(err, axis=0).tolist(),
        corr_by_depth=corr.tolist(),
        r2_by_depth=[float(v) for v in r2_by_depth],
        skill_by_depth=skill_by_depth,
    )
