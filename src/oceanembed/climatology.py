"""Climatology baseline: monthly-mean temperature per cell/depth over the TRAIN years."""
from __future__ import annotations

import functools

import numpy as np
import pandas as pd
from oceanembed import config


def build_climatology(y_train: np.ndarray, meta_train: pd.DataFrame) -> np.ndarray:
    """Y_train:(N,15) + meta_train[month,cell_id] -> (12,100,240,15). Empty cells filled by monthly-global mean."""
    assert y_train.shape[1] == config.N_DEPTHS, "y_train must be (N,15)"
    shape = (12, config.N_LAT, config.N_LON, config.N_DEPTHS)
    ssum = np.zeros(shape, dtype="float64")
    cnt = np.zeros((12, config.N_LAT, config.N_LON), dtype="int64")

    months = meta_train["month"].to_numpy().astype(int) - 1
    cells = meta_train["cell_id"].to_numpy().astype(int)
    ii, jj = np.divmod(cells, config.N_LON)
    np.add.at(ssum, (months, ii, jj), y_train.astype("float64"))
    np.add.at(cnt, (months, ii, jj), 1)

    clim = np.full(shape, np.nan, dtype="float32")
    nz = cnt > 0
    clim[nz] = (ssum[nz] / cnt[nz][:, None]).astype("float32")

    # Fill empty (month,cell) with that month's global-ocean mean profile; if a month has NO data at all
    # (possible with sparse/subsampled input), fall back to the all-month mean.
    global_mean = np.nanmean(clim.reshape(-1, config.N_DEPTHS), axis=0)
    for m in range(12):
        if nz[m].any():
            month_mean = np.nanmean(clim[m].reshape(-1, config.N_DEPTHS), axis=0)
        else:
            month_mean = global_mean
        clim[m][~nz[m]] = month_mean

    return clim


@functools.lru_cache(maxsize=2)
def from_bundle(years: tuple[int, ...] = tuple(config.TRAIN_YEARS)) -> np.ndarray:
    """(12, 100, 240, 15) monthly climatology of the shipped dataset over `years`."""
    from oceanembed.data import bundle

    r = bundle.rows(years)
    meta = pd.DataFrame({"month": r["month"], "cell_id": r["cell_id"]})
    clim = build_climatology(r["y"], meta)
    clim.setflags(write=False)          # shared by every caller
    return clim
