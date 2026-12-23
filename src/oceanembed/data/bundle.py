"""The monthly dataset, packed into one file small enough to ship with the repository.

`data/monthly_glorys.npz` holds 48 mid-month days (2019-2022) for every ocean column that reaches
1000 m: five surface fields and temperature at the 15 model depths, from GLORYS12V1 on the 0.25
degree grid. Values are stored as scaled int16 (temperature to 0.001 degC), so the rounding is far
below any error reported in this project.
"""
from __future__ import annotations

import functools
import os

import numpy as np
import pandas as pd

from oceanembed import config
from oceanembed.utils import grids

PATH = os.path.join(config.ROOT, "data", "monthly_glorys.npz")

#: Stored value = round((physical - offset) / scale).
PACKING = {
    "sst": (0.001, 15.0), "sss": (0.001, 20.0), "ssh": (0.0001, 0.0),
    "u": (0.0001, 0.0), "v": (0.0001, 0.0), "temp": (0.001, 15.0),
}
SURFACE = ("sst", "sss", "ssh", "u", "v")


def pack(name: str, values: np.ndarray) -> np.ndarray:
    scale, offset = PACKING[name]
    q = np.rint((np.asarray(values, dtype="float64") - offset) / scale)
    if not np.isfinite(q).all() or np.abs(q).max() > 32767:
        raise ValueError(f"{name} does not fit the int16 packing (range {np.nanmin(values)} to "
                         f"{np.nanmax(values)})")
    return q.astype("int16")


def unpack(name: str, stored: np.ndarray) -> np.ndarray:
    scale, offset = PACKING[name]
    return (stored.astype("float32") * scale + offset).astype("float32")


def write(X: np.ndarray, y: np.ndarray, meta: pd.DataFrame, land_mask: np.ndarray,
          path: str = PATH, source: str = "real-glorys") -> str:
    """Pack model rows (raw units) into the bundle. Every date must cover the same columns."""
    order = np.lexsort((meta["cell_id"].to_numpy(), meta["date"].to_numpy()))
    dates = np.sort(meta["date"].unique())
    cells = np.sort(meta["cell_id"].unique())
    if len(order) != len(dates) * len(cells):
        raise ValueError("the rows are not a complete dates x columns table")
    shape = (len(dates), len(cells))
    out = {name: pack(name, X[order, k]).reshape(shape) for k, name in enumerate(SURFACE)}
    out["temp"] = pack("temp", y[order]).reshape(*shape, config.N_DEPTHS)
    np.savez_compressed(path, dates=dates.astype("datetime64[D]"), cell_id=cells.astype("int32"),
                        depths=np.asarray(config.DEPTHS, "int32"),
                        land_mask=np.asarray(land_mask, bool), source=source, **out)
    return path


@functools.lru_cache(maxsize=1)
def load(path: str = PATH) -> dict:
    """Bundle in physical units: `dates` (T,), `cell_id` (C,), fields (T, C), `temp` (T, C, 15)."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing. It ships with the repository; rebuild it with "
                                "`python scripts/prepare_dataset.py`.")
    with np.load(path, allow_pickle=False) as z:
        if list(z["depths"]) != list(config.DEPTHS):
            raise ValueError(f"{path} was built for depths {list(z['depths'])}, "
                             f"not {list(config.DEPTHS)}")
        out = {k: unpack(k, z[k]) for k in PACKING}
        out.update(dates=z["dates"].astype("datetime64[D]"), cell_id=z["cell_id"].astype("int64"),
                   land_mask=z["land_mask"], source=str(z["source"]))
    return out


def rows(years) -> dict:
    """Model rows for the given years: `X` (N, 11) raw, `y` (N, 15) degC, plus date/month/cell."""
    b = load()
    t = np.flatnonzero(np.isin(b["dates"].astype("datetime64[Y]").astype(int) + 1970, list(years)))
    if t.size == 0:
        raise ValueError(f"no dates for years {list(years)}")
    i, j = np.divmod(b["cell_id"], config.N_LON)
    geo = np.array([grids.latlon_features(la, lo)
                    for la, lo in zip(config.LAT[i], config.LON[j])])                   # (C, 4)
    doy = pd.DatetimeIndex(b["dates"][t]).day_of_year.to_numpy()
    season = np.array([grids.day_of_year_features(d) for d in doy])                     # (T, 2)
    nt, nc = t.size, b["cell_id"].size
    X = np.concatenate([
        np.stack([b[k][t] for k in SURFACE], axis=-1),
        np.broadcast_to(geo[None], (nt, nc, 4)),
        np.broadcast_to(season[:, None], (nt, nc, 2)),
    ], axis=-1).reshape(-1, config.N_FEAT).astype("float32")
    return dict(X=X, y=b["temp"][t].reshape(-1, config.N_DEPTHS),
                date=np.repeat(b["dates"][t], nc),
                month=np.repeat(pd.DatetimeIndex(b["dates"][t]).month.to_numpy(), nc),
                cell_id=np.tile(b["cell_id"], nt), n_dates=nt, n_cells=nc)


def as_grids() -> dict:
    """The bundle on the full lat/lon grid, in the layout of `data/processed/grids.npz`."""
    b = load()
    i, j = np.divmod(b["cell_id"], config.N_LON)
    nt = b["dates"].size
    out = {}
    for k in SURFACE:
        g = np.full((nt, config.N_LAT, config.N_LON), np.nan, "float32")
        g[:, i, j] = b[k]
        out[k] = g
    temp = np.full((nt, config.N_LAT, config.N_LON, config.N_DEPTHS), np.nan, "float32")
    temp[:, i, j] = b["temp"]
    valid = np.zeros((config.N_LAT, config.N_LON, config.N_DEPTHS), bool)
    valid[i, j] = True
    return dict(out, temp=temp, times=b["dates"], land_mask=b["land_mask"], valid_mask=valid,
                source=b["source"])
