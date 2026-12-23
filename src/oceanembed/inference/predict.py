"""Run the monthly model: surface fields in, temperature at 15 depths out.

`reconstruct` answers for one point, `reconstruct_grid` for the whole basin on one date. Surface
fields come from `data/processed/grids.npz` when the full pipeline has been run, and otherwise from
the dataset shipped in `data/monthly_glorys.npz`.
"""
from __future__ import annotations

import functools
import os
import warnings

import numpy as np
import pandas as pd

from oceanembed import config
from oceanembed.climatology import from_bundle
from oceanembed.data import bundle
from oceanembed.products.observation_priority import observation_priority
from oceanembed.utils import grids, io

_SOURCES = {"glorys": "grids.npz", "satellite": "satellite_grids.npz"}
_source = "glorys"

SURFACE = ("sst", "sss", "ssh", "u", "v")


def set_source(source: str) -> str:
    """Choose where surface fields come from. The model was trained on GLORYS surface fields."""
    global _source
    if source not in _SOURCES:
        raise ValueError(f"source must be one of {sorted(_SOURCES)}, got {source!r}")
    if source != _source:
        _source = source
        _grids.cache_clear()
    return _source


def current_source() -> str:
    return _source


def _grid_path(source: str) -> str:
    return os.path.join(config.DATA_PROCESSED, _SOURCES[source])


def source_available(source: str) -> bool:
    return os.path.exists(_grid_path(source)) or (source == "glorys" and os.path.exists(bundle.PATH))


# --------------------------------------------------------------------------- cached loaders
@functools.lru_cache(maxsize=1)
def _grids() -> dict:
    path = _grid_path(_source)
    if os.path.exists(path):
        with np.load(path, allow_pickle=False) as z:
            g = {k: z[k] for k in z.files}
        g["times"] = g["times"].astype("datetime64[D]")
        return g
    if _source == "glorys":
        return bundle.as_grids()
    raise FileNotFoundError(f"{path} is missing. Run `python -m oceanembed.data.download_satellite` "
                            "and then `python -m oceanembed.data.preprocess_satellite`.")


@functools.lru_cache(maxsize=1)
def _model():
    from oceanembed.models.mlp_profile import load_mlp
    return load_mlp(config.art("mlp_model.pt"))


@functools.lru_cache(maxsize=1)
def _sigma() -> np.ndarray:
    """(100, 240, 15) one-sigma error in degC, measured on the validation year."""
    with np.load(config.art("sigma.npz")) as z:
        return z["sigma"].astype("float32")


def _climatology() -> np.ndarray:
    return from_bundle()


@functools.lru_cache(maxsize=1)
def _valid_mask() -> np.ndarray:
    """(lat, lon, depth), True where the training data has water at that depth."""
    path = _grid_path("glorys")
    if os.path.exists(path):
        with np.load(path, allow_pickle=False) as z:
            if "valid_mask" in z.files:
                return z["valid_mask"]
    return bundle.as_grids()["valid_mask"]


def provenance() -> dict:
    """What the served model was trained on, from the record written at training time."""
    return dict(io.load_json(config.art("training.json")), inference_source=_source)


def available_dates() -> list:
    return [pd.Timestamp(t).date() for t in _grids()["times"]]


# ------------------------------------------------------------------------------- features
def _nearest_time_index(date) -> int:
    times = _grids()["times"].astype("datetime64[D]")
    target = np.datetime64(pd.Timestamp(date).date(), "D")
    return int(np.argmin(np.abs((times - target).astype(int))))


def features(i, j, t_idx: int) -> np.ndarray:
    """(N, 11) raw model inputs for grid cells (i, j) at one time step."""
    g = _grids()
    i, j = np.atleast_1d(i), np.atleast_1d(j)
    geo = np.array([grids.latlon_features(la, lo)
                    for la, lo in zip(config.LAT[i], config.LON[j])]).reshape(-1, 4)
    season = grids.day_of_year_features(pd.Timestamp(g["times"][t_idx]).day_of_year)
    return np.column_stack([*(g[k][t_idx, i, j] for k in SURFACE), geo,
                            np.broadcast_to(season, (i.size, 2))]).astype("float32")


def _features_at(i_lat: int, i_lon: int, t_idx: int) -> np.ndarray:
    return features(i_lat, i_lon, t_idx)[0]


# ----------------------------------------------------------------------------- public API
def reconstruct(lat: float, lon: float, date) -> dict:
    """Profile at the grid cell nearest (lat, lon), on the available date nearest `date`.

    `profile_mean` and `profile_std` are None, and `is_land` is True, where the model has no water
    column: land, or shelf cells shallower than 1000 m that the training data leaves out.
    """
    from oceanembed.models.mlp_profile import predict_mlp

    i, j = grids.nearest_lat_index(lat), grids.nearest_lon_index(lon)
    t = _nearest_time_index(date)
    g = _grids()
    when = pd.Timestamp(g["times"][t])
    water = _valid_mask()[i, j]
    out = dict(lat=float(config.LAT[i]), lon=float(config.LON[j]), date=when.date(),
               depths=list(config.DEPTHS), is_land=True, surface=None, profile_mean=None,
               profile_std=None, climatology=None, anomaly=None)
    if g["land_mask"][i, j] or np.isnan(g["sst"][t, i, j]) or not water.any():
        return out

    mean = np.where(water, predict_mlp(_model(), features(i, j, t))[0], np.nan).astype("float32")
    clim = _climatology()[when.month - 1, i, j]
    out.update(is_land=False, surface={k: float(g[k][t, i, j]) for k in SURFACE},
               profile_mean=mean, profile_std=np.where(water, _sigma()[i, j], np.nan),
               climatology=clim, anomaly=mean - clim)
    return out


def reconstruct_grid(date, with_uncertainty: bool = True) -> dict:
    """Whole-basin reconstruction: `temp`, `uncertainty`, `anomaly` (100, 240, 15), `priority`."""
    from oceanembed.models.mlp_profile import predict_mlp

    t = _nearest_time_index(date)
    g = _grids()
    valid = _valid_mask()
    when = pd.Timestamp(g["times"][t])
    ii, jj = np.nonzero(~g["land_mask"] & np.isfinite(g["sst"][t]) & valid.any(axis=2))

    temp = np.full(valid.shape, np.nan, dtype="float32")
    temp[ii, jj] = predict_mlp(_model(), features(ii, jj, t))
    temp = np.where(valid, temp, np.nan)
    anomaly = np.where(valid, temp - _climatology()[when.month - 1], np.nan).astype("float32")

    uncertainty = priority = None
    if with_uncertainty:
        uncertainty = np.where(valid, _sigma(), np.nan)
        # A float needs deep water, so only cells with water at every depth are ranked.
        deep = valid[..., -1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN land columns
            factors = (np.nanmean(np.abs(anomaly), axis=2), np.nanmean(uncertainty, axis=2),
                       _argo_sparsity())
            priority = observation_priority(*(np.where(deep, f, np.nan) for f in factors))

    return dict(date=when.date(), temp=temp, uncertainty=uncertainty, anomaly=anomaly,
                priority=priority, land_mask=g["land_mask"], valid_mask=valid)


@functools.lru_cache(maxsize=1)
def _argo_sparsity() -> np.ndarray:
    """Distance in grid cells to the nearest 2022 Argo profile."""
    from scipy.ndimage import distance_transform_edt

    df = io.load_table(config.art("argo_test")).drop_duplicates(["lat", "lon"])
    has = np.zeros((config.N_LAT, config.N_LON), dtype=bool)
    for la, lo in zip(df["lat"], df["lon"]):
        has[grids.nearest_lat_index(la), grids.nearest_lon_index(lo)] = True
    return distance_transform_edt(~has).astype("float32")
