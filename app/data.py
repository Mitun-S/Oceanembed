"""Cached access to the model, the shipped dataset and the saved scores."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import streamlit as st

from oceanembed import config
from oceanembed.derived.heat_content import heat_content_field
from oceanembed.evaluate import argo_matches
from oceanembed.inference import predict
from oceanembed.utils import io

LAT = np.asarray(config.LAT, dtype="float64")
LON = np.asarray(config.LON, dtype="float64")
DEPTHS = list(config.DEPTHS)


@st.cache_data(show_spinner=False)
def saved(name: str) -> dict:
    """A results file from artifacts/, or {} when it has not been produced."""
    path = config.art(name)
    return io.load_json(path) if os.path.exists(path) else {}


@st.cache_data(show_spinner=False)
def dates() -> list[str]:
    """The test-year days. Training never read them."""
    return [str(d) for d in predict.available_dates() if d.year in config.TEST_YEARS]


@st.cache_data(show_spinner="Running the model ...", max_entries=12)
def field(date: str) -> dict:
    """Model output for the basin, with the GLORYS temperature and surface fields for that day."""
    g, out = predict._grids(), predict.reconstruct_grid(date)
    t = predict._nearest_time_index(date)
    return {"date": str(out["date"]), "temperature": out["temp"], "sigma": out["uncertainty"],
            "anomaly": out["anomaly"], "priority": out["priority"], "valid_mask": out["valid_mask"],
            "land_mask": out["land_mask"], "truth": g["temp"][t],
            "climatology": predict._climatology()[pd.Timestamp(date).month - 1],
            **{k: g[k][t] for k in predict.SURFACE}}


@st.cache_data(show_spinner="Integrating heat content ...", max_entries=12)
def heat(date: str) -> dict:
    h = heat_content_field(field(date))
    return {"tchp": h["tchp"], "d26": h["d26"], "ohc": h["ohc_0_zref"]}


@st.cache_data(show_spinner=False)
def floats() -> pd.DataFrame:
    """2022 Argo profiles that were scored, one row each, with the day they were matched to."""
    a, times = argo_matches(), predict._grids()["times"]
    df = pd.DataFrame({"lat": a["lat"], "lon": a["lon"], "date": times[a["t"]].astype(str)})
    df["profile"] = list(a["truth"])
    return df


def cell(lat: float, lon: float) -> tuple[int, int]:
    return int(np.argmin(np.abs(LAT - lat))), int(np.argmin(np.abs(LON - lon)))
