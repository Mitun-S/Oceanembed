"""Any depth, five ways: temperature, anomaly, error bar, truth and difference."""
from __future__ import annotations

import numpy as np
import streamlit as st

from app import charts
from app import data as D

#: name -> (field, units, colour scheme, diverging, caption)
LAYERS = {
    "Temperature": ("temperature", "°C", "turbo", False, "Model output."),
    "Anomaly": ("anomaly", "°C", "", True,
                "Model minus the 2019 to 2021 average for this month. Red is warmer than usual."),
    "Error bar": ("sigma", "°C", "magma", False,
                  "One standard deviation, measured from the model's errors in 2021. It varies with "
                  "place and depth but not with date."),
    "GLORYS": ("truth", "°C", "turbo", False, "The reanalysis value for the same day."),
    "Model minus GLORYS": ("difference", "°C", "", True, "Red: the model is too warm."),
}


def render() -> None:
    st.title("Depth maps")
    f = D.field(st.session_state.date)
    c = st.columns([2, 3], gap="large")
    name = c[0].selectbox("Show", list(LAYERS))
    depth = c[1].select_slider("Depth (m)", D.DEPTHS, value=100, key="mp_depth")
    key, units, scheme, diverging, caption = LAYERS[name]
    cube = f["temperature"] - f["truth"] if key == "difference" else f[key]
    level = cube[:, :, D.DEPTHS.index(depth)]
    charts.basin_map(level, f["land_mask"], units=units, key=f"mp_{key}", scheme=scheme,
                     diverging=diverging, height=540)
    st.caption(caption)
    m = st.columns(4)
    m[0].metric("Mean", f"{np.nanmean(level):.2f} °C")
    m[1].metric("Lowest", f"{np.nanmin(level):.2f} °C")
    m[2].metric("Highest", f"{np.nanmax(level):.2f} °C")
    if key == "difference":
        m[3].metric("RMSE at this depth", f"{np.sqrt(np.nanmean(level ** 2)):.2f} °C")
