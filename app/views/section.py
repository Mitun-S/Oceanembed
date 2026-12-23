"""A vertical slice through the basin."""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from oceanembed.derived import transect as T

from app import charts
from app import data as D

PRESETS = {
    "Arabian Sea, west to east (15°N)": (15.0, 55.0, 15.0, 72.0),
    "Bay of Bengal, south to north (88°E)": (6.0, 88.0, 20.0, 88.0),
    "Across the south of the basin (7°N)": (7.0, 52.0, 7.0, 95.0),
    "Custom": None,
}
LAYERS = {"Temperature": "temperature", "GLORYS": "truth", "Error bar": "sigma"}


def _chart(sec: dict, key: str, isotherms: list[int]):
    depths = np.asarray(D.DEPTHS, dtype="float64")
    edges = np.concatenate([[0], (depths[1:] + depths[:-1]) / 2, [1000]])
    km, values = sec["distance_km"], sec[key]
    half = float(np.median(np.diff(km))) / 2
    n, k = values.shape
    df = pd.DataFrame({"x0": np.repeat(km - half, k), "x1": np.repeat(km + 1.4 * half, k),
                       "y0": np.tile(edges[:-1], n), "y1": np.tile(np.minimum(edges[1:] * 1.01, 1000), n),
                       "km": np.repeat(km, k), "depth": np.tile(depths, n), "v": values.ravel()})
    x = alt.X("x0:Q", title="distance along the line (km)", scale=alt.Scale(nice=False))
    y = alt.Y("y0:Q", title="depth (m, square-root scale)",
              scale=alt.Scale(type="sqrt", reverse=True, domain=[0, 1000], nice=False))
    heat = alt.Chart(df.dropna()).mark_rect().encode(
        x=x, x2="x1:Q", y=y, y2="y1:Q",
        color=alt.Color("v:Q", title="°C",
                        scale=alt.Scale(scheme="magma" if key == "sigma" else "turbo")),
        tooltip=[alt.Tooltip("km:Q", format=".0f"), alt.Tooltip("depth:Q", title="depth (m)"),
                 alt.Tooltip("v:Q", format=".2f", title="°C")])
    lines = pd.DataFrame([{"x0": a, "y0": z, "isotherm": f"{c} °C"} for c in isotherms
                          for a, z in zip(km, T.isotherm_line(sec, c)) if np.isfinite(z)],
                         columns=["x0", "y0", "isotherm"])
    iso = alt.Chart(lines).mark_line(color="white", strokeWidth=1.5).encode(
        x=x, y=y, detail="isotherm:N", strokeDash=alt.StrokeDash("isotherm:N", title="isotherm"))
    return (heat + iso).properties(height=460)


def render() -> None:
    st.title("Section")
    st.markdown("Cut the ocean along a line and look at the water from the side.")
    c = st.columns([2, 1, 2], gap="large")
    name = c[0].selectbox("Line", list(PRESETS))
    layer = c[1].selectbox("Show", list(LAYERS))
    isotherms = c[2].multiselect("Isotherms (°C)", [10, 15, 20, 26, 28], default=[20, 26])
    ends = PRESETS[name]
    if ends is None:
        n = st.columns(4)
        ends = (n[0].number_input("Start latitude", 5.0, 29.75, 8.0),
                n[1].number_input("Start longitude", 45.0, 104.75, 55.0),
                n[2].number_input("End latitude", 5.0, 29.75, 18.0),
                n[3].number_input("End longitude", 45.0, 104.75, 90.0))
    if ends[:2] == ends[2:]:
        st.info("Choose two different points.")
        return
    f = D.field(st.session_state.date)
    sec = T.sample_transect(T.track_points(*ends, n=120), f, keys=("temperature", "sigma", "truth"))
    if not np.isfinite(sec["temperature"]).any():
        st.info("This line does not cross water deeper than 1000 m.")
        return
    st.altair_chart(_chart(sec, LAYERS[layer], sorted(isotherms)), width="stretch")
    st.caption(f"{charts.where(*ends[:2])} to {charts.where(*ends[2:])}, "
               f"{sec['distance_km'][-1]:,.0f} km. Gaps are land or water shallower than 1000 m. "
               "Isotherms are drawn from the model's temperature.")
