"""Rank cells where another observation would add most."""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from oceanembed.inference import predict
from oceanembed.products.observation_priority import observation_priority

from app import charts, theme
from app import data as D

MIN_KM_APART = 300


def _top(priority: np.ndarray, n: int) -> pd.DataFrame:
    """Highest-ranked cells, skipping any within MIN_KM_APART of one already chosen."""
    la, lo = np.meshgrid(D.LAT, D.LON, indexing="ij")
    p, rows = np.where(np.isfinite(priority), priority, -1.0), []
    while len(rows) < n and p.max() > 0:
        i, j = np.unravel_index(np.argmax(p), p.shape)
        rows.append({"rank": len(rows) + 1, "lat": D.LAT[i], "lon": D.LON[j], "score": p[i, j]})
        km = 111.2 * np.hypot(la - D.LAT[i], (lo - D.LON[j]) * np.cos(np.deg2rad(D.LAT[i])))
        p[km < MIN_KM_APART] = -1
    return pd.DataFrame(rows)


def render() -> None:
    st.title("Where to measure")
    st.markdown("Cells rank high when the water is unusual, the model is unsure, **and** no Argo "
                "float has been near.")
    f = D.field(st.session_state.date)
    c = st.columns(4, gap="large")
    weights = (c[0].slider("Weight: unusual water", 0.0, 3.0, 1.0, 0.5),
               c[1].slider("Weight: model error", 0.0, 3.0, 1.0, 0.5),
               c[2].slider("Weight: distance to a float", 0.0, 3.0, 1.0, 0.5))
    n = c[3].slider("Suggestions", 3, 20, 10)
    if sum(weights) == 0:
        st.info("Give at least one factor some weight.")
        return
    deep = f["valid_mask"][:, :, -1]
    with np.errstate(all="ignore"):
        anomaly = np.where(deep, np.abs(np.nan_to_num(f["anomaly"])).mean(axis=2), np.nan)
        sigma = np.where(deep, np.nan_to_num(f["sigma"]).mean(axis=2), np.nan)
    priority = observation_priority(anomaly, sigma,
                                    np.where(deep, predict._argo_sparsity(), np.nan),
                                    weights=weights)
    top = _top(priority, n)
    left, right = st.columns([3, 1], gap="large")
    with left:
        charts.basin_map(priority, f["land_mask"], units="score (0 to 1)", key="ms_map",
                         scheme="magma", height=460, overlay=charts.points(
                             top, color=theme.CYAN, size=90,
                             tooltip=["rank:Q", alt.Tooltip("score:Q", format=".2f")]))
    right.dataframe(top.round(2), hide_index=True)
    st.caption(f"Suggestions are at least {MIN_KM_APART} km apart. Float positions are from 2022. "
               "This is a simple ranking, not an observing-system design study.")
