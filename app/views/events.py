"""Eddies and temperature fronts in the surface fields."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from oceanembed.events import eddy, fronts

from app import charts, theme
from app import data as D


def render() -> None:
    st.title("Eddies and fronts")
    f = D.field(st.session_state.date)
    kind = st.segmented_control("Show", ["Eddies", "Fronts"], default="Eddies",
                                key="ev_kind") or "Eddies"
    if kind == "Eddies":
        found = pd.DataFrame(eddy.detect_eddies(f["u"], f["v"]))
        found = found.rename(columns={"centroid_lat": "lat", "centroid_lon": "lon",
                                      "equivalent_radius_km": "radius_km"})
        overlay = alt.layer(*(
            charts.points(found[found.polarity == p], color=c,
                          tooltip=["polarity:N", alt.Tooltip("radius_km:Q", format=".0f")])
            for p, c in (("cyclonic", theme.CYAN), ("anticyclonic", theme.AMBER))))
        charts.basin_map(f["ssh"], f["land_mask"], units="sea level (m)", key="ev_eddy",
                         scheme="viridis", height=540, overlay=overlay)
        c = st.columns(3)
        c[0].metric("Cyclonic (blue rings)", int((found.polarity == "cyclonic").sum()))
        c[1].metric("Anticyclonic (orange rings)", int((found.polarity == "anticyclonic").sum()))
        c[2].metric("Median radius", f"{found.radius_km.median():.0f} km")
        st.caption("Okubo-Weiss detection on the surface currents: patches where rotation outweighs "
                   "strain. One snapshot per month is too sparse to follow an eddy over time.")
        with st.expander("All eddies, largest first"):
            st.dataframe(found[["lat", "lon", "radius_km", "polarity"]].round(2), hide_index=True)
    else:
        out = fronts.detect_fronts(f["sst"])
        charts.basin_map(out["magnitude"], f["land_mask"], units="°C per 100 km", key="ev_front",
                         scheme="inferno", height=540,
                         overlay=charts.points(pd.DataFrame(out["fronts"]).rename(
                             columns={"centroid_lat": "lat", "centroid_lon": "lon"}),
                             color=theme.CYAN,
                             tooltip=[alt.Tooltip("max_gradient:Q", format=".1f",
                                                  title="steepest, °C per 100 km")]))
        c = st.columns(2)
        c[0].metric("Fronts", out["n_fronts"])
        c[1].metric("Detection threshold", f"{out['threshold']:.1f} °C per 100 km")
        st.caption(f"A front is a connected patch in the steepest {100 - out['percentile']:.0f}% of "
                   "this day's surface temperature gradients. The threshold is relative, so a calm "
                   "day still returns its steepest patches.")
