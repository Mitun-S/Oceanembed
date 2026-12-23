"""The temperature profile under one point."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from app import charts
from app import data as D

DEFAULT = (18.25, 87.5)


def render() -> None:
    st.title("Profile")
    st.markdown("Click the map to see the water column under that point.")
    f = D.field(st.session_state.date)
    left, right = st.columns([3, 2], gap="large")
    with left:
        depth = st.select_slider("Map depth (m)", D.DEPTHS, value=100, key="pr_depth")
        picked = charts.basin_map(f["temperature"][:, :, D.DEPTHS.index(depth)], f["land_mask"],
                                  units="°C", key="pr_map", height=400)
    lat, lon = picked or DEFAULT
    i, j = D.cell(lat, lon)
    model, truth = f["temperature"][i, j], f["truth"][i, j]
    if not np.isfinite(model).any():
        right.info("No profile here. The model covers water deeper than 1000 m.")
        return
    with right:
        st.subheader(charts.where(lat, lon))
        st.altair_chart(charts.profile({"model": model, "GLORYS": truth,
                                        "climatology": f["climatology"][i, j]}, f["sigma"][i, j]),
                        width="stretch")
        st.caption("Shaded band: ±1σ. GLORYS is the reanalysis the model tries to reproduce; "
                   "the model did not see it for this day.")
    table = pd.DataFrame({"depth (m)": D.DEPTHS, "model (°C)": model, "±1σ (°C)": f["sigma"][i, j],
                          "GLORYS (°C)": truth, "difference (°C)": model - truth})
    with st.expander("Values"):
        st.dataframe(table.round(2), hide_index=True)
    st.download_button("Download CSV", table.to_csv(index=False, float_format="%.3f"),
                       f"profile_{f['date']}_{lat:.2f}N_{lon:.2f}E.csv", "text/csv")
