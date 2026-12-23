"""Heat available to a tropical cyclone."""
from __future__ import annotations

import numpy as np
import streamlit as st

from app import charts
from app import data as D

PRODUCTS = {
    "Cyclone heat potential": ("tchp", "kJ/cm²", "plasma",
                               "Heat stored in water warmer than 26 °C. Values above about "
                               "50 kJ/cm² are associated with rapid intensification."),
    "Depth of the 26 °C layer": ("d26", "m", "viridis",
                                 "How deep the warm layer goes. A storm over a shallow layer mixes "
                                 "cold water up and weakens itself."),
    "Heat content, 0 to 700 m": ("ohc", "GJ/m²", "inferno", "Total heat in the upper 700 m."),
}


def render() -> None:
    st.title("Cyclone heat")
    st.markdown("Storms draw on the depth of warm water, not only on how warm the surface is.")
    name = st.segmented_control("Show", list(PRODUCTS), default="Cyclone heat potential",
                                key="cy_product") or "Cyclone heat potential"
    key, units, scheme, caption = PRODUCTS[name]
    f, h = D.field(st.session_state.date), D.heat(st.session_state.date)
    left, right = st.columns([3, 1], gap="large")
    with left:
        picked = charts.basin_map(h[key], f["land_mask"], units=units, key=f"cy_{key}",
                                  scheme=scheme, height=460)
        st.caption(caption)
    with right:
        st.metric("Basin median", f"{np.nanmedian(h[key]):.0f} {units}")
        if key == "tchp":
            v = h["tchp"][np.isfinite(h["tchp"])]
            st.metric("Area above 50 kJ/cm²", f"{np.mean(v > 50):.0%}")
        if picked:
            i, j = D.cell(*picked)
            st.subheader(charts.where(*picked))
            for label, (k, u, _, _) in PRODUCTS.items():
                st.metric(label, f"{h[k][i, j]:.0f} {u}" if np.isfinite(h[k][i, j]) else "none")
        else:
            st.info("Click a cell for its values.")
