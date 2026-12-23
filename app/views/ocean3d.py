"""The basin as a volume."""
from __future__ import annotations

import numpy as np
import streamlit as st

from app import charts
from app import data as D
from app.three_d import scene


def render() -> None:
    st.title("3-D ocean")
    st.markdown("Fifteen depth levels, with Argo floats from within five days in green. Drag to "
                "orbit, scroll to zoom, and click the water for its profile below.")
    c = st.columns([3, 3, 1, 1], gap="large", vertical_alignment="bottom")
    field = c[0].segmented_control("Show", ["temperature", "error bar", "26 °C layer"], default="temperature",
                                   key="o3_field") or "temperature"
    stretch = c[1].slider("Vertical stretch", 200, 3000, 1000, 100,
                          help="The basin is about 6,300 km wide and only 1 km deep here, so it "
                               "has to be stretched to be seen.")
    floats = c[2].toggle("Floats", value=True)
    rotate = c[3].toggle("Rotate", value=False)
    clicked = scene.show(scene.payload(st.session_state.date), key="scene", height=600,
                         exaggeration=stretch, field=field, floats=floats, rotate=rotate)
    st.caption("Gaps are land or water shallower than 1000 m, which the model does not cover.")
    if not clicked:
        return
    f, (i, j) = D.field(st.session_state.date), D.cell(clicked["lat"], clicked["lon"])
    st.subheader(charts.where(D.LAT[i], D.LON[j]))
    if np.isfinite(f["temperature"][i, j]).any():
        st.altair_chart(charts.profile({"model": f["temperature"][i, j], "GLORYS": f["truth"][i, j]},
                                       f["sigma"][i, j], 340), width="stretch")
    else:
        st.info("The model does not cover this point.")
