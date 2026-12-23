"""Change the surface at one point and see what the model does with it."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from oceanembed.inference import predict
from oceanembed.models.mlp_profile import predict_mlp

from app import charts
from app import data as D

#: Column, label, largest shift, step, starting shift.
INPUTS = [("sst", "Surface temperature change (°C)", 3.0, 0.5, 0.0),
          ("sss", "Surface salinity change (psu)", 2.0, 0.25, 0.0),
          ("ssh", "Sea level change (m)", 0.3, 0.05, 0.1),
          ("u", "Eastward current change (m/s)", 0.5, 0.1, 0.0),
          ("v", "Northward current change (m/s)", 0.5, 0.1, 0.0)]


def render() -> None:
    st.title("What if")
    st.markdown("Shift the surface at one point and compare the model's answer with its original.")
    c = st.columns(2)
    lat = c[0].slider("Latitude (°N)", 5.0, 29.75, 15.0, 0.25)
    lon = c[1].slider("Longitude (°E)", 45.0, 104.75, 88.0, 0.25)
    i, j = D.cell(lat, lon)
    f = D.field(st.session_state.date)
    if not f["valid_mask"][i, j].any():
        st.info("The model does not cover this point: it is land or shallower than 1000 m.")
        return
    left, right = st.columns([2, 3], gap="large")
    with left:
        shift = [st.slider(label, -top, top, start, step, key=f"wi_{k}")
                 for k, label, top, step, start in INPUTS]
    before = predict.features(i, j, predict._nearest_time_index(st.session_state.date))
    after = before.copy()
    after[0, :5] += np.asarray(shift, dtype="float32")
    base, new = predict_mlp(predict._model(), np.vstack([before, after]))
    with right:
        table = pd.DataFrame({"depth (m)": D.DEPTHS, "original (°C)": base, "changed (°C)": new,
                              "difference (°C)": new - base})
        k = int(np.argmax(np.abs(new - base)))
        st.metric("Largest change", f"{new[k] - base[k]:+.2f} °C", f"at {D.DEPTHS[k]} m",
                  delta_color="off", delta_arrow="off")
        st.altair_chart(charts.profile({"original": base, "changed": new}, height=360), width="stretch")
        with st.expander("Values"):
            st.dataframe(table.round(2), hide_index=True, height=250)
    st.caption("This shows how the model responds to its inputs. It is not a physical simulation, "
               "and combinations the ocean never produces give unreliable answers.")
