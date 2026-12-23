"""What the project does and how well it does it."""
from __future__ import annotations

import streamlit as st

from app import charts
from app import data as D


def render() -> None:
    st.title("OceanEmbed")
    st.markdown("Satellites see the surface of the ocean. This model estimates the **temperature "
                "underneath**, at 15 depths down to 1000 m, from five surface fields: temperature, "
                "salinity, height and the two current components.")
    m = D.saved("metrics.json")
    hold, argo = m["holdout"]["models"], m["argo"]["models"]
    c = st.columns(4)
    c[0].metric("Error against GLORYS, 2022", f"{hold['mlp']['rmse']:.2f} °C",
                f"{hold['mlp']['skill_vs_clim']:.0%} below climatology", delta_color="off", delta_arrow="off",
                help="Root-mean-square error over all depths, on a year the model never saw.")
    c[1].metric("Error against Argo floats", f"{argo['mlp']['rmse']:.2f} °C",
                f"{argo['mlp']['skill_vs_clim']:.0%} below climatology", delta_color="off", delta_arrow="off",
                help=f"{m['argo']['n_profiles']:,} float profiles from 2022.")
    c[2].metric("Correlation with Argo", f"{argo['mlp']['corr']:.2f}",
                help="Computed at each depth, then averaged over depths.")
    c[3].metric("Inside the 2σ error bar", f"{argo['mlp']['coverage']['within_2_sigma']['overall']:.0%}",
                "95% would be ideal", delta_color="off", delta_arrow="off")

    f = D.field(st.session_state.date)
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Reconstructed temperature at 100 m")
        charts.basin_map(f["temperature"][:, :, 7], f["land_mask"], units="°C", key="ov_map", height=400)
    with right:
        st.subheader("Error by depth against Argo")
        st.altair_chart(charts.by_depth({"model": argo["mlp"]["rmse_by_depth"],
                                         "climatology": argo["climatology"]["rmse_by_depth"]},
                                        "RMSE (°C)", 350), width="stretch")
    st.caption("Climatology is the 2019 to 2021 average for the same cell and month. "
               "The Validation page has every score.")
