"""Colours, chart theme and the small amount of CSS the app needs."""
from __future__ import annotations

import altair as alt
import streamlit as st

DEEP, EDGE = "#0D1526", "#1E2C47"
INK, INK_DIM = "#E6EDF7", "#8B9BB4"
CYAN, VIOLET, AMBER, MINT, CORAL = "#22D3EE", "#A78BFA", "#FB923C", "#34D399", "#F87171"

#: Land and uncovered sea get flat colours that appear in no data scale.
LAND, NO_DATA = "#26334A", "#0A1220"
DIVERGING = ["#2166AC", "#F7F7F7", "#B2182B"]

#: Fixed colour per series, used on every chart.
SERIES = {"model": CYAN, "changed": CYAN, "original": INK_DIM, "LightGBM": VIOLET, "GLORYS": MINT,
          "climatology": AMBER, "Argo": CORAL}

CSS = """
<style>
.block-container { padding-top: 3.6rem; padding-bottom: 3rem;
  padding-left: 3rem; padding-right: 3rem; }
[data-testid="stAppDeployButton"] { display: none; }
[data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }
</style>
"""


def _altair_config() -> dict:
    return {"config": {
        "background": "transparent",
        "font": "Inter, 'Segoe UI', sans-serif",
        "view": {"stroke": "transparent"},
        "axis": {"domainColor": EDGE, "gridColor": EDGE, "gridOpacity": 0.5, "tickColor": EDGE,
                 "labelColor": INK_DIM, "titleColor": INK_DIM, "titleFontWeight": 500},
        "legend": {"labelColor": INK_DIM, "titleColor": INK_DIM},
    }}


def apply() -> None:
    st.html(CSS)
    alt.theme.register("oceanembed", enable=True)(lambda: alt.theme.ThemeConfig(_altair_config()))
    alt.data_transformers.disable_max_rows()
