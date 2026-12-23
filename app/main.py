"""OceanEmbed app.

    streamlit run app/main.py
"""
from __future__ import annotations

import os
import sys

import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for path in (ROOT, os.path.join(ROOT, "src")):
    if path not in sys.path:
        sys.path.insert(0, path)

from app import data as D  # noqa: E402
from app import theme  # noqa: E402
from app.views import (cyclone, events, maps, measure, ocean3d, overview, profile,  # noqa: E402
                       section, validation, whatif)

st.set_page_config(page_title="OceanEmbed", page_icon=":material/waves:", layout="wide")
theme.apply()

PAGES = [
    (overview, "Overview", "home"),
    (ocean3d, "3-D ocean", "view_in_ar"),
    (profile, "Profile", "show_chart"),
    (maps, "Depth maps", "map"),
    (section, "Section", "horizontal_rule"),
    (cyclone, "Cyclone heat", "cyclone"),
    (events, "Eddies and fronts", "sync"),
    (measure, "Where to measure", "add_location"),
    (whatif, "What if", "tune"),
    (validation, "Validation", "fact_check"),
]
page = st.navigation(
    [st.Page(v.render, title=t, icon=f":material/{i}:", url_path=v.__name__.rsplit(".", 1)[-1],
             default=v is overview) for v, t, i in PAGES])

with st.sidebar:
    # A widget's own state is dropped when its page stops drawing it, so keep the date separately.
    days = D.dates()
    st.selectbox("Date", days, key="date_widget",
                 index=days.index(st.session_state.get("date", days[4])),
                 on_change=lambda: st.session_state.update(date=st.session_state.date_widget),
                 help="Twelve days of 2022. The model was trained on 2019 to 2021 only.")
    st.session_state["date"] = st.session_state.date_widget
    st.caption("Monthly model on GLORYS12V1 surface fields. North Indian Ocean, 0.25° grid, "
               "water deeper than 1000 m.")

page.run()
