"""Every score, read from artifacts/metrics.json."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app import charts, theme
from app import data as D

NAMES = {"mlp": "model", "lightgbm": "LightGBM", "glorys": "GLORYS", "climatology": "climatology"}


def _table(models: dict) -> pd.DataFrame:
    return pd.DataFrame([{
        "": NAMES[k], "RMSE (°C)": models[k]["rmse"], "MAE (°C)": models[k]["mae"],
        "Bias (°C)": models[k]["bias"], "Correlation": models[k]["corr"],
        "Skill": 100 * (models[k]["skill_vs_clim"] or 0),
    } for k in NAMES if k in models])


FORMAT = {"RMSE (°C)": st.column_config.NumberColumn(format="%.3f"),
          "MAE (°C)": st.column_config.NumberColumn(format="%.3f"),
          "Bias (°C)": st.column_config.NumberColumn(format="%+.3f"),
          "Correlation": st.column_config.NumberColumn(format="%.3f"),
          "Skill": st.column_config.NumberColumn(format="%.1f%%")}


def _metric_tab(section: dict, prefix: str) -> None:
    models = section["models"]
    st.dataframe(_table(models), hide_index=True, column_config=FORMAT)
    lo, hi = models["mlp"]["skill_ci95"]
    st.caption(f"Skill is the share of climatology's RMSE removed. 95% interval for the model: "
               f"{lo:.0%} to {hi:.0%}, resampling 5° boxes. Correlation is averaged over depths.")
    shown = [k for k in NAMES if k in models]
    c = st.columns(3, gap="large")
    for col, (key, title) in zip(c, (("rmse_by_depth", "RMSE (°C)"), ("bias_by_depth", "Bias (°C)"),
                                     ("corr_by_depth", "Correlation"))):
        col.altair_chart(charts.by_depth({NAMES[k]: models[k][key] for k in shown}, title),
                         width="stretch", key=f"{prefix}_{key}")


def _bars(groups: dict, field: str):
    df = pd.DataFrame([{field: k.replace("_", " ").title(), "series": s, "RMSE (°C)": v[key]}
                       for k, v in groups.items()
                       for s, key in (("model", "rmse"), ("climatology", "climatology_rmse"))])
    return alt.Chart(df).mark_bar().encode(
        x=alt.X(f"{field}:N", sort=None, title=field, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("series:N", sort=["model", "climatology"]),
        y="RMSE (°C):Q", tooltip=[field, "series", alt.Tooltip("RMSE (°C):Q", format=".3f")],
        color=alt.Color("series:N", title=None, scale=alt.Scale(
            domain=["model", "climatology"], range=[theme.SERIES["model"],
                                                    theme.SERIES["climatology"]])),
    ).properties(height=320)


def _coverage(m: dict) -> None:
    st.markdown("How often the truth falls inside the model's error bar. A perfect error bar would "
                "hold 68% within 1σ and 95% within 2σ.")
    cov = {k: m[k]["models"]["mlp"]["coverage"] for k in ("holdout", "argo")}
    c = st.columns(4)
    for i, (key, label) in enumerate((("holdout", "GLORYS"), ("argo", "Argo"))):
        for s in (1, 2):
            c[2 * i + s - 1].metric(f"{label}, within {s}σ",
                                    f"{cov[key][f'within_{s}_sigma']['overall']:.0%}")
    st.altair_chart(charts.by_depth(
        {"GLORYS": cov["holdout"]["within_2_sigma"]["by_depth"],
         "Argo": cov["argo"]["within_2_sigma"]["by_depth"]}, "share within 2σ", 360),
        width="stretch")


def _daily() -> None:
    d = D.saved("daily_model_results.json")
    st.markdown(d["summary"])
    st.dataframe(pd.DataFrame(d["runs"]), hide_index=True)
    for note in d["notes"]:
        st.markdown(f"- {note}")


def render() -> None:
    st.title("Validation")
    m = D.saved("metrics.json")
    tabs = st.tabs(["GLORYS 2022", "Argo floats 2022", "By basin and month", "Error bars",
                    "Daily model (earlier results)"])
    with tabs[0]:
        h = m["holdout"]
        st.markdown(f"{h['n_profiles']:,} profiles: {h['n_columns']:,} ocean columns on "
                    f"{h['n_dates']} days of 2022, which training never read.")
        _metric_tab(h, "gl")
    with tabs[1]:
        a = m["argo"]
        st.markdown(f"{a['n_profiles']:,} float profiles within {a['max_days']} days of a model day. "
                    "The GLORYS row is the reanalysis itself, so it marks about the best this "
                    "training data allows. GLORYS assimilates Argo, so this test is not fully "
                    "independent.")
        _metric_tab(a, "ar")
        st.caption(f"Only {a['n_by_depth'][0]} floats sampled the surface itself, so ignore 0 m "
                   "here.")
    with tabs[2]:
        c = st.columns([1, 2], gap="large")
        c[0].altair_chart(_bars(m["holdout"]["by_basin"], "Basin"), width="stretch")
        c[1].altair_chart(_bars(m["holdout"]["by_month"], "Month"), width="stretch")
        st.caption("Against GLORYS, 2022.")
    with tabs[3]:
        _coverage(m)
    with tabs[4]:
        _daily()
