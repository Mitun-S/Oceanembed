"""The charts more than one page draws."""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app import data as D
from app import theme

HALF = 0.125
#: Cells overlap their right and upper neighbour by this much, which hides anti-aliasing seams.
LAP = 0.06
#: Square-root depth, so the top 200 m, where most of the change is, gets half the chart.
DEPTH_SCALE = alt.Scale(type="sqrt", reverse=True, domain=[0, 1000], nice=False)


def _axes(x: str = "lon", y: str = "lat") -> dict:
    return dict(
        x=alt.X(f"{x}:Q", title="longitude (°E)", scale=alt.Scale(domain=[44.9, 104.9], nice=False)),
        y=alt.Y(f"{y}:Q", title="latitude (°N)", scale=alt.Scale(domain=[4.9, 29.9], nice=False)))


def basin_map(values: np.ndarray, land: np.ndarray, *, units: str, key: str, scheme: str = "turbo",
              diverging: bool = False, height: int = 390, overlay: alt.Chart | None = None):
    """Draw one (100, 240) field. Returns the clicked (lat, lon), or None."""
    la, lo = np.meshgrid(D.LAT, D.LON, indexing="ij")
    v = np.asarray(values, dtype="float64")
    kind = np.where(land, "land", np.where(np.isfinite(v), "water", "shallower than 1000 m"))
    df = pd.DataFrame({"lat": la.ravel(), "lon": lo.ravel(), "value": v.ravel(),
                       "kind": kind.ravel()})
    df["x0"], df["x1"] = df.lon - HALF, df.lon + HALF + LAP
    df["y0"], df["y1"] = df.lat - HALF, df.lat + HALF + LAP
    pos = dict(_axes("x0", "y0"), x2="x1:Q", y2="y1:Q")

    finite = v[np.isfinite(v)]
    if diverging:
        top = float(np.percentile(np.abs(finite), 99)) if finite.size else 1.0
        scale = alt.Scale(range=theme.DIVERGING, domain=[-top, 0, top], clamp=True)
    else:
        lo_, hi_ = np.percentile(finite, [0.5, 99.5]) if finite.size else (0.0, 1.0)
        scale = alt.Scale(scheme=scheme, domain=[float(lo_), float(hi_)], clamp=True)

    pick = alt.selection_point(name="cell", fields=["lat", "lon"], on="click", clear="dblclick")
    ground = alt.Chart(df[df.kind != "water"]).mark_rect().encode(
        color=alt.Color("kind:N", legend=None, scale=alt.Scale(
            domain=["land", "shallower than 1000 m"], range=[theme.LAND, theme.NO_DATA])),
        tooltip=[alt.Tooltip("kind:N", title="")], **pos)
    water = alt.Chart(df[df.kind == "water"]).mark_rect().encode(
        color=alt.Color("value:Q", title=units, scale=scale, legend=alt.Legend(
            orient="bottom", gradientLength=260, titleOrient="left", titleBaseline="middle")),
        stroke=alt.condition(pick, alt.value("white"), alt.value(None), empty=False),
        strokeWidth=alt.condition(pick, alt.value(2), alt.value(0), empty=False),
        tooltip=[alt.Tooltip("lat:Q", format=".2f", title="lat °N"),
                 alt.Tooltip("lon:Q", format=".2f", title="lon °E"),
                 alt.Tooltip("value:Q", format=".2f", title=units)], **pos).add_params(pick)
    layers = [ground, water] + ([overlay] if overlay is not None else [])
    chart = alt.layer(*layers).resolve_scale(color="independent").properties(
        height=height)
    event = st.altair_chart(chart, key=key, on_select="rerun", width="stretch")
    picked = event.selection.get("cell") if event else None
    return (float(picked[0]["lat"]), float(picked[0]["lon"])) if picked else None


def points(df: pd.DataFrame, *, color: str, tooltip: list, size: int = 45) -> alt.Chart:
    """Markers to lay over `basin_map`. `df` needs lat and lon columns."""
    return alt.Chart(df).mark_point(color=color, size=size, strokeWidth=2, opacity=0.95).encode(
        tooltip=tooltip, **_axes())


def profile(series: dict[str, np.ndarray], sigma: np.ndarray | None = None, height: int = 430):
    """Temperature against depth. `sigma` draws a one-sigma band around the "model" series."""
    rows = [{"depth": d, "°C": float(t), "series": name}
            for name, values in series.items() for d, t in zip(D.DEPTHS, values) if np.isfinite(t)]
    y = alt.Y("depth:Q", title="depth (m)", scale=DEPTH_SCALE)
    line = alt.Chart(pd.DataFrame(rows)).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X("°C:Q", title="temperature (°C)", scale=alt.Scale(zero=False)), y=y,
        order="depth:Q", color=_series_color(series),
        tooltip=["series:N", alt.Tooltip("depth:Q", title="depth (m)"),
                 alt.Tooltip("°C:Q", format=".2f")])
    if sigma is None:
        return line.properties(height=height)
    band = pd.DataFrame({"depth": D.DEPTHS, "lo": series["model"] - sigma,
                         "hi": series["model"] + sigma}).dropna()
    area = alt.Chart(band).mark_area(opacity=0.35, color=theme.CYAN, orient="horizontal").encode(
        x=alt.X("lo:Q", title="temperature (°C)", scale=alt.Scale(zero=False)), x2="hi:Q", y=y)
    return (area + line).properties(height=height)


def by_depth(series: dict[str, list], title: str, height: int = 400):
    """One metric against depth, a line per series."""
    rows = [{"depth": d, "value": v, "series": name}
            for name, values in series.items() for d, v in zip(D.DEPTHS, values) if v is not None]
    return alt.Chart(pd.DataFrame(rows)).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X("value:Q", title=title),
        y=alt.Y("depth:Q", title="depth (m)", scale=DEPTH_SCALE),
        order="depth:Q", color=_series_color(series),
        tooltip=["series:N", alt.Tooltip("depth:Q", title="depth (m)"),
                 alt.Tooltip("value:Q", format=".3f", title=title)]).properties(height=height)


def _series_color(series: dict) -> alt.Color:
    return alt.Color("series:N", title=None, legend=alt.Legend(orient="top", columns=2), scale=alt.Scale(
        domain=list(series), range=[theme.SERIES[s] for s in series]))


def where(lat: float, lon: float) -> str:
    return f"{lat:.2f}°N, {lon:.2f}°E"
