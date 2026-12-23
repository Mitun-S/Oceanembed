"""Prepare the 3-D scene and mount it as a two-way Streamlit component.

The volume has 360,000 values. Each is sent as one byte (0 = no water, 1 to 255 = the value range)
and coloured in the browser, which keeps the payload under 1 MB. That rounds temperature to about
0.1 degC, for display only.
"""
from __future__ import annotations

import base64
import os

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from app import data as D

_component = components.declare_component(
    "oceanembed_scene", path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend"))

RAMPS = {
    "thermal": [(0.00, (3, 35, 51)), (0.25, (32, 76, 128)), (0.50, (110, 96, 148)),
                (0.75, (200, 116, 106)), (0.90, (243, 168, 74)), (1.00, (232, 250, 91))],
    "magma": [(0.00, (0, 0, 4)), (0.25, (81, 18, 124)), (0.50, (183, 55, 121)),
              (0.75, (252, 137, 97)), (1.00, (252, 253, 191))],
}


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype="uint8").tobytes()).decode("ascii")


def _lut(stops) -> str:
    t = np.linspace(0, 1, 256)
    x, rgb = [s[0] for s in stops], np.array([s[1] for s in stops], dtype="float64")
    return _b64(np.stack([np.interp(t, x, rgb[:, c]) for c in range(3)], axis=1))


def quantise(a: np.ndarray) -> tuple[str, float, float]:
    """Float array to base64 bytes, with 0 reserved for "no water". Returns (data, min, max)."""
    a = np.asarray(a, dtype="float64")
    ok = np.isfinite(a)
    out = np.zeros(a.shape, dtype="uint8")
    if not ok.any():
        return _b64(out), 0.0, 1.0
    lo, hi = float(a[ok].min()), float(a[ok].max())
    out[ok] = 1 + np.round((a[ok] - lo) / ((hi - lo) or 1.0) * 254)
    return _b64(out), lo, hi


@st.cache_data(show_spinner="Preparing the 3-D view ...", max_entries=4)
def payload(date: str) -> dict:
    f = D.field(date)
    fields = {}
    for name, key, ramp in (("temperature", "temperature", "thermal"),
                            ("error bar", "sigma", "magma")):
        data, lo, hi = quantise(np.moveaxis(f[key], 2, 0))      # depth first, one slice per level
        fields[name] = {"data": data, "vmin": lo, "vmax": hi, "ramp": ramp}
    d26, d26_lo, d26_hi = quantise(D.heat(date)["d26"])
    floats = D.floats()
    near = floats[floats.date == date].drop_duplicates(["lat", "lon"])
    return {"nx": len(D.LON), "ny": len(D.LAT), "nz": len(D.DEPTHS), "depths": D.DEPTHS,
            "lon0": float(D.LON[0]), "lon1": float(D.LON[-1]),
            "lat0": float(D.LAT[0]), "lat1": float(D.LAT[-1]),
            "date": f["date"], "fields": fields, "land": _b64(f["land_mask"]),
            "d26": {"data": d26, "vmin": d26_lo, "vmax": d26_hi},
            "luts": {k: _lut(v) for k, v in RAMPS.items()},
            "floats": near[["lat", "lon"]].to_numpy().tolist()}


def show(data: dict, *, key: str, height: int, exaggeration: float, field: str, floats: bool,
         rotate: bool) -> dict | None:
    """Draw the scene. Returns {"lat", "lon"} for the last clicked point, or None."""
    return _component(payload=data, exaggeration=float(exaggeration), field=field,
                      showFloats=floats, autorotate=rotate, height=height, key=key, default=None)
