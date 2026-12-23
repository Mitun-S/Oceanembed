"""Build the daily satellite bundle.

Writes to a separate namespace
data/processed/daily_sat/v001/ -- never data/processed/daily/, which is canonical GLORYS input and
is not ours to overwrite.

    target config.LAT   5.0000  5.2500  5.5000 ...
    sst    0.05  deg    5.0250  5.0750  ...      offset 0.025
    ssh    0.125 deg    5.0625  5.1875  ...      offset 0.0625
    sss    0.125 deg    5.0625  5.1875  ...      offset 0.0625
    cur    0.25  deg    5.1250  5.3750  ...      offset 0.125  <- HALF A CELL, ~14 km

oceanembed.data.download_wind_daily.regrid_to_config is the better operator (area-preserving block
mean) but it REFUSES a grid that does not nest, and none of these do: SST's 0.05 deg is offset half
a native cell from any nesting arrangement, and SSS/SSH lost their lower half-cell to the request
box (lat_min=5.0 clipped the 4.9375 row). Re-downloading 1,164 files with a wider box to satisfy it
is not a good use of the remaining time.

So: BILINEAR interpolation onto config.LAT/LON, via xarray -- the SAME operator
oceanembed.data.preprocess._process_one already applies to GLORYS. That matters for the satellite-
vs-GLORYS comparison: both legs then reach the frozen grid through the same transform, so a
difference between them is a difference in the DATA, not in how it was resampled.

Missing days are dropped, never filled
A day enters the bundle only if every satellite channel exists for it. Everything else is recorded
in `missing_days`. There is no imputation anywhere in this file.
"""
from __future__ import annotations

import glob
import json
import os
import subprocess

import numpy as np
import xarray as xr

from oceanembed import config as base
from oceanembed.tscast import config

SAT_DIR = os.path.join(base.DATA_RAW, "satellite_nrt")
CUR_DIR = os.path.join(base.DATA_RAW, "currents_nrt")
WIND_NPZ = os.path.join(base.DATA_PROCESSED, "wind_daily.npz")
GLORYS_DIR = os.path.join(base.DATA_PROCESSED, "daily")
OUT_DIR = os.path.join(base.DATA_PROCESSED, "daily_sat", "v001")

# (channel, directory, filename prefix, netcdf variable)
SAT_SOURCES = [
    ("sst", SAT_DIR, "sst", "analysed_sst"),
    ("sss", SAT_DIR, "sss", "sos"),
    ("ssh", SAT_DIR, "ssh", "adt"),
    ("u", CUR_DIR, "cur", "uo"),
    ("v", CUR_DIR, "cur", "vo"),
]

# Physical gates. A value outside these means a unit error or a fill value read as data, and the
# build must stop rather than write it. SST bounds are the ones verify_daily_bundle.py already
# justifies for this basin (Somali upwelling at the cold end, the Persian Gulf at the warm end).
RANGES = {
    "sst": (11.0, 38.0),      # degC, AFTER the Kelvin conversion
    "sss": (25.0, 42.0),      # practical salinity; BoB river plumes run genuinely fresh
    "ssh": (-2.0, 2.0),       # m
    "u": (-3.0, 3.0),         # m/s
    "v": (-3.0, 3.0),
}

PROVENANCE_CHANNELS = {
    "sst": dict(product="METOFFICE-GLO-SST-L4-NRT-OBS-SST-V2", provider="UKMO",
                data_class="SATELLITE_DERIVED", native_resolution="0.05 deg",
                native_units="kelvin", processed_units="degC",
                processing="K->degC, bilinear to 0.25 deg, GLORYS land mask",
                note="OSTIA L4 analysis: AVHRR, VIIRS, AMSR2, SEVIRI."),
    "sss": dict(product="cmems_obs-mob_glo_phy-sss_nrt_multi_P1D", provider="CNR",
                data_class="SATELLITE + INSITU_BLEND", native_resolution="0.125 deg",
                native_units="0.001 (CF string; values are practical salinity)",
                processed_units="psu",
                processing="bilinear to 0.25 deg, GLORYS land mask",
                note="SMOS multi-dimensionally interpolated WITH IN-SITU salinity "
                     "(Buongiorno Nardelli 2016). NOT a pure satellite retrieval -- must not be "
                     "described as one.",
                measured_limitation=(
                    "On 5 days against the GLORYS bundle this product floors at 30.78 psu where GLORYS "
                    "reaches 9.72, so it does not resolve the Bay of Bengal freshwater plume. That "
                    "limit is not what costs accuracy: over 3 seeds the satellite-minus-GLORYS RMSE "
                    "is +0.0341 in the Arabian Sea and -0.0194 in the Bay of Bengal. The cause of "
                    "the Arabian Sea penalty is not known.")),
    "ssh": dict(product="cmems_obs-sl_glo_phy-ssh_nrt_allsat-l4-duacs-0.125deg_P1D",
                provider="CLS/CNES", data_class="SATELLITE_DERIVED",
                native_resolution="0.125 deg", native_units="m", processed_units="m",
                processing="bilinear to 0.25 deg, GLORYS land mask",
                note="DUACS multi-mission altimetry. `adt` vs GLORYS `zos` may carry a constant "
                     "offset; deliberately NOT corrected."),
    "u": dict(product="cmems_obs-mob_glo_phy-cur_nrt_0.25deg_P1D-m", provider="CLS/CNES",
              data_class="SATELLITE_DERIVED", native_resolution="0.25 deg (offset half a cell)",
              native_units="m s-1", processed_units="m s-1",
              processing="bilinear half-cell shift to 0.25 deg, GLORYS land mask",
              note="COPERNICUS-GLOBCURRENT total surface current = geostrophic + Ekman. Stands in "
                   "for PO.DAAC OSCAR_L4_OC_FINAL_V2.0 (which needs an Earthdata login): "
                   "same quantity, resolution and cadence."),
    "v": None,   # filled from "u" at build time; same file, same product
    "wu": dict(product="cmems_obs-wind_glo_phy_nrt_l4_0.125deg_PT1H", provider="CMEMS",
               data_class="SATELLITE_DERIVED", native_resolution="0.125 deg",
               native_units="m s-1", processed_units="m s-1",
               processing="hourly -> daily mean, block-averaged 0.125->0.25 deg BY COORDINATE",
               note="Reused unchanged from the GLORYS bundle: it was always an observational "
                    "product, never reanalysis."),
    "wv": None,  # filled from "wu"
}


def _commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def _regrid(da: xr.DataArray) -> np.ndarray:
    """Bilinear onto the frozen grid. Sorted first: interp on a descending axis returns NaN."""
    latn = "latitude" if "latitude" in da.coords else "lat"
    lonn = "longitude" if "longitude" in da.coords else "lon"
    da = da.sortby(latn).sortby(lonn)
    out = da.interp({latn: base.LAT, lonn: base.LON}, method="linear")
    return np.asarray(out.values, dtype="float32")


def _read_channel(directory: str, prefix: str, var: str, day: str) -> np.ndarray | None:
    """One (100, 240) field for one day, or None if the file is absent."""
    path = os.path.join(directory, f"{prefix}_{day}.nc")
    if not os.path.exists(path):
        return None
    with xr.open_dataset(path) as ds:
        if var not in ds:
            raise ValueError(f"{path}: expected variable {var!r}, found {list(ds.data_vars)}")
        da = ds[var]
        for squeeze in ("time", "depth"):
            if squeeze in da.dims:
                da = da.isel({squeeze: 0})
        field = _regrid(da)
    if field.shape != (len(base.LAT), len(base.LON)):
        raise ValueError(f"{path}: regridded to {field.shape}, expected "
                         f"{(len(base.LAT), len(base.LON))}")
    return field


#: How many samples may sit on a channel's exact extreme before it is reported as a clamp.
#: A continuous field lands on any one float32 essentially never -- measured on the shipped
#: bundle, sst/ssh/u/v each hit their own extreme EXACTLY ONCE in ~4.4 million samples, while
#: satellite SSS hit exactly 40.0000 fifty-three times. Two is already remarkable; five is a cap.
CLAMP_REPEAT_LIMIT = 5


def clamped_at(field: np.ndarray) -> dict:
    """Report a value the instrument could not go past, as distinct from one it measured."""
    finite = field[np.isfinite(field)]
    if finite.size == 0:
        return {}
    out = {}
    for edge, value in (("max", finite.max()), ("min", finite.min())):
        n = int((finite == value).sum())
        if n >= CLAMP_REPEAT_LIMIT:
            out[edge] = {"value": round(float(value), 6), "n_samples": n,
                         "fraction": round(n / finite.size, 8)}
    return out


def _check_range(name: str, field: np.ndarray, day: str) -> dict:
    """Refuse a physically impossible field, and REPORT a clamped one.

    Returns the clamp record for this day so the caller can accumulate it into the bundle's
    provenance. An empty dict means nothing sat repeatedly on an extreme.
    """
    lo, hi = RANGES[name]
    finite = field[np.isfinite(field)]
    if finite.size == 0:
        raise ValueError(f"{name} {day}: every value is NaN after regridding")
    mn, mx = float(finite.min()), float(finite.max())
    if mn < lo or mx > hi:
        raise ValueError(
            f"{name} {day}: range [{mn:.3f}, {mx:.3f}] falls outside the physical gate "
            f"[{lo}, {hi}]. This is a unit error or a fill value read as data -- refusing to "
            f"write it into the bundle.")
    clamp = clamped_at(field)
    if clamp:
        for edge, c in clamp.items():
            print(f"  [clamp] {name} {day}: {c['n_samples']} samples sit exactly on the "
                  f"{edge} ({c['value']}). Inside the [{lo}, {hi}] gate, so not refused -- but a "
                  f"repeated exact extreme is a product ceiling, not a measurement.", flush=True)
    return clamp


def _static_valid_mask(g) -> np.ndarray:
    """The GLORYS bundle's valid_mask, passed through unchanged.

    It is (lat, lon, depth) -- a STATIC per-cell-per-depth mask with NO time axis, exactly like
    land_mask. This was written as `vm[gi] if vm.ndim > 2 else vm`, inferring "has a time axis"
    from a dimension COUNT. Three dimensions here are (100, 240, 15), so that guess indexed the
    LATITUDE axis with day numbers and died with `index 100 is out of bounds for axis 0 with size
    100` -- 100 being the number of latitudes, on day 100 of 214.

    Assert the shape rather than infer meaning from ndim. A mask that silently gained a time axis
    would otherwise be sliced wrong and still produce an array of plausible shape.
    """
    vm = np.asarray(g["valid_mask"])
    want = (len(base.LAT), len(base.LON), config.N_DEPTHS)
    if vm.shape != want:
        raise ValueError(
            f"valid_mask is {vm.shape}, expected {want} = (lat, lon, depth). If the GLORYS bundle "
            f"has started writing a time axis, this needs a deliberate decision about which days "
            f"to carry -- not a reshape.")
    return vm


def available_days() -> list[str]:
    """YYYYMMDD strings for which EVERY satellite channel exists. No partial days."""
    per_source = []
    for _, directory, prefix, _ in SAT_SOURCES:
        found = {os.path.basename(p).split("_")[-1][:8]
                 for p in glob.glob(os.path.join(directory, f"{prefix}_*.nc"))}
        per_source.append(found)
    return sorted(set.intersection(*per_source)) if per_source else []


def build_year(year: int, days: list[str], out_dir: str = OUT_DIR) -> str | None:
    """Write one year of the satellite bundle. Targets come from the GLORYS bundle unchanged."""
    days = [d for d in days if d.startswith(str(year))]
    if not days:
        return None

    gpath = os.path.join(GLORYS_DIR, f"{year}.npz")
    if not os.path.exists(gpath):
        raise SystemExit(f"the GLORYS bundle {gpath} is required for the TARGET (temp, salinity, "
                         f"land_mask) and is absent. Build it first with daily_pipeline.py.")
    g = np.load(gpath, allow_pickle=True)
    g_days = {str(t).replace("-", "")[:8]: i for i, t in enumerate(g["times"])}
    g_channels = list(g["channels"])
    wind = np.load(WIND_NPZ)
    w_days = {str(d): i for i, d in enumerate(wind["dates"])}

    # A day needs a satellite record AND a GLORYS target AND wind. Anything else is dropped.
    keep = [d for d in days if d in g_days and d in w_days]
    dropped = sorted(set(days) - set(keep))

    land = np.asarray(g["land_mask"], dtype=bool)
    n = len(keep)
    surface = np.full((n, len(base.LAT), len(base.LON), len(config.CHANNELS)), np.nan, "float32")

    clamps: dict = {}

    for k, day in enumerate(keep):
        for name, directory, prefix, var in SAT_SOURCES:
            field = _read_channel(directory, prefix, var, day)
            if field is None:
                raise RuntimeError(f"{name} {day} vanished between listing and reading")
            if name == "sst":
                # OSTIA is Kelvin. Convert BEFORE the range gate so the gate is meaningful.
                field = field - 273.15
            field[land] = np.nan          # GLORYS land mask: satellite SST contains inland water
            day_clamp = _check_range(name, field, day)
            if day_clamp:
                clamps.setdefault(name, {}).setdefault(day, day_clamp)
            surface[k, :, :, config.CHANNELS.index(name)] = field

        wi = w_days[day]
        for wname, arr in (("wu", wind["wu"]), ("wv", wind["wv"])):
            f = np.asarray(arr[wi], dtype="float32").copy()
            f[land] = np.nan
            surface[k, :, :, config.CHANNELS.index(wname)] = f
        if (k + 1) % 25 == 0:
            print(f"[sat-bundle] {year} {k + 1}/{n}", flush=True)

    gi = [g_days[d] for d in keep]
    payload = dict(
        times=np.array([f"{d[:4]}-{d[4:6]}-{d[6:]}" for d in keep], dtype="datetime64[D]"),
        surface=surface,
        temp=np.asarray(g["temp"])[gi],
        land_mask=land,
        valid_mask=_static_valid_mask(g),
        channels=np.array(config.CHANNELS),
        units=np.array(config.CHANNEL_UNITS),
        missing_days=np.array(dropped),
    )
    if "salinity" in g:
        payload["salinity"] = np.asarray(g["salinity"])[gi]

    chans = {}
    for name in config.CHANNELS:
        meta = PROVENANCE_CHANNELS[name]
        if meta is None:                       # v mirrors u; wv mirrors wu
            meta = dict(PROVENANCE_CHANNELS["u" if name == "v" else "wu"])
        chans[name] = meta
    # A clamped value is inside every physical gate and is still not a measurement, so it travels
    # with the bundle rather than being discovered later by someone plotting a histogram.
    _clamp_summary = {
        ch: {"n_days": len(days),
             "n_samples": sum(e[edge]["n_samples"] for e in days.values() for edge in e),
             "value": sorted({e[edge]["value"] for e in days.values() for edge in e}),
             "note": "samples pinned on a product ceiling: inside the physical gate, but a value "
                     "the instrument could not go past rather than one it measured"}
        for ch, days in clamps.items()}
    if _clamp_summary:
        print(f"[sat-bundle] clamped channels: "
              f"{ {c: v['n_samples'] for c, v in _clamp_summary.items()} }", flush=True)

    payload["provenance"] = json.dumps({
        "bundle": "satellite daily 0.25 deg, v001",
        "clamped_values": _clamp_summary or "none detected",
        "input_source": "satellite",
        "why": "The model is meant to run on surface SATELLITE observations. The GLORYS "
               "bundle in data/processed/daily/ supplies 5 of 7 surface channels from reanalysis; "
               "this one does not.",
        "target_source": "GLORYS12V1 daily (cmems_mod_glo_phy_my_0.083deg_P1D-m)",
        "target_note": "temp, salinity, land_mask and valid_mask are the training "
                       "target and are copied from the GLORYS bundle UNCHANGED. Satellite is the "
                       "INPUT; GLORYS is the TARGET. They are not the same thing.",
        "regrid": "bilinear (xarray .interp) onto config.LAT x config.LON -- the same operator "
                  "oceanembed.data.preprocess._process_one applies to GLORYS, so both legs of the "
                  "satellite-vs-GLORYS comparison reach the frozen grid through one transform",
        "regrid_limitation": "bilinear samples the 4 nearest native cells; on the 0.05 deg SST "
                             "that does not average a full 5x5 neighbourhood. The effect is "
                             "expected to be small and has not been measured.",
        "edge_policy": "The first row (lat 5.0) and first column (lon 45.0) are NaN in every "
                       "satellite channel. Each native grid starts inboard of our domain edge "
                       "(sst 45.025, ssh/sss 45.0625, currents 45.125) because the CMEMS request "
                       "box was cut at exactly 45.0/5.0, so bilinear has nothing outside to "
                       "interpolate from. NaN is deliberate: extrapolating an unobserved "
                       "coastline would invent data. Cost is ~1.4% of cells.",
        "land_mask_source": "GLORYS bundle -- satellite SST contains inland water (a Tibetan lake "
                            "at 3.81 degC sits inside our lat/lon box)",
        "missing_data_policy": "a day is included only if EVERY satellite channel exists for it, "
                               "plus a GLORYS target and wind. Others are listed in missing_days. "
                               "No imputation anywhere.",
        "currents_note": "currents come from CMEMS COPERNICUS-GLOBCURRENT rather than the "
                             "PO.DAAC OSCAR_L4_OC_FINAL_V2.0 (no NASA Earthdata login). Same "
                             "quantity (geostrophic + Ekman), same 0.25 deg daily grid.",
        "channels": chans,
        "n_days": n,
        "dropped_days": dropped,
        "code_commit": _commit(),
    }, indent=1)

    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{year}.npz")
    np.savez_compressed(out, **payload)
    print(f"[sat-bundle] wrote {out}: {n} days, {len(dropped)} dropped, "
          f"{len(g_channels)} target channels available")
    return out


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--years", nargs="+", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None,
                    help="build only the first N available days (smoke test)")
    a = ap.parse_args()

    days = available_days()
    if not days:
        raise SystemExit("no day has all five satellite channels yet; is the currents download "
                         "still running?")
    if a.limit:
        days = days[:a.limit]
    years = a.years or sorted({int(d[:4]) for d in days})
    print(f"[sat-bundle] {len(days)} complete satellite days, years {years}")
    for y in years:
        build_year(y, days, a.out_dir)


if __name__ == "__main__":
    main()
