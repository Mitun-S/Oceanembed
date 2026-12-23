"""Extract SUBSURFACE salinity and currents from the GLORYS files we ALREADY have.

OUTPUT: data/processed/subsurface.npz
    times      datetime64[D]        (T,)
    salinity   float32              (T, 100, 240, 15)   PSS-78
    u, v       float32              (T, 100, 240, 15)   m s-1
    valid_mask bool                 (100, 240, 15)      True = real water (same convention as baseline)

Grid, depths and conventions are IMPORTED from the baseline config so they cannot drift.

Run:  python -m oceanembed.data.extract_subsurface
"""
from __future__ import annotations
import glob as _glob
import os
import numpy as np
import xarray as xr

from oceanembed import config                        # baseline config: IMPORTED, never modified
from oceanembed.data.preprocess import _find_coord   # baseline helper: IMPORTED, never modified

OUT = os.path.join(config.DATA_PROCESSED, "subsurface.npz")

BOUNDS = {"salinity": (0.0, 42.0), "u": (-5.0, 5.0), "v": (-5.0, 5.0)}


def _one_file(path: str):
    """Regrid one GLORYS file's subsurface so/uo/vo onto the frozen grid and depth levels."""
    with xr.open_dataset(path) as ds:
        latn = _find_coord(ds, "latitude", "lat", "nav_lat")
        lonn = _find_coord(ds, "longitude", "lon", "nav_lon")
        depthn = _find_coord(ds, "depth", "deptht", "lev")
        timen = _find_coord(ds, "time", "time_counter")

        ds = ds.sortby(latn).sortby(lonn).sortby(depthn)
        ds = ds.interp({latn: config.LAT, lonn: config.LON}, method="linear")

        # Deep extrapolation would invent water below the sea floor, exactly the bug the baseline
        # hit at 500 m. Refuse instead, same as preprocess.run().
        d_max = float(ds[depthn].max())
        too_deep = [d for d in config.DEPTHS if d > d_max]
        if too_deep:
            raise ValueError(
                f"{os.path.basename(path)} only reaches {d_max:.1f} m but config.DEPTHS asks for "
                f"{too_deep}. Refusing to extrapolate below the sea floor."
            )

        out = {}
        for var, name in [("so", "salinity"), ("uo", "u"), ("vo", "v")]:
            a = ds[var].interp({depthn: config.DEPTHS}, method="linear",
                               kwargs={"fill_value": "extrapolate"})
            out[name] = a.transpose(timen, latn, lonn, depthn).values.astype("float32")
        times = np.asarray(ds[timen].values).astype("datetime64[D]")
    return times, out


def run(raw_glob: str | None = None, out_path: str = OUT) -> str:
    raw_glob = raw_glob or os.path.join(config.DATA_RAW, "glorys_*.nc")
    files = sorted(_glob.glob(raw_glob))
    if not files:
        raise FileNotFoundError(f"no GLORYS files matched {raw_glob}")
    print(f"[subsurface] {len(files)} GLORYS file(s)")

    all_t, acc = [], {k: [] for k in ["salinity", "u", "v"]}
    for i, f in enumerate(files, 1):
        t, o = _one_file(f)
        all_t.append(t)
        for k in acc:
            acc[k].append(o[k])
        if i % 12 == 0 or i == len(files):
            print(f"[subsurface]   {i}/{len(files)} done")

    times = np.concatenate(all_t)
    order = np.argsort(times)
    times = times[order]
    fields = {k: np.concatenate(v, axis=0)[order] for k, v in acc.items()}

    for k, (lo, hi) in BOUNDS.items():
        f = fields[k][np.isfinite(fields[k])]
        if f.size and (f.min() < lo or f.max() > hi):
            raise ValueError(f"{k} out of physical range [{lo},{hi}]: {f.min():.2f}..{f.max():.2f}")

    valid_mask = ~np.isnan(fields["salinity"]).any(axis=0)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez_compressed(out_path, times=times, valid_mask=valid_mask,
                        source=np.array("real-glorys-subsurface"), **fields)

    print(f"[subsurface] wrote {out_path}: T={len(times)}, "
          f"grid={config.N_LAT}x{config.N_LON}x{config.N_DEPTHS}")
    for k in ["salinity", "u", "v"]:
        a = fields[k][np.isfinite(fields[k])]
        print(f"    {k:9s} {a.min():7.2f} .. {a.max():7.2f}   mean {a.mean():7.2f}")
    print(f"    cells with water at {config.DEPTHS[-1]} m: {int(valid_mask[..., -1].sum())}")
    return out_path


if __name__ == "__main__":
    run()
