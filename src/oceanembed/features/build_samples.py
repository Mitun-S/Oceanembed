"""Pack the regridded GLORYS fields into the dataset the monthly model trains on."""
from __future__ import annotations

import numpy as np
import pandas as pd

from oceanembed import config
from oceanembed.data import bundle


def run(processed_path: str, out_path: str = bundle.PATH) -> str:
    """Keep the ocean columns with water at every depth on every date, and write the bundle."""
    with np.load(processed_path, allow_pickle=False) as z:
        g = {k: z[k] for k in z.files}
    source = str(g["source"])
    if source != "real-glorys" and out_path == bundle.PATH:
        raise SystemExit(f"{processed_path} holds {source} data. Refusing to replace the shipped "
                         "dataset with it.")
    dates = g["times"].astype("datetime64[D]")
    complete = np.isfinite(g["temp"]).all(axis=(0, 3)) & ~g["land_mask"]
    for k in bundle.SURFACE:
        complete &= np.isfinite(g[k]).all(axis=0)
    i, j = np.nonzero(complete)
    nt, nc = len(dates), len(i)
    X = np.stack([g[k][:, i, j] for k in bundle.SURFACE], axis=-1).reshape(nt * nc, -1)
    meta = pd.DataFrame({"date": np.repeat(dates, nc),
                         "cell_id": np.tile(i * config.N_LON + j, nt)})
    bundle.write(X, g["temp"][:, i, j].reshape(nt * nc, -1), meta, g["land_mask"], path=out_path,
                 source=source)
    print(f"[build_samples] {nt} dates x {nc} columns -> {out_path}")
    return out_path
