"""Load Argo profiles and lay them out one row per profile.

Levels a float did not sample stay NaN. Nothing is filled in or extrapolated.
"""
from __future__ import annotations


import numpy as np
import pandas as pd

from oceanembed import config
from oceanembed.utils import io

def load_argo(path_noext: str | None = None) -> pd.DataFrame:
    """Load artifacts/argo_test.{parquet|csv}. Raises with a regeneration hint if absent."""
    path_noext = path_noext or config.art("argo_test")
    try:
        df = io.load_table(path_noext)
    except Exception as exc:
        raise SystemExit(
            f"Could not load {path_noext}.(parquet|csv): {exc}\n"
            "Regenerate with:  python -m oceanembed.data.download_argo   (~5 min, no credentials)"
        ) from exc

    required = {"lat", "lon", "date", "depth_idx", "temp"}
    missing = required - set(df.columns)
    assert not missing, f"argo_test is missing columns {sorted(missing)}"
    return df


def pivot_profiles(argo_df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Long Argo rows -> one row per (lat, lon, date) and a (N, 11) temperature array.

    Cells a float never sampled stay NaN. Nothing is filled in.
    """
    df = argo_df.copy()
    df["depth_idx"] = df["depth_idx"].astype(int)
    assert df["depth_idx"].between(0, config.N_DEPTHS - 1).all(), (
        f"depth_idx must be 0..{config.N_DEPTHS - 1}"
    )

    wide = (df.pivot_table(index=["lat", "lon", "date"], columns="depth_idx",
                           values="temp", aggfunc="mean")
              .reindex(columns=range(config.N_DEPTHS)))
    keys = wide.reset_index()[["lat", "lon", "date"]]
    return keys, wide.to_numpy(dtype="float32")
