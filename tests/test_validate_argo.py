"""Tests for independent Argo validation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from oceanembed import config
from oceanembed.validation import validate_argo as va

D = config.N_DEPTHS
RNG = np.random.default_rng(config.SEED)


def make_argo(n_profiles=40, missing_surface=True) -> pd.DataFrame:
    """Long-format Argo rows matching DATA_CONTRACT: [lat, lon, date, depth_idx, temp]."""
    rows = []
    for p in range(n_profiles):
        lat = float(config.LAT[RNG.integers(5, config.N_LAT - 5)])
        lon = float(config.LON[RNG.integers(5, config.N_LON - 5)])
        date = "2022-06-15" if p % 2 == 0 else "2022-07-15"
        for k in range(D):
            # Mirror the real data: floats rarely sample at exactly 0 m.
            if missing_surface and k == 0 and p % 10 != 0:
                continue
            rows.append({"lat": lat, "lon": lon, "date": date, "depth_idx": k,
                         "temp": float(np.linspace(29.0, 12.2, D)[k] + RNG.normal(0, 0.3))})
    return pd.DataFrame(rows)


# --- arithmetic --------------------------------------------------------------


def test_unsampled_cells_are_excluded_not_imputed():
    """A depth a float never sampled must not silently become a zero-error match."""
    argo = make_argo(n_profiles=20)
    keys, y_true = va.pivot_profiles(argo)
    assert np.isnan(y_true[:, 0]).sum() > 0, "unsampled surface cells must stay NaN"
    assert len(keys) == len(y_true)


def test_pivot_gives_one_row_per_profile():
    argo = make_argo(n_profiles=25, missing_surface=False)
    keys, y_true = va.pivot_profiles(argo)
    assert y_true.shape == (len(keys), D)
    assert len(keys) == len(argo[["lat", "lon", "date"]].drop_duplicates())


def test_pivot_rejects_an_out_of_range_depth_index():
    bad = make_argo(n_profiles=5)
    bad.loc[0, "depth_idx"] = D + 3
    with pytest.raises(AssertionError):
        va.pivot_profiles(bad)


def test_load_argo_rejects_a_table_missing_contract_columns(tmp_path, monkeypatch):
    bad = tmp_path / "argo_test.csv"
    pd.DataFrame({"lat": [10.0], "lon": [80.0]}).to_csv(bad, index=False)
    monkeypatch.setattr(va.io, "load_table", lambda _p: pd.read_csv(bad))
    with pytest.raises(AssertionError, match="missing columns"):
        va.load_argo(str(tmp_path / "argo_test"))
