"""OceanEmbed — single source of truth for frozen constants and paths."""
from __future__ import annotations
import os
import numpy as np

REGION = dict(lat_min=5.0, lat_max=30.0, lon_min=45.0, lon_max=105.0, step=0.25)

LAT = np.arange(REGION["lat_min"], REGION["lat_max"], REGION["step"]).astype("float32")   # 100
LON = np.arange(REGION["lon_min"], REGION["lon_max"], REGION["step"]).astype("float32")   # 240

DEPTHS = [0, 5, 10, 20, 30, 50, 75, 100, 125, 150, 200, 300, 500, 700, 1000]  # meters, 15 levels

FEATURES = [
    "sst", "sss", "ssh", "u", "v",
    "sin_lat", "cos_lat", "sin_lon", "cos_lon", "sin_doy", "cos_doy",
]  # 11 features, THIS order

N_LAT = len(LAT)          # 100
N_LON = len(LON)          # 240
N_DEPTHS = len(DEPTHS)    # 15
N_FEAT = len(FEATURES)    # 11

# ----------------------------------------------------------------------------
# Split (by TIME — never random-split adjacent cells/days)
# ----------------------------------------------------------------------------
TRAIN_YEARS = [2019, 2020, 2021]
TEST_YEARS = [2022]

# ----------------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------------
SEED = 42

# ----------------------------------------------------------------------------
# Paths (relative to repo root)
# ----------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_RAW = os.path.join(ROOT, "data", "raw")
DATA_PROCESSED = os.path.join(ROOT, "data", "processed")
ARTIFACTS = os.path.join(ROOT, "artifacts")

def art(name: str) -> str:
    return os.path.join(ARTIFACTS, name)

# Network settings. Epochs are chosen on the 2021 validation year (train/monthly.py).
MLP = dict(hidden=(128, 128), dropout=0.2, lr=1e-3)


def sanity_check() -> None:
    """Assert the frozen constants are internally consistent. Run at import time in tests."""
    assert N_LAT == 100, f"N_LAT={N_LAT}, expected 100"
    assert N_LON == 240, f"N_LON={N_LON}, expected 240"
    assert N_DEPTHS == 15, f"N_DEPTHS={N_DEPTHS}, expected 15"
    assert N_FEAT == 11, f"N_FEAT={N_FEAT}, expected 11"
    assert FEATURES[:5] == ["sst", "sss", "ssh", "u", "v"], "surface feature order changed"


if __name__ == "__main__":
    sanity_check()
    print(f"OceanEmbed config OK: grid {N_LAT}x{N_LON}, {N_DEPTHS} depths, {N_FEAT} features, seed {SEED}")
