"""The names of the scoring protocols, and the fingerprint of the truth table they score against.

Kept free of torch so that tests and scripts can read a protocol name without loading the model.
`eval_argo` re-exports everything here.

A record scored under one protocol is never compared with a record scored under another.
"""
from __future__ import annotations

import hashlib
import os

#: Which comparisons the scorer declines to make, and what axis the truth is on. Stamped into
#: every artifact beside the score.
SCORING_PROTOCOL = "seafloor_masked_v2"
#: v1 of the mask, against the pressure-as-depth table (argo_daily_period_pres_as_depth_v1.parquet).
SEAFLOOR_MASKED_V1 = "seafloor_masked_v1"
UNMASKED_PROTOCOL = "unmasked_v1"
#: How the Argo truth table's levels were placed.
TRUTH_AXIS = "depth_m_unesco1983"
LEGACY_TRUTH_AXIS = "pressure_dbar_read_as_metres"

WINTER_HOLDOUT_PROTOCOL = "winter_holdout_v1"
WINTER_TEST_START = "2024-12-01"
WINTER_TEST_END = "2025-02-28"
WINTER_BUNDLE_START = "2024-11-20"
WINTER_BUNDLE_END = "2025-03-10"

PROTOCOL_HISTORY = {
    UNMASKED_PROTOCOL: {"mask": "none", "truth_axis": LEGACY_TRUTH_AXIS,
                        "argo_table": "argo_daily_period_pres_as_depth_v1.parquet"},
    SEAFLOOR_MASKED_V1: {"mask": "below-seafloor comparisons declined and counted",
                         "truth_axis": LEGACY_TRUTH_AXIS,
                         "argo_table": "argo_daily_period_pres_as_depth_v1.parquet"},
    SCORING_PROTOCOL: {"mask": "below-seafloor comparisons declined and counted",
                       "truth_axis": TRUTH_AXIS,
                       "argo_table": "argo_daily_period.parquet (depth axis)"},
    WINTER_HOLDOUT_PROTOCOL: {"mask": "below-seafloor comparisons declined and counted",
                              "truth_axis": TRUTH_AXIS,
                              "period": f"{WINTER_TEST_START}..{WINTER_TEST_END} (held out; never trained)",
                              "argo_table": "argo_winter2425.parquet",
                              "note": ("A DIFFERENT period from the primary model, on a separate "
                                       "evaluation-only bundle. Never compared with a "
                                       "seafloor_masked_v2 headline number.")},
}


def argo_table_provenance(path) -> dict:
    """The identity of the truth table a score was made against.

    A protocol NAME says which rules were applied; this says which FILE they were applied to, so
    two records that share a name but not a table cannot be read as the same measurement.
    """
    import pandas as pd  # local: keep the module import free of anything heavy
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    keys = pd.read_parquet(path, columns=["lat", "lon", "date"])
    return {"file": os.path.basename(path), "sha256": h.hexdigest(), "rows": int(len(keys)),
            "profiles": int(keys.drop_duplicates().shape[0]), "truth_axis": TRUTH_AXIS}
