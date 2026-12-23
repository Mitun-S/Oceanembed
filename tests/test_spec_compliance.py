from __future__ import annotations


from oceanembed import config

# The target grid, written out so that an edit to config.py cannot move it unnoticed.
SPEC_DEPTHS = [0, 5, 10, 20, 30, 50, 75, 100, 125, 150, 200, 300, 500, 700, 1000]
SPEC_LAT_MIN, SPEC_LAT_MAX = 5.0, 30.0
SPEC_LON_MIN, SPEC_LON_MAX = 45.0, 105.0
SPEC_RESOLUTION = 0.25


# --- region ------------------------------------------------------------------
def test_region():
    r = config.REGION
    assert (r["lat_min"], r["lat_max"]) == (SPEC_LAT_MIN, SPEC_LAT_MAX)
    assert (r["lon_min"], r["lon_max"]) == (SPEC_LON_MIN, SPEC_LON_MAX)


def test_resolution_is_quarter_degree():
    assert config.REGION["step"] == SPEC_RESOLUTION


def test_grid_size_follows_from_the_region():
    """100 x 240 is what 5-30N by 45-105E at 0.25 degrees must produce."""
    assert config.N_LAT == int((SPEC_LAT_MAX - SPEC_LAT_MIN) / SPEC_RESOLUTION) == 100
    assert config.N_LON == int((SPEC_LON_MAX - SPEC_LON_MIN) / SPEC_RESOLUTION) == 240


def test_grid_covers_the_region_without_overshooting():
    assert config.LAT.min() >= SPEC_LAT_MIN and config.LAT.max() < SPEC_LAT_MAX
    assert config.LON.min() >= SPEC_LON_MIN and config.LON.max() < SPEC_LON_MAX


# --- depths ------------------------------------------------------------------
def test_depth_count():
    assert config.N_DEPTHS == len(SPEC_DEPTHS) == 15


def test_depths_are_ascending_and_unique():
    d = list(config.DEPTHS)
    assert d == sorted(d), "DEPTHS must ascend; predict/plot code assumes ordering"
    assert len(set(d)) == len(d), "duplicate depth levels"


def test_max_depth_reaches_1000m():
    assert max(config.DEPTHS) == 1000, "coverage must reach 1000 m"


def test_depths():
    assert list(config.DEPTHS) == SPEC_DEPTHS, (
        f"\n  spec: {SPEC_DEPTHS}"
        f"\n  ours: {list(config.DEPTHS)}"
        f"\n  missing from ours: {sorted(set(SPEC_DEPTHS) - set(config.DEPTHS))}"
        f"\n  extra in ours    : {sorted(set(config.DEPTHS) - set(SPEC_DEPTHS))}"
    )


# --- surface inputs ----------------------------------------------------------
def test_the_five_surface_variables_are_present_and_first():
    assert config.FEATURES[:5] == ["sst", "sss", "ssh", "u", "v"]


def test_feature_count_is_consistent():
    assert config.N_FEAT == len(config.FEATURES)


# --- reproducibility ---------------------------------------------------------
def test_split_is_temporal_not_random():
    """Adjacent cells on adjacent days are near-duplicates; a random split leaks."""
    assert set(config.TRAIN_YEARS).isdisjoint(config.TEST_YEARS)
    assert max(config.TRAIN_YEARS) < min(config.TEST_YEARS), "test must follow train in TIME"


def test_seed_is_fixed():
    assert isinstance(config.SEED, int)
