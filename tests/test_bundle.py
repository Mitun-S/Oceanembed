"""The shipped dataset: packing, shape and the year split."""
import numpy as np
import pytest

from oceanembed import config
from oceanembed.data import bundle


@pytest.mark.parametrize("name,value", [("temp", 28.123), ("sss", 34.567), ("ssh", 0.432),
                                        ("u", -0.876)])
def test_packing_keeps_three_decimals(name, value):
    back = bundle.unpack(name, bundle.pack(name, np.array([value], "float32")))
    assert abs(back[0] - value) < 6e-4


@pytest.mark.parametrize("bad", [np.nan, 1e6])
def test_packing_refuses_values_it_cannot_store(bad):
    with pytest.raises(ValueError):
        bundle.pack("temp", np.array([bad]))


def test_the_dataset_covers_one_day_a_month_for_four_years():
    b = bundle.load()
    months = b["dates"].astype("datetime64[M]")
    assert len(np.unique(months)) == 48 and str(months[0]) == "2019-01"
    assert b["temp"].shape == (48, b["cell_id"].size, config.N_DEPTHS)
    assert np.isfinite(b["temp"]).all()


def test_train_and_test_rows_share_no_date():
    train, test = bundle.rows(config.TRAIN_YEARS), bundle.rows(config.TEST_YEARS)
    assert train["X"].shape == (36 * train["n_cells"], config.N_FEAT)
    assert not set(np.unique(train["date"])) & set(np.unique(test["date"]))


def test_the_grid_layout_holds_the_same_numbers_as_the_rows():
    g, r = bundle.as_grids(), bundle.rows([2022])
    i, j = divmod(int(r["cell_id"][5]), config.N_LON)
    t = int(np.flatnonzero(g["times"] == r["date"][5])[0])
    np.testing.assert_array_equal(g["temp"][t, i, j], r["y"][5])
    assert not (g["land_mask"][..., None] & g["valid_mask"]).any()
