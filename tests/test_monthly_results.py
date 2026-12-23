"""The saved scores must describe the shipped model, on a split that keeps the test year out."""
import numpy as np
import pytest

from oceanembed import config
from oceanembed.inference import predict
from oceanembed.utils import io


@pytest.fixture(scope="module")
def metrics():
    return io.load_json(config.art("metrics.json"))


@pytest.fixture(scope="module")
def training():
    return io.load_json(config.art("training.json"))


def test_the_test_year_is_never_used_for_fitting_or_selection(training):
    used = set(training["selection"]["fit_years"] + training["selection"]["validation_years"]
               + training["refit"]["years"])
    assert not used & set(config.TEST_YEARS)
    assert not set(training["selection"]["fit_years"]) & set(training["selection"]["validation_years"])


def test_the_served_model_won_on_the_validation_year(training):
    s = training["selection"]
    mlp = np.mean(list(s["mlp_rmse_by_seed"].values()))
    assert training["served"] == ("mlp" if mlp < s["lightgbm_rmse"] else "lightgbm")


@pytest.mark.parametrize("section", ["holdout", "argo"])
def test_the_model_beats_climatology_on_both_tests(metrics, section):
    m = metrics[section]["models"]
    assert m["mlp"]["rmse"] < m["climatology"]["rmse"]
    lo, hi = m["mlp"]["skill_ci95"]
    assert 0 < lo < m["mlp"]["skill_vs_clim"] < hi < 1


def test_skill_is_the_share_of_climatology_rmse_removed(metrics):
    m = metrics["holdout"]["models"]
    assert m["mlp"]["skill_vs_clim"] == pytest.approx(
        1 - m["mlp"]["rmse"] / m["climatology"]["rmse"], abs=2e-3)


def test_a_point_and_the_grid_give_the_same_profile():
    day = str(predict.available_dates()[-1])
    grid = predict.reconstruct_grid(day)
    i, j = np.argwhere(grid["valid_mask"][..., -1])[1234]
    point = predict.reconstruct(float(config.LAT[i]), float(config.LON[j]), day)
    np.testing.assert_allclose(point["profile_mean"], grid["temp"][i, j], atol=1e-4)


def test_nothing_is_reported_on_land_or_the_shelf():
    grid = predict.reconstruct_grid(str(predict.available_dates()[-1]))
    assert np.isnan(grid["temp"][~grid["valid_mask"]]).all()
