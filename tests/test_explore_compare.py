"""Smoke and numeric tests for gravinv.explore_compare.

Only Gauss-Newton and ES-MDA are run on the basin (the other methods take ~60 s there).
"""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from IPython.display import HTML

from explore_helpers import check_explorer
from gravinv import explore_compare as C
from gravinv.problems import make_basin_problem, make_sphere_problem


@pytest.fixture(scope="module")
def sphere():
    return make_sphere_problem()


@pytest.fixture(scope="module")
def basin():
    return make_basin_problem()


def test_map_estimate_near_truth(sphere):
    res = C.map_estimate(sphere)
    assert res.converged
    assert np.all(np.abs(res.m - sphere.m_true) < [20.0, 30.0, 10.0])


def test_bridge_figure(sphere, monkeypatch):
    shown = []
    monkeypatch.setattr(C, "display", lambda obj: shown.append(obj))
    C.bridge_figure(sphere)
    plt.close("all")
    assert isinstance(shown[-1], HTML) and "Correlation" in shown[-1].data


def test_run_method_caches_and_agrees(sphere):
    for key in C.METHODS:
        r = C.run_method(sphere, key)
        assert C.run_method(sphere, key) is r
        assert r["mean"].shape == (3,) and r["cov"].shape == (3, 3)
        assert r["n_forward"] > 0 and r["time"] >= 0
        assert np.all(np.abs(r["mean"] - sphere.m_true) < 4 * np.sqrt(np.diag(C.run_method(sphere, "mcmc")["cov"])) + 1)
    with pytest.raises(ValueError):
        C.run_method(sphere, "not-a-method")


def test_cost_table_is_html(sphere):
    t = C.cost_table(sphere, ["gauss-newton", "mcmc", "es-mda"])
    assert isinstance(t, HTML)
    assert "MCMC" in t.data and "forward runs" in t.data


def test_compare_sphere_explorer(sphere):
    ex = check_explorer(C.compare_sphere(sphere))
    assert set(ex.result) <= set(C.METHODS)


def test_basin_uncertainty_explorer_and_cheap_methods(basin, monkeypatch):
    monkeypatch.setattr(C, "display", lambda obj: None)
    ex = check_explorer(C.basin_uncertainty_explorer(basin))       # default method: Gauss-Newton
    ex.controls["method"].value = "es-mda"
    check_explorer(ex)
    C.basin_sd_comparison(basin, keys=["gauss-newton", "es-mda"])
    plt.close("all")
    for key in ("gauss-newton", "es-mda"):
        r = C.run_method(basin, key)
        assert np.sqrt(np.mean((r["mean"] - basin.m_true) ** 2)) < 80.0
    html = C._basin_cost(basin, ["gauss-newton", "es-mda"])
    assert isinstance(html, HTML) and "RMS error" in html.data
