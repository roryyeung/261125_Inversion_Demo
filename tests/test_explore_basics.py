"""Smoke and numeric tests for gravinv.explore_basics."""

import re

import numpy as np
import pytest

from explore_helpers import check_explorer
from gravinv import explore_basics as B
from gravinv.problems import make_sphere_problem


@pytest.fixture(scope="module")
def p1():
    return make_sphere_problem(("depth",))


@pytest.fixture(scope="module")
def p2():
    return make_sphere_problem(("depth", "radius"))


# -- explorers build and draw ------------------------------------------------
def test_forward_explorer():
    ex = check_explorer(B.forward_explorer())
    ex.controls["twin"].value = not ex.controls["twin"].value   # toggle the equal-mass twin
    check_explorer(ex)


@pytest.mark.parametrize("factory", ["misfit_1d_explorer", "grid_search_1d_explorer", "newton_1d_explorer"])
def test_1d_explorers(p1, factory):
    check_explorer(getattr(B, factory)(p1))


def test_newton_explorer_has_one_frame_per_iterate(p1):
    ex = check_explorer(B.newton_1d_explorer(p1))
    assert ex.frame.max == len(ex.result["z"]) - 1


def test_posterior_1d_explorer():
    check_explorer(B.posterior_1d_explorer())


def test_misfit_2d_explorer(p2):
    ex = check_explorer(B.misfit_2d_explorer(p2))
    if "show_grid" in ex.controls:
        ex.controls["show_grid"].value = not ex.controls["show_grid"].value
        check_explorer(ex)


# -- pure functions -----------------------------------------------------------
def test_grid_search_1d_finds_the_minimum(p1):
    g = B.grid_search_1d(p1, 2000)
    assert abs(g["z_best"] - p1.m_true[0]) < 10.0
    assert g["n_forward"] == 2000
    coarse = B.grid_search_1d(p1, 5)
    assert coarse["phi_best"] >= g["phi_best"]


def test_phi_derivatives_vanish_at_minimum(p1):
    z_best = B.grid_search_1d(p1, 4000)["z_best"]
    f, d1, d2 = B.phi_derivatives(p1, z_best)
    f_off, d1_off, _ = B.phi_derivatives(p1, z_best + 30.0)
    assert d2 > 0                         # a minimum: curving upwards
    assert abs(d1) < 0.05 * abs(d1_off)
    assert d1_off > 0                     # deeper than the minimum -> uphill


def test_newton_converges_from_250m(p1):
    z_best = B.grid_search_1d(p1, 4000)["z_best"]
    r = B.newton_raphson_1d(p1, 250.0)
    assert abs(r["z"][-1] - z_best) < 2.0
    assert len(r["z"]) <= 11
    assert r["n_forward"] == 3 * len(r["z"])


def test_newton_runs_away_from_500m(p1):
    r = B.newton_raphson_1d(p1, 500.0)
    assert np.all(np.diff(r["z"]) > 0)    # every step goes deeper
    assert r["z"][-1] > 2000.0


def test_posterior_1d_normalised_and_widens_with_noise():
    z = np.linspace(150.0, 600.0, 1500)
    dz = z[1] - z[0]
    sds = []
    for noise in (0.01, 0.04):
        p = make_sphere_problem(("depth",), noise=noise)
        post = B.posterior_1d(p, z)
        assert abs(post.sum() * dz - 1.0) < 1e-6
        mean = np.sum(z * post) * dz
        sds.append(np.sqrt(np.sum((z - mean) ** 2 * post) * dz))
    assert sds[1] > 2.0 * sds[0]          # sd ∝ noise for a near-linear problem (expect ~4x)


def test_grid_search_2d(p2):
    g = B.grid_search_2d(p2, 40)
    assert g["n_forward"] == 40**2
    assert g["models"].shape == (1600, 2)
    assert np.all(np.abs(g["best"] - p2.m_true) < [40.0, 20.0])


def test_grid_search_cost_table_scales_as_n_to_the_d(p1, monkeypatch):
    shown = []
    monkeypatch.setattr(B, "display", lambda obj: shown.append(obj))
    B.grid_search_cost_table(p1, n_per_axis=10, dims=(1, 2, 3, 6))
    text = shown[-1].data
    runs = [float(m) for m in re.findall(r"^\| \d+ \| ([0-9.e+]+) \|", text, flags=re.M)]
    assert runs == [10.0, 100.0, 1000.0, 1e6]
