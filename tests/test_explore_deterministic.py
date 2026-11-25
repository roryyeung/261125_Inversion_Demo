"""Smoke and numeric tests for gravinv.explore_deterministic."""

import numpy as np
import pytest

from explore_helpers import check_explorer
from gravinv import explore_deterministic as D
from gravinv.problems import make_basin_problem, make_sphere_problem

GD, GN = D.GD, D.GN


@pytest.fixture(scope="module")
def sphere():
    return make_sphere_problem()


@pytest.fixture(scope="module")
def basin():
    return make_basin_problem()


def near_n(phi, n, k=4):
    return abs(phi - n) < k * np.sqrt(2 * n)


# -- explorers build and draw ------------------------------------------------
def test_descent_explorer(sphere):
    ex = check_explorer(D.descent_explorer(sphere))
    assert ex.frame.max == max(len(r.models) for r in ex.result.values()) - 1
    ex.controls["line_search"].value = False
    check_explorer(ex)


def test_sensitivity_explorer(sphere):
    check_explorer(D.sensitivity_explorer(sphere))


def test_basin_forward_explorer():
    check_explorer(D.basin_forward_explorer())


def test_regularisation_explorer(basin):
    check_explorer(D.regularisation_explorer(basin))


def test_density_explorer():
    check_explorer(D.density_explorer())


# -- numeric behaviour ------------------------------------------------------
def test_gauss_newton_beats_steepest_descent(sphere):
    r = D.run_both(sphere, [-300.0, 600.0, 260.0])
    gn, gd = r[GN], r[GD]
    assert len(gn.models) - 1 <= 10
    assert near_n(gn.phi_d[-1], sphere.n_data)
    assert gd.n_forward > 5 * gn.n_forward


def test_raw_newton_overshoots_but_recovers(sphere):
    r = D.run_both(sphere, [-800.0, 500.0, 250.0], line_search=False)
    gn = r[GN]
    assert gn.phi_d.max() > 2.0 * gn.phi_d[0]      # wild intermediate step
    assert near_n(gn.phi_d[-1], sphere.n_data)


def test_basin_shape_is_physical():
    x = np.linspace(-2000, 2000, 201)
    h = D.basin_shape(x, max_depth=800.0)
    assert np.all(h > 0)
    assert 700.0 < h.max() < 900.0
    assert h[x > 900].max() < 100.0                 # beyond the fault: shallow basement


def test_invert_basin_alpha_trade_off(basin):
    phid = [D.invert_basin(basin, a).phi_d[-1] for a in (1e-5, 1.5e-3, 1e-1)]
    assert phid[0] <= phid[1] <= phid[2]
    assert 0.7 * basin.n_data < phid[1] < 1.3 * basin.n_data


def test_l_curve_for_monotone_and_cached(basin):
    phid, phim = D.l_curve_for(basin, "smooth")
    assert len(phid) == len(D.LCURVE_ALPHAS)
    assert np.all(np.diff(phid) >= -1e-3 * phid[:-1])    # alpha increases along the array
    assert np.all(np.diff(phim) <= 1e-3 * phim[:-1] + 1e-12)
    assert phim[0] > 100 * phim[-1]
    again = D.l_curve_for(basin, "smooth")
    assert again[0] is phid                              # second call comes from the cache


def test_wrong_density_contrast_biases_depth():
    true_max = make_basin_problem().m_true.max()
    heavy = D.invert_basin(make_basin_problem(assumed_drho=-600.0), 1e-4).m.max()
    light = D.invert_basin(make_basin_problem(assumed_drho=-300.0), 1e-4).m.max()
    assert heavy < true_max < light
