"""Tests for gravinv.problems."""

import itertools

import numpy as np
import pytest

from gravinv.problems import make_basin_problem, make_sphere_problem, SPHERE_TRUE

ALL_UNKNOWNS = [c for r in range(1, 5) for c in itertools.combinations(("x0", "depth", "radius", "drho"), r)]


def fd_jacobian(p, m, h=1e-3):
    return np.column_stack([(p.forward(m + h * e) - p.forward(m - h * e)) / (2 * h) for e in np.eye(len(m))])


@pytest.mark.parametrize("unknowns", ALL_UNKNOWNS, ids=lambda u: "+".join(u))
def test_sphere_jacobian_consistent_for_every_unknown_subset(unknowns):
    p = make_sphere_problem(unknowns)
    m = p.m_true * 1.07 + 3.0
    J = p.jacobian(m)
    assert J.shape == (p.n_data, len(unknowns))
    np.testing.assert_allclose(J, fd_jacobian(p, m), rtol=1e-5, atol=1e-8 * np.abs(J).max())


def test_sphere_fixed_parameters_held_at_truth():
    p = make_sphere_problem(("depth",))
    np.testing.assert_allclose(p.m_true, [SPHERE_TRUE["depth"]])
    p_full = make_sphere_problem(("x0", "depth", "radius", "drho"))
    np.testing.assert_allclose(p.d_true, p_full.d_true)


def test_misfit_at_truth_is_about_n():
    for p in (make_sphere_problem(), make_basin_problem()):
        n = p.n_data
        assert abs(p.phi_d(p.m_true) - n) < 4 * np.sqrt(2 * n)


def test_underground_constraint_rejects_sphere_poking_out():
    p = make_sphere_problem(("depth", "radius"))
    assert np.isfinite(p.log_prior(np.array([300.0, 150.0])))
    assert p.log_prior(np.array([140.0, 150.0])) == -np.inf     # top of sphere above ground
    assert p.log_posterior(np.array([140.0, 150.0])) == -np.inf


def test_bounds_and_clip():
    p = make_sphere_problem()
    outside = p.upper + 10.0
    assert not p.in_bounds(outside)
    assert p.log_prior(outside) == -np.inf
    np.testing.assert_array_equal(p.clip(outside), p.upper)
    assert np.isfinite(p.log_prior(outside, enforce_bounds=False))


def test_forward_counter():
    p = make_sphere_problem()
    p.reset_counters()
    p.forward(p.m_true)
    p.phi_d(p.m_true)
    p.log_posterior(p.m_true)
    assert p.n_forward == 3
    p.reset_counters()
    assert p.n_forward == 0


def test_seed_reproducibility():
    a, b, c = make_sphere_problem(seed=5), make_sphere_problem(seed=5), make_sphere_problem(seed=6)
    np.testing.assert_array_equal(a.d_obs, b.d_obs)
    assert not np.allclose(a.d_obs, c.d_obs)


def test_noise_level_controls_data_scatter():
    p = make_sphere_problem(noise=0.05, n_stations=401)
    resid = p.d_obs - p.d_true
    assert 0.8 * 0.05 < resid.std() < 1.2 * 0.05


def test_basin_assumed_drho_changes_forward_but_not_data():
    right = make_basin_problem()
    wrong = make_basin_problem(assumed_drho=-300.0)
    np.testing.assert_allclose(right.d_true, wrong.d_true)
    np.testing.assert_allclose(right.d_obs, wrong.d_obs)
    assert not np.allclose(right.forward(right.m_true), wrong.forward(wrong.m_true))
    # lighter assumed contrast -> weaker predicted anomaly
    assert np.abs(wrong.forward(wrong.m_true)).max() < np.abs(right.forward(right.m_true)).max()


def test_basin_prior_is_valid_and_correlated():
    p = make_basin_problem()
    assert np.all(np.linalg.eigvalsh(p.prior_cov) > 0)
    c = p.prior_cov
    assert c[0, 1] / c[0, 0] > c[0, 5] / c[0, 0] > 0      # correlation decays with distance


def test_grad_log_posterior_matches_finite_difference(linear):
    p, _, _ = linear
    m = np.array([0.3, -0.2, 0.5])
    g = p.grad_log_posterior(m)
    h = 1e-5
    g_fd = np.array([(p.log_posterior(m + h * e) - p.log_posterior(m - h * e)) / (2 * h) for e in np.eye(3)])
    np.testing.assert_allclose(g, g_fd, rtol=1e-5)
    lp, g2 = p.log_posterior_and_grad(m)
    np.testing.assert_allclose(g2, g)
    np.testing.assert_allclose(lp, p.log_posterior(m))
