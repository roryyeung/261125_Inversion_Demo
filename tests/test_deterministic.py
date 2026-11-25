"""Tests for gravinv.deterministic."""

import numpy as np

from gravinv.deterministic import (finite_difference_jacobian, gauss_newton, gradient_descent,
                                   l_curve, linearised_covariance, roughness_matrix)
from gravinv.problems import make_basin_problem, make_sphere_problem


def test_gauss_newton_exact_map_in_one_step_for_linear_problem(linear):
    p, post_mean, post_cov = linear
    res = gauss_newton(p, np.array([2.0, -2.0, 1.0]), alpha=1.0, R=p.prior_prec, m_ref=p.prior_mean)
    np.testing.assert_allclose(res.models[1], post_mean, rtol=1e-8, atol=1e-10)
    assert res.converged
    np.testing.assert_allclose(linearised_covariance(p, res.m), post_cov, rtol=1e-8)


def test_gauss_newton_converges_on_sphere():
    p = make_sphere_problem()
    res = gauss_newton(p, [-200.0, 500.0, 250.0])
    sd = np.sqrt(np.diag(linearised_covariance(p, res.m)))
    assert res.converged
    assert np.all(np.abs(res.m - p.m_true) < 4 * sd)
    assert abs(res.phi_d[-1] - p.n_data) < 4 * np.sqrt(2 * p.n_data)
    assert res.n_forward > 0


def test_gauss_newton_line_search_never_increases_objective():
    p = make_sphere_problem()
    res = gauss_newton(p, [-300.0, 700.0, 300.0], line_search=True)
    assert np.all(np.diff(res.phi_d) <= 1e-9 * res.phi_d[:-1])


def test_gradient_descent_with_line_search_is_monotone():
    p = make_sphere_problem()
    res = gradient_descent(p, [-300.0, 700.0, 300.0], max_iter=200, line_search=True)
    assert res.method == "gradient-descent"
    assert np.all(np.diff(res.phi_d) <= 1e-9 * res.phi_d[:-1])
    assert res.phi_d[-1] < 0.05 * res.phi_d[0]


def test_gradient_descent_is_slower_than_gauss_newton():
    p = make_sphere_problem()
    gd = gradient_descent(p, [-300.0, 700.0, 300.0], max_iter=500)
    gn = gauss_newton(p, [-300.0, 700.0, 300.0])
    assert len(gn.models) < len(gd.models)


def test_finite_difference_jacobian_matches_analytic_and_counts_runs():
    p = make_sphere_problem()
    m = p.m_true * 1.05
    J_fd, runs = finite_difference_jacobian(p, m)
    assert runs == p.n_params + 1
    J = p.jacobian(m)
    np.testing.assert_allclose(J_fd, J, rtol=1e-4, atol=1e-6 * np.abs(J).max())


def test_roughness_matrix():
    R = roughness_matrix(5)
    np.testing.assert_allclose(R @ np.ones(5), 0.0, atol=1e-12)      # constant model is not rough
    np.testing.assert_allclose(roughness_matrix(4, "damping"), np.eye(4))


def test_l_curve_trade_off():
    p = make_basin_problem()
    alphas = np.logspace(-6, -1, 6)
    phid, phim, models = l_curve(p, alphas, p.prior_mean, R=roughness_matrix(p.n_params))
    assert models.shape == (len(alphas), p.n_params)
    assert np.all(np.diff(phid) >= -1e-6 * phid[:-1])    # more smoothing -> worse fit
    assert np.all(np.diff(phim) <= 1e-6 * phim[:-1])     # more smoothing -> smoother model
