"""Tests for gravinv.variational, checked against the exact linear-Gaussian posterior.

Optional tuning parameters are passed through ``call_with_supported`` so the
tests survive changes to the solvers' default settings.
"""

import numpy as np

from conftest import call_with_supported
from gravinv.variational import gaussian_vi, svgd


def test_full_rank_vi_matches_analytic_posterior(linear):
    p, post_mean, post_cov = linear
    sd = np.sqrt(np.diag(post_cov))
    res = call_with_supported(gaussian_vi, p, full_rank=True, seed=0)
    assert res.full_rank
    np.testing.assert_allclose(res.mean, post_mean, atol=0.2 * sd.max())
    np.testing.assert_allclose(np.sqrt(np.diag(res.cov)), sd, rtol=0.25)


def test_mean_field_vi_underestimates_marginals(linear):
    """Mean-field Gaussian VI recovers 1/sqrt(diag(precision)) <= true marginal sd."""
    p, post_mean, post_cov = linear
    sd = np.sqrt(np.diag(post_cov))
    mf_target = 1.0 / np.sqrt(np.diag(np.linalg.inv(post_cov)))
    assert np.all(mf_target <= sd + 1e-12)
    res = call_with_supported(gaussian_vi, p, full_rank=False, seed=0)
    assert not res.full_rank
    mf_sd = np.sqrt(np.diag(res.cov))
    np.testing.assert_allclose(res.mean, post_mean, atol=0.2 * sd.max())
    np.testing.assert_allclose(mf_sd, mf_target, rtol=0.25)
    assert np.all(mf_sd <= 1.1 * sd)
    off_diag = res.cov - np.diag(np.diag(res.cov))
    np.testing.assert_allclose(off_diag, 0.0, atol=1e-12)


def test_vi_history_and_sampling(linear):
    p, _, _ = linear
    res = call_with_supported(gaussian_vi, p, full_rank=True, n_iter=200, seed=0)
    assert len(res.elbo) == 200
    assert res.mean_history.shape[1:] == (3,)
    assert res.cov_history.shape[1:] == (3, 3)
    assert len(res.record_iters) == len(res.mean_history)
    s = res.sample(500, seed=1)
    assert s.shape == (500, 3)
    assert res.n_forward > 0


def test_elbo_increases(linear):
    p, _, _ = linear
    res = call_with_supported(gaussian_vi, p, full_rank=True, seed=0)
    assert res.elbo[-100:].mean() > res.elbo[:20].mean()


def test_svgd_particles_match_posterior(linear):
    p, post_mean, post_cov = linear
    sd = np.sqrt(np.diag(post_cov))
    res = call_with_supported(svgd, p, n_particles=60, seed=0)
    assert res.particles.shape == (60, 3)
    np.testing.assert_allclose(res.mean, post_mean, atol=0.3 * sd.max())
    np.testing.assert_allclose(np.sqrt(np.diag(res.cov)), sd, rtol=0.35)
    assert res.history.shape[1:] == (60, 3)


# -- the real problems -------------------------------------------------------
import pytest

from gravinv.deterministic import gauss_newton, linearised_covariance
from gravinv.problems import make_basin_problem, make_sphere_problem


@pytest.fixture(scope="module")
def sphere_targets():
    """Laplace sd (what full-rank VI should find) and 1/sqrt(diag H) (what mean-field should find)."""
    p = make_sphere_problem()
    m_map = gauss_newton(p, p.prior_mean, alpha=1.0, R=p.prior_prec, m_ref=p.prior_mean, max_iter=50).m
    C = linearised_covariance(p, m_map)
    return p, m_map, np.sqrt(np.diag(C)), 1.0 / np.sqrt(np.diag(np.linalg.inv(C)))


def test_sd_property(linear):
    p, _, _ = linear
    res = call_with_supported(gaussian_vi, p, full_rank=True, n_iter=200, seed=0)
    np.testing.assert_allclose(res.sd, np.sqrt(np.diag(res.cov)))


def test_sphere_full_rank_matches_laplace(sphere_targets):
    p, m_map, fr_sd, _ = sphere_targets
    res = gaussian_vi(p, full_rank=True, seed=0)
    np.testing.assert_allclose(res.sd, fr_sd, rtol=0.2)
    assert np.all(np.abs(res.mean - m_map) < fr_sd)


def test_sphere_mean_field_matches_diagonal_precision(sphere_targets):
    p, m_map, fr_sd, mf_sd = sphere_targets
    res = gaussian_vi(p, full_rank=False, seed=0)
    np.testing.assert_allclose(res.sd, mf_sd, rtol=0.2)
    depth = p.param_names.index("depth")
    assert res.sd[depth] < 0.5 * fr_sd[depth]       # mean-field badly underestimates the depth sd


def test_basin_full_rank_does_not_diverge():
    p = make_basin_problem()
    res = gaussian_vi(p, full_rank=True, seed=0)
    assert np.all(np.isfinite(res.mean)) and np.all(np.isfinite(res.cov))
    assert np.sqrt(np.mean((res.mean - p.m_true) ** 2)) < 60.0
    assert 20.0 < res.sd.mean() < 200.0
