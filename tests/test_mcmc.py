"""Tests for gravinv.mcmc, checked against the exact linear-Gaussian posterior."""

import numpy as np

from gravinv.mcmc import autocorrelation, effective_sample_size, metropolis_hastings
from gravinv.problems import make_sphere_problem


def test_chain_matches_analytic_posterior(linear):
    p, post_mean, post_cov = linear
    sd = np.sqrt(np.diag(post_cov))
    res = metropolis_hastings(p, m0=post_mean, n_steps=30000, step_size=2.38 / np.sqrt(3) * sd.mean(), seed=1)
    s = res.posterior_samples
    assert 0.1 < res.acceptance_rate < 0.9
    np.testing.assert_allclose(s.mean(axis=0), post_mean, atol=0.15 * sd.max())
    np.testing.assert_allclose(s.std(axis=0), sd, rtol=0.15)


def test_result_shapes_and_bookkeeping(linear):
    p, _, _ = linear
    res = metropolis_hastings(p, n_steps=500, step_size=0.2, burn_in=100)
    assert res.samples.shape == (501, 3)
    assert res.proposals.shape == (500, 3)
    assert res.accepted.shape == (500,)
    assert len(res.posterior_samples) == 401
    assert res.n_forward == 500 + 1
    # a rejected step repeats the previous sample
    rejected = np.where(~res.accepted)[0]
    if len(rejected):
        i = rejected[0]
        np.testing.assert_array_equal(res.samples[i + 1], res.samples[i])


def test_global_proposal_runs(linear):
    p, post_mean, post_cov = linear
    res = metropolis_hastings(p, n_steps=2000, proposal="global", seed=2)
    assert 0.0 < res.acceptance_rate < 1.0
    assert np.all(np.isfinite(res.log_post))


def test_step_size_controls_acceptance():
    p = make_sphere_problem()
    small = metropolis_hastings(p, m0=p.m_true, n_steps=2000, step_size=0.5)
    big = metropolis_hastings(p, m0=p.m_true, n_steps=2000, step_size=50.0)
    assert small.acceptance_rate > big.acceptance_rate


def test_chain_never_leaves_bounds_or_surface():
    p = make_sphere_problem()
    res = metropolis_hastings(p, n_steps=3000, step_size=30.0)
    assert all(p.in_bounds(m) for m in res.samples)


def test_autocorrelation_and_ess():
    rng = np.random.default_rng(0)
    iid = rng.normal(size=5000)
    rho = autocorrelation(iid)
    assert rho[0] == 1.0
    ess_iid = effective_sample_size(iid)
    assert 0.7 * len(iid) < ess_iid <= len(iid)
    # strongly correlated AR(1) chain -> much smaller ESS
    ar = np.zeros(5000)
    for t in range(1, 5000):
        ar[t] = 0.95 * ar[t - 1] + rng.normal()
    assert effective_sample_size(ar) < 0.1 * len(ar)
