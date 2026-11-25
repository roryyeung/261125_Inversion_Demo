"""Tests for gravinv.esmda."""

import numpy as np

from gravinv.esmda import es_mda
from gravinv.problems import make_sphere_problem


def test_matches_analytic_posterior_for_linear_problem(linear):
    p, post_mean, post_cov = linear
    sd = np.sqrt(np.diag(post_cov))
    res = es_mda(p, n_ensemble=3000, n_assimilations=4, seed=0)
    ens = res.final
    np.testing.assert_allclose(ens.mean(axis=0), post_mean, atol=0.15 * sd.max())
    np.testing.assert_allclose(ens.std(axis=0), sd, rtol=0.15)


def test_forward_run_count_and_history(linear):
    p, _, _ = linear
    res = es_mda(p, n_ensemble=50, n_assimilations=3)
    assert res.n_forward == 50 * (3 + 1)
    assert len(res.ensembles) == 4 and len(res.predictions) == 4
    assert res.ensembles[0].shape == (50, 3)
    assert res.predictions[-1].shape == (50, p.n_data)
    np.testing.assert_allclose(np.sum(1.0 / res.alphas), 1.0)


def test_ensemble_spread_shrinks_and_fit_improves():
    p = make_sphere_problem()
    res = es_mda(p, n_ensemble=100, n_assimilations=16, seed=1)
    assert np.all(res.final.std(axis=0) < res.ensembles[0].std(axis=0))
    misfit = [np.mean([p.phi_d(m, d) for m, d in zip(e, dp)]) for e, dp in zip(res.ensembles, res.predictions)]
    assert misfit[-1] < 0.01 * misfit[0]


def test_custom_alphas():
    p = make_sphere_problem()
    res = es_mda(p, n_ensemble=40, alphas=[9.333, 7.0, 4.0, 2.0])
    assert len(res.ensembles) == 5
