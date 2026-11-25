"""Smoke and numeric tests for gravinv.explore_mcmc."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from explore_helpers import check_explorer
from gravinv import explore_mcmc as M
from gravinv import plotting
from gravinv.mcmc import metropolis_hastings
from gravinv.problems import make_sphere_problem

REF_MEAN = np.array([57.8, 297.1, 148.8])
REF_SD = np.array([4.4, 8.0, 2.1])


@pytest.fixture(scope="module")
def sphere():
    return make_sphere_problem()


def test_mcmc_explorer_builds_and_draws(sphere):
    ex = check_explorer(M.mcmc_explorer(sphere, n_steps=500))
    assert ex.frame.max == len(ex.result.schedule) - 1
    assert ex.result.schedule[0] == 0 and ex.result.schedule[-1] == 500
    assert np.all(np.diff(ex.result.schedule) > 0)


def test_mcmc_explorer_global_proposal(sphere):
    check_explorer(M.mcmc_explorer(sphere, n_steps=500, proposal="global"))


def test_draw_chain_mid_step(sphere):
    r = metropolis_hastings(sphere, m0=sphere.prior_mean, n_steps=600, step_size=3.0)
    i, j = plotting.sphere_view_indices(sphere)
    M.draw_chain(sphere, r, 250, i, j)
    plt.close("all")


def test_step_size_comparison(sphere):
    M.step_size_comparison(sphere, n_steps=1500, max_lag=100)
    plt.close("all")


def test_reference_posterior_cached_and_correct(sphere):
    s = M.reference_posterior(sphere)
    assert M.reference_posterior(sphere) is s
    assert s.shape == (25000 - 5000 + 1, 3)
    np.testing.assert_allclose(s.mean(axis=0), REF_MEAN, atol=0.5 * REF_SD.max())
    np.testing.assert_allclose(s.std(axis=0), REF_SD, rtol=0.25)
    assert np.all(np.abs(s.mean(axis=0) - sphere.m_true) < 4 * REF_SD)


def test_summarise_prints_table(sphere, capsys):
    s = M.reference_posterior(sphere)
    M.summarise(sphere, s)
    out = capsys.readouterr().out
    for name in sphere.param_names:
        assert name in out
    assert "correlation between depth and radius" in out


def test_acceptance_falls_as_step_size_grows(sphere):
    rates = [metropolis_hastings(sphere, m0=sphere.prior_mean, n_steps=2000, step_size=s, seed=0).acceptance_rate
             for s in (0.5, 3.0, 30.0)]
    assert rates[0] > rates[1] > rates[2]


def test_frame_schedule():
    sched = M._frame_schedule(3000)
    assert sched[0] == 0 and sched[-1] == 3000
    assert np.all(np.diff(sched) > 0)
    assert M._frame_schedule(100)[-1] == 100
