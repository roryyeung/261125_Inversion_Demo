"""Smoke and numeric tests for gravinv.explore_variational."""

import matplotlib.pyplot as plt
import pytest

from explore_helpers import check_explorer
from gravinv import explore_variational as V
from gravinv.problems import make_sphere_problem


@pytest.fixture(scope="module")
def sphere():
    return make_sphere_problem()


def test_mcmc_reference_cached(sphere):
    a = V.mcmc_reference(sphere)
    assert V.mcmc_reference(sphere) is a
    assert a.shape[1] == 3


def test_vi_explorer_both_families(sphere):
    ex = check_explorer(V.vi_explorer(sphere))
    assert ex.frame.max == len(ex.result.record_iters) - 1
    ex.controls["n_iter"].value = 200
    ex.controls["family"].value = "full-rank"
    ex.run()                                  # Run-button explorer: recompute explicitly
    assert ex.result.full_rank
    check_explorer(ex)


def test_svgd_explorer(sphere):
    ex = check_explorer(V.svgd_explorer(sphere))
    assert ex.frame.max == len(ex.result.record_iters) - 1


def test_compare_gaussian_families(sphere):
    sds = V.compare_gaussian_families(sphere)
    plt.close("all")
    depth = sphere.param_names.index("depth")
    assert set(sds) >= {"mcmc", "mean_field", "full_rank"}
    assert sds["mean_field"][depth] < sds["full_rank"][depth]
    assert abs(sds["full_rank"][depth] - sds["mcmc"][depth]) < 0.3 * sds["mcmc"][depth]
