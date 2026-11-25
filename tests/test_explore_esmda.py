"""Smoke and numeric tests for gravinv.explore_esmda."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from explore_helpers import check_explorer
from gravinv import explore_esmda as E
from gravinv.esmda import es_mda
from gravinv.problems import make_sphere_problem


@pytest.fixture(scope="module")
def sphere():
    return make_sphere_problem()


@pytest.mark.parametrize("wide", [True, False])
def test_esmda_explorer_builds_and_draws(sphere, wide):
    ex = E.esmda_explorer(sphere, n_ensemble=50, n_assimilations=4)
    ex.controls["wide_view"].value = wide
    check_explorer(ex)
    assert ex.frame.max + 1 == 4 + 1          # prior + one frame per update


def test_frame_count_tracks_assimilations(sphere):
    ex = E.esmda_explorer(sphere, n_ensemble=30, n_assimilations=8)
    assert ex.frame.max + 1 == 8 + 1


def test_draw_esmda_frame_without_widgets(sphere):
    r = es_mda(sphere, n_ensemble=40, n_assimilations=3)
    ref = E.mcmc_reference(sphere)
    for frame in (0, 2, 3):
        for wide in (True, False):
            E.draw_esmda_frame(sphere, r, frame, ref, wide_view=wide)
            plt.close("all")
    E.draw_esmda_frame(sphere, r, 1, None)      # works without a reference
    plt.close("all")


def test_assimilation_study_tiny(sphere):
    E.assimilation_study(sphere, ensemble_sizes=(20,), assimilations=(1, 4), n_seeds=1)
    plt.close("all")
    assert sphere.n_forward == 0


def test_mcmc_reference_cached_and_counter_clean(sphere):
    sphere.reset_counters()
    a = E.mcmc_reference(sphere)
    assert sphere.n_forward == 0
    assert E.mcmc_reference(sphere) is a
    assert a.shape[1] == 3
    assert abs(a[:, 1].std() - 8.0) < 2.5


def test_more_assimilations_shrink_spread_to_mcmc(sphere):
    depth = sphere.param_names.index("depth")
    sd = {n_a: es_mda(sphere, n_ensemble=100, n_assimilations=n_a, seed=3).final[:, depth].std()
          for n_a in (4, 16, 32)}
    assert sd[4] >= 2.0 * sd[16]
    assert abs(sd[32] - 8.0) < 0.3 * 8.0
