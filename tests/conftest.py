"""Shared fixtures for the gravinv test suite."""

import inspect
import os
import sys
import pathlib

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from gravinv.problems import InverseProblem


def trapezoid(y, x, axis=-1):
    """np.trapezoid on NumPy 2.x, np.trapz on NumPy 1.x."""
    f = getattr(np, "trapezoid", None) or np.trapz
    return f(y, x, axis=axis)


def call_with_supported(fn, *args, **kwargs):
    """Call fn, dropping keyword arguments its signature does not accept.

    Lets tests survive tuning changes to optional solver parameters.
    """
    params = inspect.signature(fn).parameters
    return fn(*args, **{k: v for k, v in kwargs.items() if k in params})


def make_linear_problem(n_data=20, n_params=3, noise=0.5, seed=0):
    """A linear-Gaussian problem d = G m + e with a Gaussian prior.

    Its posterior is known exactly, so every method can be checked against it:
        C_post = (G^T C_d^-1 G + C_m^-1)^-1
        m_post = C_post (G^T C_d^-1 d + C_m^-1 m_prior)
    """
    rng = np.random.default_rng(seed)
    G = rng.normal(size=(n_data, n_params))
    m_true = rng.normal(size=n_params)
    prior_mean = np.zeros(n_params)
    prior_cov = np.eye(n_params)
    sigma = np.full(n_data, noise)
    d_obs = G @ m_true + sigma * rng.normal(size=n_data)
    problem = InverseProblem(
        name="linear",
        forward_fn=lambda m: G @ m,
        jacobian_fn=lambda m: G,
        x_obs=np.arange(n_data, dtype=float),
        d_obs=d_obs,
        sigma_d=sigma,
        prior_mean=prior_mean,
        prior_cov=prior_cov,
        lower=np.full(n_params, -1e6),
        upper=np.full(n_params, 1e6),
        param_names=[f"m{i}" for i in range(n_params)],
        param_units=["-"] * n_params,
        m_true=m_true,
        d_true=G @ m_true,
    )
    Cd_inv = np.diag(1.0 / sigma**2)
    post_prec = G.T @ Cd_inv @ G + np.linalg.inv(prior_cov)
    post_cov = np.linalg.inv(post_prec)
    post_mean = post_cov @ (G.T @ Cd_inv @ d_obs + np.linalg.inv(prior_cov) @ prior_mean)
    return problem, post_mean, post_cov


@pytest.fixture
def linear():
    return make_linear_problem()
