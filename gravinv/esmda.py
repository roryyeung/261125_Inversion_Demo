"""Ensemble Smoother with Multiple Data Assimilation (ES-MDA).

Emerick & Reynolds (2013), Computers & Geosciences 55, 3-15.

Idea: start with an *ensemble* of models drawn from the prior. Run the forward
model for each member, then nudge every member towards the data using
correlations measured *across the ensemble* - no Jacobian needed. Repeat a few
times with inflated data noise (alpha_i), so each update is a gentle step:

    m_j <- m_j + C_md (C_dd + alpha_i C_d)^-1 (d_obs + sqrt(alpha_i) e_j - G(m_j))

with sum(1/alpha_i) = 1. C_md is the cross-covariance between model parameters
and predicted data, estimated from the ensemble. For a linear problem with a
Gaussian prior and a large ensemble this reproduces the exact posterior.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class ESMDAResult:
    ensembles: list          # model ensemble before each update + final, each (n_ens, n_params)
    predictions: list        # predicted data for each of the above, each (n_ens, n_data)
    alphas: np.ndarray
    n_forward: int

    @property
    def final(self):
        return self.ensembles[-1]


def es_mda(problem, n_ensemble=100, n_assimilations=4, alphas=None, seed=0):
    """Run ES-MDA. Returns every intermediate ensemble so it can be animated."""
    rng = np.random.default_rng(seed)
    problem.reset_counters()
    if alphas is None:
        alphas = np.full(n_assimilations, float(n_assimilations))   # sum(1/a) = 1
    alphas = np.asarray(alphas, float)

    M = problem.sample_prior(n_ensemble, rng)
    C_d = np.diag(problem.sigma_d**2)
    ensembles, predictions = [], []

    for a in alphas:
        D = np.array([problem.forward(m) for m in M])
        ensembles.append(M.copy()); predictions.append(D)

        dM = M - M.mean(axis=0)
        dD = D - D.mean(axis=0)
        C_md = dM.T @ dD / (n_ensemble - 1)
        C_dd = dD.T @ dD / (n_ensemble - 1)

        d_pert = problem.d_obs + np.sqrt(a) * problem.sigma_d * rng.standard_normal(D.shape)
        K = np.linalg.solve(C_dd + a * C_d, C_md.T).T            # "Kalman gain"
        M = np.array([problem.clip(m) for m in M + (d_pert - D) @ K.T])

    ensembles.append(M.copy())
    predictions.append(np.array([problem.forward(m) for m in M]))
    return ESMDAResult(ensembles=ensembles, predictions=predictions, alphas=alphas,
                       n_forward=problem.n_forward)
