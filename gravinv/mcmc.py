"""Markov chain Monte Carlo: the Metropolis-Hastings random walk.

Instead of finding *one* best model, MCMC wanders through model space so that
the time spent in each region is proportional to its posterior probability:

    1. propose m' near the current model m
    2. accept it with probability  min(1, p(m'|d) / p(m|d))
    3. otherwise stay where you are (and count m again)

Uphill moves are always accepted; downhill moves are sometimes accepted, which
is what lets the chain explore the uncertainty rather than just the peak.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class MCMCResult:
    samples: np.ndarray      # (n_steps+1, n_params) the chain
    proposals: np.ndarray    # (n_steps, n_params) every proposed model
    accepted: np.ndarray     # (n_steps,) bool
    log_post: np.ndarray     # (n_steps+1,)
    burn_in: int
    n_forward: int

    @property
    def acceptance_rate(self):
        return float(self.accepted.mean())

    @property
    def posterior_samples(self):
        """Chain with the burn-in removed."""
        return self.samples[self.burn_in:]


def metropolis_hastings(problem, m0=None, n_steps=5000, step_size=5.0,
                        proposal="local", proposal_cov=None, burn_in=None, seed=0):
    """Random-walk Metropolis-Hastings sampler.

    step_size    : standard deviation of each random step, in parameter
                   units (metres). Too small -> the chain crawls; too large ->
                   almost everything is rejected.
    proposal     : 'local'  - random walk  m' = m + step_size * z,  z ~ N(0, I)
                   'global' - independent draws from the prior (ignores m)
    proposal_cov : optional covariance shaping the local steps instead
                   (m' = m + step_size * L z with L L^T = proposal_cov, so
                   step_size is then dimensionless). Passing a Gauss-Newton
                   estimate of the posterior covariance makes the walk much
                   more efficient in many dimensions.
    """
    rng = np.random.default_rng(seed)
    problem.reset_counters()
    L_prior = problem.prior_chol
    L = np.eye(problem.n_params) if proposal_cov is None else np.linalg.cholesky(proposal_cov)
    m = problem.prior_mean.copy() if m0 is None else np.asarray(m0, float).copy()
    m = problem.clip(m)
    lp = problem.log_posterior(m)

    d = problem.n_params
    samples = np.empty((n_steps + 1, d)); samples[0] = m
    proposals = np.empty((n_steps, d))
    accepted = np.zeros(n_steps, bool)
    log_post = np.empty(n_steps + 1); log_post[0] = lp

    for i in range(n_steps):
        if proposal == "global":
            m_new = problem.prior_mean + L_prior @ rng.standard_normal(d)
            # independence sampler: correct for the proposal density
            log_q_ratio = (problem.log_prior(m, False) - problem.log_prior(m_new, False))
        else:
            m_new = m + step_size * (L @ rng.standard_normal(d))
            log_q_ratio = 0.0
        proposals[i] = m_new
        lp_new = problem.log_posterior(m_new)       # -inf outside bounds -> rejected
        if np.log(rng.uniform()) < lp_new - lp + log_q_ratio:
            m, lp = m_new, lp_new
            accepted[i] = True
        samples[i + 1] = m
        log_post[i + 1] = lp

    if burn_in is None:
        burn_in = n_steps // 5
    return MCMCResult(samples=samples, proposals=proposals, accepted=accepted,
                      log_post=log_post, burn_in=burn_in, n_forward=problem.n_forward)


def autocorrelation(x, max_lag=None):
    """Normalised autocorrelation of a 1-D chain, lags 0..max_lag."""
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    max_lag = min(n - 1, max_lag or min(n // 3, 2000))
    var = x @ x
    if var == 0:
        return np.ones(max_lag + 1)
    return np.array([x[: n - k] @ x[k:] / var for k in range(max_lag + 1)])


def effective_sample_size(x):
    """How many *independent* samples the correlated chain is worth.

    ESS = N / (1 + 2 * sum of autocorrelations), summing until the
    autocorrelation first drops below zero.
    """
    rho = autocorrelation(x)
    tau = 1.0
    for r in rho[1:]:
        if r < 0:
            break
        tau += 2.0 * r
    return len(x) / tau
