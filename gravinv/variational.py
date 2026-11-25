"""Variational inference (VI): turn sampling into optimisation.

We pick a simple family of distributions - here Gaussians q(m) = N(mean, L L^T) -
and adjust the mean and L until q is as close as possible to the true
posterior, measured by the Kullback-Leibler divergence KL(q || p). Minimising
KL(q || p) is the same as maximising the "evidence lower bound":

    ELBO(q) = E_q[ log p(d|m) + log p(m) ]  +  entropy(q)
              \_____ fit the data ______/     \_ stay spread out _/

The expectation is estimated with a few random samples m = mean + L eps,
eps ~ N(0, I) (the "reparameterisation trick"), which lets us differentiate
through the sampling and climb the ELBO with a stochastic gradient method (Adam).

* mean-field : L is diagonal - parameters are assumed independent (cheap,
               but cannot represent trade-offs between parameters)
* full-rank  : L is lower-triangular - captures correlations

This is the idea behind ADVI (automatic differentiation VI; Kucukelbir et al. 2017).
Inputs and outputs are in physical units (metres).
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class VIResult:
    mean: np.ndarray             # posterior mean estimate (model units)
    cov: np.ndarray              # posterior covariance estimate
    mean_history: np.ndarray     # (n_records, n_params)
    cov_history: np.ndarray      # (n_records, n_params, n_params)
    record_iters: np.ndarray
    elbo: np.ndarray             # noisy ELBO estimate at every iteration
    full_rank: bool
    n_forward: int

    @property
    def sd(self):
        return np.sqrt(np.diag(self.cov))

    def sample(self, n, seed=0):
        rng = np.random.default_rng(seed)
        L = np.linalg.cholesky(self.cov + 1e-12 * np.eye(len(self.mean)))
        return self.mean + rng.standard_normal((n, len(self.mean))) @ L.T


def gaussian_vi(problem, n_iter=2000, n_mc=8, learning_rate=0.05, final_lr_fraction=0.1,
                full_rank=False, init_scale=0.3, rescale_every=100, record_every=10, seed=0):
    """Fit a Gaussian q(m) to the posterior by stochastic gradient ascent on the ELBO.

    q(m) = N(mean, L L^T). We start from the prior mean with a spread of
    ``init_scale`` x the prior standard deviation.

    How the steps are measured
    --------------------------
    Adam takes steps of roughly ``learning_rate`` in whatever coordinates we
    give it. If those coordinates were metres, one step size could not suit
    both the sphere (posterior sd ~ 2-8 m) and the basin (~100 m). So every
    ``rescale_every`` iterations we re-centre and re-scale the coordinates on
    the *current* q:

        m = mean + L u,    so that q is a unit Gaussian in u

    and Adam then works on u. A learning rate of 0.05 therefore means
    "move by about 5 % of the current uncertainty per step" - big steps while q
    is wide, small careful steps once it has shrunk onto the posterior.
    (Mean-field keeps L diagonal, so that it stays mean-field.)

    For the last quarter of the run the learning rate shrinks smoothly to
    ``learning_rate * final_lr_fraction``, so the random jitter from the Monte
    Carlo gradient estimates dies down and q settles.

    n_mc : number of random samples used to estimate the ELBO gradient each step.
    """
    rng = np.random.default_rng(seed)
    problem.reset_counters()
    d = problem.n_params
    tril = np.tril_indices(d, -1)
    b1, b2, eps_adam = 0.9, 0.999, 1e-8      # standard Adam constants

    # Current q in model units: start at the prior, but narrower.
    mean = problem.prior_mean.copy()
    if full_rank:
        L = init_scale * problem.prior_chol
    else:
        L = init_scale * np.diag(np.sqrt(np.diag(problem.prior_cov)))

    decay_start = int(0.75 * n_iter)          # constant steps, then calm down over the last quarter
    elbo = np.empty(n_iter)
    means, covs, iters = [], [], []

    it = 0
    while it < n_iter:
        # --- re-centre / re-scale: in u-coordinates q is N(0, I) -------------
        mu = np.zeros(d)               # mean of q in u
        log_s = np.zeros(d)            # log of the diagonal of S (q = N(mu, S S^T) in u)
        off = np.zeros(len(tril[0]))   # below-diagonal entries of S (full-rank only)
        params = [mu, log_s, off]
        m1 = [np.zeros_like(q) for q in params]   # Adam running mean of gradients
        m2 = [np.zeros_like(q) for q in params]   # Adam running mean of squared gradients
        log_det_L = np.sum(np.log(np.abs(np.diag(L))))

        def current_q():
            S = np.diag(np.exp(log_s))
            if full_rank:
                S[tril] = off
            return mean + L @ mu, L @ S

        for t in range(1, rescale_every + 1):
            if it >= n_iter:
                break
            S = np.diag(np.exp(log_s))
            if full_rank:
                S[tril] = off

            # 1. draw samples from q using the reparameterisation trick
            eps = rng.standard_normal((n_mc, d))
            u = mu + eps @ S.T

            # 2. log-posterior and its gradient at each sample (chain rule: dm/du = L)
            logps, grads_u = np.empty(n_mc), np.empty((n_mc, d))
            for k in range(n_mc):
                logps[k], g_m = problem.log_posterior_and_grad(mean + L @ u[k])
                grads_u[k] = L.T @ g_m

            # ELBO estimate (up to a constant): average log posterior + entropy of q
            elbo[it] = logps.mean() + log_det_L + log_s.sum()

            # 3. gradient of the ELBO with respect to mu, log_s and off
            g_mu = grads_u.mean(axis=0)
            G_S = grads_u.T @ eps / n_mc                       # average of g eps^T
            g_log_s = np.diag(G_S) * np.exp(log_s) + 1.0       # +1 comes from the entropy
            g_off = G_S[tril] if full_rank else np.zeros_like(off)

            # 4. Adam step *uphill* on each block of parameters
            lr = learning_rate * final_lr_fraction ** max(0.0, (it - decay_start) / (n_iter - decay_start))
            for i, g in enumerate([g_mu, g_log_s, g_off]):
                m1[i] = b1 * m1[i] + (1 - b1) * g
                m2[i] = b2 * m2[i] + (1 - b2) * g**2
                params[i] += lr * (m1[i] / (1 - b1**t)) / (np.sqrt(m2[i] / (1 - b2**t)) + eps_adam)

            if it % record_every == 0 or it == n_iter - 1:
                m_now, L_now = current_q()
                means.append(m_now); covs.append(L_now @ L_now.T); iters.append(it)
            it += 1

        # --- fold what we learned back into model units ---------------------
        mean, L = current_q()

    return VIResult(mean=mean, cov=L @ L.T, mean_history=np.array(means),
                    cov_history=np.array(covs), record_iters=np.array(iters),
                    elbo=elbo, full_rank=full_rank, n_forward=problem.n_forward)


# ---------------------------------------------------------------------------
# Stein variational gradient descent (Liu & Wang, 2016)
# ---------------------------------------------------------------------------
@dataclass
class SVGDResult:
    particles: np.ndarray        # final particles (n_particles, n_params), model units
    history: np.ndarray          # (n_records, n_particles, n_params)
    record_iters: np.ndarray
    n_forward: int

    @property
    def mean(self):
        return self.particles.mean(axis=0)

    @property
    def cov(self):
        return np.cov(self.particles.T)


def svgd(problem, n_particles=60, n_iter=800, learning_rate=0.05, final_lr_fraction=0.01,
         record_every=5, seed=0):
    """Stein variational gradient descent.

    A set of particles, each pushed by two forces:

      * attraction - every particle moves up the posterior gradient (like
        many simultaneous gradient-descent inversions), and
      * repulsion  - a kernel term pushes nearby particles apart so they do
        not all collapse onto the single best model.

    At equilibrium the particles are distributed like the posterior, so unlike
    Gaussian VI the result can be any shape. Done in whitened coordinates.

    The step size shrinks smoothly from ``learning_rate`` to
    ``learning_rate * final_lr_fraction`` so the swarm can settle down.
    """
    rng = np.random.default_rng(seed)
    problem.reset_counters()
    Lp, mp = problem.prior_chol, problem.prior_mean
    Lp_inv = np.linalg.inv(Lp)

    U = (problem.sample_prior(n_particles, rng) - mp) @ Lp_inv.T   # whitened particles
    hist_sq = np.zeros_like(U)
    history, iters = [], []

    for it in range(n_iter):
        grads = np.array([Lp.T @ problem.log_posterior_and_grad(mp + Lp @ u)[1] for u in U])

        diff = U[:, None, :] - U[None, :, :]                 # u_i - u_j
        sq = (diff**2).sum(-1)
        h = np.median(sq) / np.log(n_particles + 1) + 1e-12  # median bandwidth heuristic
        K = np.exp(-sq / h)
        attraction = K @ grads
        repulsion = (2.0 / h) * (K[:, :, None] * diff).sum(axis=1)
        phi = (attraction + repulsion) / n_particles

        # AdaGrad-style step size (as in the original paper)
        hist_sq = phi**2 if it == 0 else 0.9 * hist_sq + 0.1 * phi**2
        lr = learning_rate * final_lr_fraction ** (it / n_iter)   # shrinking steps
        U = U + lr * phi / (1e-6 + np.sqrt(hist_sq))

        if it % record_every == 0 or it == n_iter - 1:
            history.append(problem.clip(mp + U @ Lp.T)); iters.append(it)

    particles = problem.clip(mp + U @ Lp.T)
    return SVGDResult(particles=particles, history=np.array(history),
                      record_iters=np.array(iters), n_forward=problem.n_forward)
