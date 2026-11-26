"""Deterministic (iterative, gradient-based) inversion.

Two ways of "walking downhill" on the objective Phi = Phi_d + alpha Phi_m:

* Steepest (gradient) descent - look at the local slope only and take a step
  straight downhill. Simple, but slow in long narrow valleys.
* Gauss-Newton - also use the curvature of the surface to jump to the bottom
  of the local quadratic bowl.

Gauss-Newton is Newton-Raphson applied to a least-squares objective, with the
Hessian approximated by J^T W^T W J (we drop the term involving second
derivatives of G). Each iteration solves (see e.g. Aster, Borchers & Thurber 2019;
Oldenburg & Li 2005):

    (J^T W_d^T W_d J + alpha R) dm = J^T W_d^T W_d (d - G(m_k)) - alpha R (m_k - m_ref)
    m_{k+1} = m_k + dm
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class IterativeResult:
    m: np.ndarray            # final model
    models: np.ndarray       # model at every iteration (n_iter+1, n_params)
    phi_d: np.ndarray        # data misfit at every iteration
    phi_m: np.ndarray        # model roughness / size at every iteration
    step_lengths: np.ndarray # fraction of the full Newton step taken
    n_forward: int
    converged: bool
    alpha: float
    method: str = "gauss-newton"


GNResult = IterativeResult  # backwards-compatible name


def roughness_matrix(n, kind="smooth"):
    """R in Phi_m = m^T R m.

    'smooth'  : first differences (penalises jumps between neighbours)
    'damping' : identity (penalises distance from the reference model)
    """
    if kind == "damping":
        return np.eye(n)
    D = np.diff(np.eye(n), axis=0)
    return D.T @ D


def gauss_newton(problem, m0, alpha=0.0, R=None, m_ref=None, max_iter=20,
                 tol=1e-4, line_search=True):
    """Run Gauss-Newton from starting model ``m0``.

    alpha       : regularisation weight (0 = pure least squares)
    R           : regularisation matrix (default: identity scaled by the prior)
    m_ref       : reference model for the regulariser (default: prior mean)
    line_search : if True, halve the step until the objective decreases
                  (switch off to see raw Newton steps overshoot)
    """
    problem.reset_counters()
    m = problem.clip(np.asarray(m0, float))
    if R is None:
        R = np.diag(1.0 / np.diag(problem.prior_cov))
    if m_ref is None:
        m_ref = problem.prior_mean
    W2 = 1.0 / problem.sigma_d**2              # W_d^T W_d (diagonal)

    def objective(m):
        dm = m - m_ref
        phid = problem.phi_d(m)
        phim = float(dm @ R @ dm)
        return phid + alpha * phim, phid, phim

    obj, phid, phim = objective(m)
    models, phids, phims, steps = [m.copy()], [phid], [phim], [0.0]
    converged = False

    for _ in range(max_iter):
        r = problem.d_obs - problem.forward(m)
        J = problem.jacobian(m)
        A = J.T @ (W2[:, None] * J) + alpha * R
        b = J.T @ (W2 * r) - alpha * R @ (m - m_ref)
        dm = np.linalg.lstsq(A, b, rcond=None)[0]

        step = 1.0
        m_new = problem.clip(m + dm)
        new_obj, new_phid, new_phim = objective(m_new)
        if line_search:
            while new_obj > obj and step > 1e-3:
                step *= 0.5
                m_new = problem.clip(m + step * dm)
                new_obj, new_phid, new_phim = objective(m_new)

        rel_change = abs(obj - new_obj) / max(obj, 1e-12)
        m, obj = m_new, new_obj
        models.append(m.copy()); phids.append(new_phid); phims.append(new_phim); steps.append(step)
        if rel_change < tol:
            converged = True
            break

    return IterativeResult(m=m, models=np.array(models), phi_d=np.array(phids),
                    phi_m=np.array(phims), step_lengths=np.array(steps),
                    n_forward=problem.n_forward, converged=converged, alpha=alpha)


def gradient_descent(problem, m0, alpha=0.0, R=None, m_ref=None, max_iter=500,
                     tol=1e-6, step_size=20.0, line_search=True):
    """Steepest descent: step a fixed distance straight downhill.

        m_{k+1} = m_k - step * grad(Phi) / |grad(Phi)|

    step_size   : length of each step in parameter units (metres for the
                  sphere and basin problems)
    line_search : if True, backtrack (halve) until Phi decreases and grow the
                  step again after successes; if False, use a fixed step.
    """
    problem.reset_counters()
    m = problem.clip(np.asarray(m0, float))
    if R is None:
        R = np.diag(1.0 / np.diag(problem.prior_cov))
    if m_ref is None:
        m_ref = problem.prior_mean
    W2 = 1.0 / problem.sigma_d**2

    def objective(m):
        dm = m - m_ref
        phid = problem.phi_d(m)
        phim = float(dm @ R @ dm)
        return phid + alpha * phim, phid, phim

    obj, phid, phim = objective(m)
    models, phids, phims, steps = [m.copy()], [phid], [phim], [0.0]
    converged, step = False, step_size

    for _ in range(max_iter):
        r = problem.d_obs - problem.forward(m)
        J = problem.jacobian(m)
        grad = -2.0 * J.T @ (W2 * r) + 2.0 * alpha * R @ (m - m_ref)
        direction = -grad / (np.linalg.norm(grad) + 1e-300)   # unit downhill direction

        m_new = problem.clip(m + step * direction)
        new_obj, new_phid, new_phim = objective(m_new)
        if line_search:
            while new_obj > obj and step > 1e-8:
                step *= 0.5
                m_new = problem.clip(m + step * direction)
                new_obj, new_phid, new_phim = objective(m_new)

        rel_change = abs(obj - new_obj) / max(obj, 1e-12)
        models.append(m_new.copy()); phids.append(new_phid); phims.append(new_phim); steps.append(step)
        m, obj = m_new, new_obj
        if line_search:
            step *= 1.5                           # be a bit braver next time
        if rel_change < tol and line_search:
            converged = True
            break

    return IterativeResult(m=m, models=np.array(models), phi_d=np.array(phids),
                           phi_m=np.array(phims), step_lengths=np.array(steps),
                           n_forward=problem.n_forward, converged=converged,
                           alpha=alpha, method="gradient-descent")


def linearised_covariance(problem, m):
    """Gaussian (Laplace) approximation to the posterior covariance at m.

    C_post ~ (J^T C_d^-1 J + C_m^-1)^-1. This is the uncertainty a single
    deterministic inversion can give you "for free" - but it assumes the
    problem is linear near m.
    """
    J = problem.jacobian(m)
    H = J.T @ (J / problem.sigma_d[:, None] ** 2) + problem.prior_prec
    return np.linalg.inv(H)


def l_curve(problem, alphas, m0, R=None, **kwargs):
    """Run Gauss-Newton for each alpha. Returns (phi_d, phi_m, models)."""
    phid, phim, models = [], [], []
    m_start = np.asarray(m0, float)
    for a in alphas:
        res = gauss_newton(problem, m_start, alpha=a, R=R, **kwargs)
        phid.append(res.phi_d[-1]); phim.append(res.phi_m[-1]); models.append(res.m)
    return np.array(phid), np.array(phim), np.array(models)


def finite_difference_jacobian(problem, m, rel_step=1e-6):
    """Brute-force Jacobian: perturb each parameter in turn and re-run G.

    Costs n_params + 1 forward runs - fine for 3 parameters, painful for
    a million-cell 3-D model. Compare with the analytic/adjoint Jacobian.
    Returns (J, number_of_forward_runs).
    """
    m = np.asarray(m, float)
    start = problem.n_forward
    d0 = problem.forward(m)
    J = np.empty((problem.n_data, problem.n_params))
    for j in range(problem.n_params):
        h = rel_step * max(abs(m[j]), 1.0)
        m_pert = m.copy()
        m_pert[j] += h
        J[:, j] = (problem.forward(m_pert) - d0) / h
    return J, problem.n_forward - start
