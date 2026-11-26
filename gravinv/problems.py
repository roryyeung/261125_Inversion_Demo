"""The inverse problems used in the notebook.

An :class:`InverseProblem` bundles together everything an inversion method
needs: the forward model G(m), its Jacobian J, the observed data d_obs with
their standard deviations, and a (Gaussian) prior on the model parameters.

Notation is the standard one for regularised geophysical inversion
(e.g. Oldenburg & Li 2005; Aster, Borchers & Thurber 2019):

    Phi_d = (d - G(m))^T W_d^T W_d (d - G(m)),   W_d = diag(1 / sigma_d)

so Phi_d is the familiar chi-squared misfit, and Phi_d / N ~ 1 means the
model fits the data to within the noise.
"""

from dataclasses import dataclass, field

import numpy as np

from . import forward


@dataclass
class InverseProblem:
    name: str
    forward_fn: object            # m -> predicted data
    jacobian_fn: object           # m -> J (n_data x n_params)
    x_obs: np.ndarray             # station positions (m)
    d_obs: np.ndarray             # observed data (mGal)
    sigma_d: np.ndarray           # data standard deviations (mGal)
    prior_mean: np.ndarray
    prior_cov: np.ndarray
    lower: np.ndarray             # hard bounds on parameters
    upper: np.ndarray
    param_names: list
    param_units: list
    m_true: np.ndarray = None     # the answer (we know it: synthetic data!)
    d_true: np.ndarray = None     # noise-free data
    info: dict = field(default_factory=dict)
    constraint: object = None     # optional extra test m -> bool (e.g. sphere stays underground)

    def __post_init__(self):
        self.prior_mean = np.asarray(self.prior_mean, float)
        self.prior_cov = np.asarray(self.prior_cov, float)
        self.prior_chol = np.linalg.cholesky(self.prior_cov)
        self.prior_prec = np.linalg.inv(self.prior_cov)
        self.lower = np.asarray(self.lower, float)
        self.upper = np.asarray(self.upper, float)
        self.reset_counters()

    # -- bookkeeping -------------------------------------------------------
    @property
    def n_params(self):
        return len(self.prior_mean)

    @property
    def n_data(self):
        return len(self.d_obs)

    def reset_counters(self):
        """Count forward-model runs so we can compare the cost of each method."""
        self.n_forward = 0

    # -- the physics -------------------------------------------------------
    def forward(self, m):
        self.n_forward += 1
        return self.forward_fn(np.asarray(m, float))

    def jacobian(self, m):
        return self.jacobian_fn(np.asarray(m, float))

    def clip(self, m):
        return np.clip(m, self.lower, self.upper)

    def in_bounds(self, m):
        ok = bool(np.all(m >= self.lower) and np.all(m <= self.upper))
        if ok and self.constraint is not None:
            ok = bool(self.constraint(m))
        return ok

    # -- misfit and probabilities -----------------------------------------
    def phi_d(self, m, d_pred=None):
        """Data misfit Phi_d (chi-squared)."""
        if d_pred is None:
            d_pred = self.forward(m)
        r = (self.d_obs - d_pred) / self.sigma_d
        return float(r @ r)

    def log_likelihood(self, m):
        return -0.5 * self.phi_d(m)

    def log_prior(self, m, enforce_bounds=True):
        if enforce_bounds and not self.in_bounds(m):
            return -np.inf
        dm = m - self.prior_mean
        return float(-0.5 * dm @ self.prior_prec @ dm)

    def log_posterior(self, m, enforce_bounds=True):
        lp = self.log_prior(m, enforce_bounds)
        if not np.isfinite(lp):
            return -np.inf
        return lp + self.log_likelihood(m)

    def grad_log_posterior(self, m):
        """Gradient of log p(m|d) = J^T W^T W (d - G(m)) - C_m^-1 (m - m_prior)."""
        m = self.clip(m)
        r = (self.d_obs - self.forward(m)) / self.sigma_d**2
        return self.jacobian(m).T @ r - self.prior_prec @ (m - self.prior_mean)

    def log_posterior_and_grad(self, m):
        """Both at once (one forward run). Bounds are handled by clipping."""
        m = self.clip(m)
        r = (self.d_obs - self.forward(m)) / self.sigma_d
        dm = m - self.prior_mean
        prec_dm = self.prior_prec @ dm
        logp = -0.5 * float(r @ r) - 0.5 * float(dm @ prec_dm)
        grad = self.jacobian(m).T @ (r / self.sigma_d) - prec_dm
        return logp, grad

    def sample_prior(self, n, rng):
        z = rng.standard_normal((n, self.n_params))
        return self.clip(self.prior_mean + z @ self.prior_chol.T)


# ---------------------------------------------------------------------------
# Problem 1: a buried sphere
# ---------------------------------------------------------------------------
#: The "true" sphere used to make the synthetic data.
SPHERE_TRUE = dict(x0=60.0, depth=300.0, radius=150.0, drho=500.0)

#: For each possible unknown: (prior mean, prior std, lower bound, upper bound, unit).
#: The priors are deliberately vague - they mostly just keep models physical.
SPHERE_PRIOR = dict(
    x0=(0.0, 400.0, -1000.0, 1000.0, "m"),
    depth=(500.0, 300.0, 20.0, 2000.0, "m"),
    radius=(200.0, 150.0, 10.0, 800.0, "m"),
    drho=(300.0, 400.0, 0.0, 3000.0, "kg/m³"),
)


def make_sphere_problem(unknowns=("x0", "depth", "radius"), true=None, noise=0.02,
                        n_stations=41, profile_halfwidth=1000.0, seed=1):
    """Synthetic survey over a buried sphere.

    unknowns : which of 'x0', 'depth', 'radius', 'drho' to invert for; the
               rest are treated as known and fixed at their true values.
               e.g. ('depth',) for a 1-D problem, ('depth', 'radius') for 2-D.
    true     : dict overriding entries of SPHERE_TRUE.
    noise    : standard deviation of the Gaussian data noise (mGal).
    """
    rng = np.random.default_rng(seed)
    unknowns = tuple(unknowns)
    truth = dict(SPHERE_TRUE, **(true or {}))
    x_obs = np.linspace(-profile_halfwidth, profile_halfwidth, n_stations)
    order = ["x0", "depth", "drho", "radius"]               # argument order of the physics
    col = {"x0": 0, "depth": 1, "drho": 2}

    def full(m):
        p = dict(truth)
        p.update(zip(unknowns, m))
        return p

    def g(m):
        p = full(m)
        return forward.sphere_gz(x_obs, *(p[k] for k in order))

    def jac(m):
        p = full(m)
        J3 = forward.sphere_jacobian(x_obs, *(p[k] for k in order))
        cols = []
        for name in unknowns:
            if name == "radius":     # g is proportional to R^3, so dg/dR = 3 g / R
                cols.append(3.0 * forward.sphere_gz(x_obs, *(p[k] for k in order)) / p["radius"])
            else:
                cols.append(J3[:, col[name]])
        return np.column_stack(cols)

    def underground(m):
        p = full(m)
        return p["depth"] > p["radius"]

    m_true = np.array([truth[k] for k in unknowns])
    d_true = g(m_true)
    sigma = np.full(n_stations, noise)
    d_obs = d_true + sigma * rng.standard_normal(n_stations)
    pri = [SPHERE_PRIOR[k] for k in unknowns]

    return InverseProblem(
        name="sphere",
        forward_fn=g, jacobian_fn=jac, x_obs=x_obs, d_obs=d_obs, sigma_d=sigma,
        prior_mean=[q[0] for q in pri],
        prior_cov=np.diag([q[1] for q in pri]) ** 2,
        lower=[q[2] for q in pri], upper=[q[3] for q in pri],
        param_names=list(unknowns), param_units=[q[4] for q in pri],
        m_true=m_true, d_true=d_true, constraint=underground,
        info=dict(truth=truth, noise=noise, seed=seed, full_params=full),
    )


# ---------------------------------------------------------------------------
# Problem 2: depth to basement of a sedimentary basin
# ---------------------------------------------------------------------------
def default_basin_depths(x_centres):
    """A 'true' basin: an asymmetric trough with a steep fault on its right side."""
    x = np.asarray(x_centres)
    gentle = 750.0 * np.exp(-((x + 200.0) / 800.0) ** 2)
    fault = 1.0 / (1.0 + np.exp((x - 650.0) / 60.0))     # sharp step at x = 650 m
    return 60.0 + gentle * fault


def make_basin_problem(n_columns=30, basin_halfwidth=1500.0, drho=-400.0,
                       noise=0.15, n_stations=41, profile_halfwidth=2500.0,
                       prior_depth=400.0, prior_std=300.0, corr_length=400.0,
                       true_depths=None, assumed_drho=None, seed=2):
    """Synthetic profile across a 2-D basin.

    Unknowns m = depth to basement (m) of each of ``n_columns`` columns. The
    density contrast of the sediments is assumed known: the data are made
    with ``drho`` but inverted with ``assumed_drho`` (default: the same), so
    you can see what happens when our assumption is wrong.

    The prior is Gaussian with an exponential correlation between columns of
    length ``corr_length``: neighbouring columns are expected to have similar
    depths. This is the stochastic analogue of smoothing regularisation.
    """
    rng = np.random.default_rng(seed)
    x_edges = np.linspace(-basin_halfwidth, basin_halfwidth, n_columns + 1)
    x_centres = 0.5 * (x_edges[1:] + x_edges[:-1])
    x_obs = np.linspace(-profile_halfwidth, profile_halfwidth, n_stations)
    m_true = default_basin_depths(x_centres) if true_depths is None else np.asarray(true_depths, float)

    drho_inv = drho if assumed_drho is None else assumed_drho

    def g(m):
        return forward.basin_gz(x_obs, x_edges, m, drho_inv)

    def jac(m):
        return forward.basin_jacobian(x_obs, x_edges, m, drho_inv)

    d_true = forward.basin_gz(x_obs, x_edges, m_true, drho)
    sigma = np.full(n_stations, noise)
    d_obs = d_true + sigma * rng.standard_normal(n_stations)

    dist = np.abs(x_centres[:, None] - x_centres[None, :])
    prior_cov = prior_std**2 * np.exp(-dist / corr_length) + 1e-6 * np.eye(n_columns)

    return InverseProblem(
        name="basin",
        forward_fn=g, jacobian_fn=jac, x_obs=x_obs, d_obs=d_obs, sigma_d=sigma,
        prior_mean=np.full(n_columns, prior_depth), prior_cov=prior_cov,
        lower=np.zeros(n_columns), upper=np.full(n_columns, 3000.0),
        param_names=[f"h{i + 1}" for i in range(n_columns)],
        param_units=["m"] * n_columns,
        m_true=m_true, d_true=d_true,
        info=dict(x_edges=x_edges, x_centres=x_centres, drho=drho, assumed_drho=drho_inv,
                  noise=noise, seed=seed),
    )
