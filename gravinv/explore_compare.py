"""Explorers that put all the methods side by side (sections 04, 08 and 10).

Every method is run with sensible default settings. Results are cached, so
re-drawing (e.g. ticking a checkbox) is instant; only the first call is slow.
"""

import time

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML, display

from . import plotting as P
from .deterministic import gauss_newton, linearised_covariance
from .esmda import es_mda
from .mcmc import effective_sample_size, metropolis_hastings
from .variational import gaussian_vi, svgd
from .widgets_base import Explorer

_CACHE = {}


# ---------------------------------------------------------------------------
# Section 04: regularisation <-> prior
# ---------------------------------------------------------------------------
def map_estimate(problem):
    """Most probable model (MAP): Gauss-Newton with the prior as regulariser.

    Minimising  Phi_d + (m - m_prior)^T C_m^-1 (m - m_prior)  is Tikhonov
    regularisation with alpha = 1, R = C_m^-1 and m_ref = m_prior.
    """
    return gauss_newton(problem, problem.prior_mean, alpha=1.0, R=problem.prior_prec,
                        m_ref=problem.prior_mean, max_iter=50)


def bridge_figure(problem):
    """Prior, likelihood and posterior for the sphere, in the standard (depth, radius) view."""
    res = map_estimate(problem)
    C_post = linearised_covariance(problem, res.m)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    ax = axes[0]
    i, j = P.plot_sphere_misfit(ax, problem)
    P.gaussian_ellipse(ax, problem.prior_mean, problem.prior_cov, i, j, P.COLORS["prior"],
                       label="Prior (2σ)", lw=2)
    P.gaussian_ellipse(ax, res.m, C_post, i, j, P.COLORS["gauss-newton"], label="Posterior, Laplace approx. (2σ)")
    ax.plot(res.m[i], res.m[j], "o", color=P.COLORS["gauss-newton"], label="MAP model")
    ax.set_title("Prior is broad; the data narrow it down")
    ax.legend(loc="upper left")

    ax = axes[1]
    i, j = P.plot_sphere_misfit(ax, problem)
    ax.set_xlim(res.m[i] - 60, res.m[i] + 60)
    ax.set_ylim(res.m[j] - 20, res.m[j] + 20)
    P.gaussian_ellipse(ax, res.m, C_post, i, j, P.COLORS["gauss-newton"], n_sigma=1, lw=1.5)
    P.gaussian_ellipse(ax, res.m, C_post, i, j, P.COLORS["gauss-newton"], n_sigma=2, label="1σ and 2σ")
    ax.plot(res.m[i], res.m[j], "o", color=P.COLORS["gauss-newton"])
    ax.set_title("Zoom: the Laplace (Gaussian) approximation")
    ax.legend(loc="upper left")
    fig.tight_layout()
    plt.show()

    sd = np.sqrt(np.diag(C_post))
    rows = "".join(f"<tr><td>{n}</td><td>{t:.1f}</td><td>{m:.1f}</td><td>± {s:.1f}</td><td>{u}</td></tr>"
                   for n, t, m, s, u in zip(problem.param_names, problem.m_true, res.m, sd, problem.param_units))
    corr = C_post[i, j] / np.sqrt(C_post[i, i] * C_post[j, j])
    display(HTML(f"<table><tr><th>parameter</th><th>true</th><th>MAP</th><th>1σ (Laplace)</th><th>unit</th></tr>{rows}</table>"
                 f"<p>Correlation between depth and radius in the posterior: <b>{corr:.2f}</b></p>"))


# ---------------------------------------------------------------------------
# Running every method once (cached)
# ---------------------------------------------------------------------------
def _timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t


def run_method(problem, key):
    """Run one method with default settings. Returns a dict with samples or (mean, cov)."""
    cache_key = (id(problem), key)
    if cache_key in _CACHE:
        return _CACHE[cache_key]
    d = problem.n_params
    many = d > 5                      # the basin: give MCMC a good proposal and fewer SVGD steps

    if key == "gauss-newton":
        res, t = _timed(lambda: map_estimate(problem))
        out = dict(mean=res.m, cov=linearised_covariance(problem, res.m), n_forward=res.n_forward, time=t)
    elif key == "mcmc":
        if many:
            gn = map_estimate(problem)
            C = linearised_covariance(problem, gn.m)
            res, t = _timed(lambda: metropolis_hastings(problem, m0=gn.m, n_steps=40000,
                                                        step_size=2.38 / np.sqrt(d), proposal_cov=C, seed=1))
        else:
            res, t = _timed(lambda: metropolis_hastings(problem, n_steps=40000, step_size=3.0, seed=1))
        s = res.posterior_samples
        out = dict(samples=s, mean=s.mean(0), cov=np.cov(s.T), n_forward=res.n_forward, time=t,
                   acceptance=res.acceptance_rate,
                   ess=min(effective_sample_size(s[:, k]) for k in range(d)))
    elif key == "es-mda":
        res, t = _timed(lambda: es_mda(problem, n_ensemble=200, n_assimilations=16, seed=1))
        s = res.final
        out = dict(samples=s, mean=s.mean(0), cov=np.cov(s.T), n_forward=res.n_forward, time=t)
    elif key in ("vi-meanfield", "vi-fullrank"):
        res, t = _timed(lambda: gaussian_vi(problem, full_rank=(key == "vi-fullrank")))
        out = dict(mean=res.mean, cov=res.cov, n_forward=res.n_forward, time=t)
    elif key == "svgd":
        n_iter = 400 if many else 800
        res, t = _timed(lambda: svgd(problem, n_iter=n_iter))
        s = res.particles
        out = dict(samples=s, mean=s.mean(0), cov=np.cov(s.T), n_forward=res.n_forward, time=t)
    else:
        raise ValueError(key)
    _CACHE[cache_key] = out
    return out


METHODS = ["gauss-newton", "mcmc", "es-mda", "vi-meanfield", "vi-fullrank", "svgd"]
_SHORT = {"gauss-newton": "Gauss-Newton + Laplace", "mcmc": "MCMC", "es-mda": "ES-MDA",
          "vi-meanfield": "VI mean-field", "vi-fullrank": "VI full-rank", "svgd": "SVGD"}


def cost_table(problem, keys):
    """HTML table: posterior mean ± sd for each parameter and the cost of each method."""
    head = "".join(f"<th>{n} ({u})</th>" for n, u in zip(problem.param_names, problem.param_units))
    rows = [f"<tr><td><i>true model</i></td>{''.join(f'<td>{v:.1f}</td>' for v in problem.m_true)}<td></td><td></td></tr>"]
    for k in keys:
        r = run_method(problem, k)
        sd = np.sqrt(np.diag(r["cov"]))
        cells = "".join(f"<td>{m:.1f} ± {s:.1f}</td>" for m, s in zip(r["mean"], sd))
        swatch = f"<span style='color:{P.COLORS[k]}'>■</span>"
        rows.append(f"<tr><td>{swatch} {_SHORT[k]}</td>{cells}<td>{r['n_forward']:,}</td><td>{r['time']:.1f} s</td></tr>")
    return HTML(f"<table><tr><th>method</th>{head}<th>forward runs</th><th>time</th></tr>{''.join(rows)}</table>")


# ---------------------------------------------------------------------------
# Section 08: all posteriors for the sphere
# ---------------------------------------------------------------------------
def compare_sphere(problem):
    """Tick boxes to overlay each method's posterior in a corner plot, plus a cost table.

    The first call runs every method (~30 s); after that redraws are instant.
    """
    boxes = {k: widgets.Checkbox(value=k in ("mcmc", "vi-meanfield", "vi-fullrank"), description=_SHORT[k],
                                 indent=False, layout=widgets.Layout(width="190px")) for k in METHODS}

    def compute(**ticked):
        for k in METHODS:
            run_method(problem, k)              # cached after the first time
        return [k for k, on in ticked.items() if on]

    def draw(keys, frame, **_):
        samples = {k: run_method(problem, k)["samples"] for k in keys if "samples" in run_method(problem, k)}
        gauss = {k: (run_method(problem, k)["mean"], run_method(problem, k)["cov"])
                 for k in keys if "samples" not in run_method(problem, k)}
        fig = plt.figure(figsize=(10, 8.5))
        P.corner_plot(problem, samples, gaussians=gauss, fig=fig)
        plt.show()
        display(cost_table(problem, keys))

    return Explorer(boxes, compute, draw, auto=True)


# ---------------------------------------------------------------------------
# Section 10: uncertainty for the basin
# ---------------------------------------------------------------------------
def basin_uncertainty_explorer(problem):
    """Pick a method: mean ± 2σ depth band, a few individual models, and the data fit.

    Each method runs the first time it is selected (5–30 s), then is cached.
    """
    choice = widgets.Dropdown(options=[(_SHORT[k], k) for k in METHODS], value="gauss-newton",
                              description="Method")
    n_show = widgets.IntSlider(value=20, min=0, max=60, step=5, description="models drawn",
                               continuous_update=False)

    def compute(method, n_show):
        return run_method(problem, method)

    def draw(r, frame, method, n_show):
        colour = P.COLORS[method]
        rng = np.random.default_rng(0)
        if "samples" in r:
            s = r["samples"]
        else:
            s = rng.multivariate_normal(r["mean"], r["cov"], size=500)
        sd = np.sqrt(np.diag(r["cov"]))
        pick = s[rng.choice(len(s), size=min(n_show, len(s)), replace=False)] if n_show else None

        fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), height_ratios=[1, 1.4], sharex=True)
        preds = {}
        if pick is not None:
            for k, m in enumerate(pick[:15]):
                preds[f"_m{k}"] = (problem.forward(m), colour, dict(lw=0.6, alpha=0.4))
        preds[f"{_SHORT[method]} mean model"] = (problem.forward(r["mean"]), colour)
        P.plot_data(axes[0], problem, preds, title="Data fit")
        h, l = axes[0].get_legend_handles_labels()
        axes[0].legend([a for a, b in zip(h, l) if not b.startswith("_")],
                       [b for b in l if not b.startswith("_")], loc="lower right")
        axes[0].set_xlabel("")
        P.plot_basin(axes[1], problem,
                     profiles={"Mean model": (r["mean"], colour)},
                     bands={"Mean ± 2σ": (r["mean"] - 2 * sd, r["mean"] + 2 * sd, colour)},
                     samples=(pick, colour) if pick is not None else None,
                     title=f"{_SHORT[method]}: {r['n_forward']:,} forward runs, {r['time']:.1f} s")
        axes[1].legend(loc="lower right")
        fig.tight_layout()
        plt.show()

    return Explorer({"method": choice, "n_show": n_show}, compute, draw, auto=True)


def basin_sd_comparison(problem, keys=METHODS):
    """How uncertain is each column's depth, according to each method? (runs any missing methods)"""
    xc = problem.info["x_centres"]
    fig, ax = plt.subplots(figsize=(11, 4))
    for k in keys:
        r = run_method(problem, k)
        ax.plot(xc, np.sqrt(np.diag(r["cov"])), "-o", ms=3, color=P.COLORS[k], label=_SHORT[k])
    ax.set_xlabel("Distance (m)")
    ax.set_ylabel("Posterior sd of depth (m)")
    ax.set_title("Depth uncertainty along the profile")
    ax.legend(ncol=3)
    fig.tight_layout()
    plt.show()
    display(HTML("<p>Cost summary (basin):</p>"))
    display(_basin_cost(problem, keys))


def _basin_cost(problem, keys):
    rows = []
    for k in keys:
        r = run_method(problem, k)
        sd = np.sqrt(np.diag(r["cov"]))
        err = np.sqrt(np.mean((r["mean"] - problem.m_true) ** 2))
        rows.append(f"<tr><td><span style='color:{P.COLORS[k]}'>■</span> {_SHORT[k]}</td>"
                    f"<td>{err:.0f}</td><td>{sd.mean():.0f}</td><td>{r['n_forward']:,}</td><td>{r['time']:.1f} s</td></tr>")
    return HTML("<table><tr><th>method</th><th>RMS error of mean vs truth (m)</th><th>average sd (m)</th>"
                f"<th>forward runs</th><th>time</th></tr>{''.join(rows)}</table>")
