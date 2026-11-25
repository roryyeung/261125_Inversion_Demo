"""Interactive explorers for section 07: variational inference (Gaussian VI and SVGD).

Every explorer takes the sphere problem (unknowns x0, depth, radius) and draws
on the shared (depth, radius) misfit landscape from ``plotting``.
"""

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np

from . import plotting as P
from .mcmc import metropolis_hastings
from .variational import gaussian_vi, svgd
from .widgets_base import Explorer, int_slider, log_slider

_MCMC_CACHE = {}


# ---------------------------------------------------------------------------
# Reference answer: a long MCMC run (computed once, then cached)
# ---------------------------------------------------------------------------
def mcmc_reference(problem, n_steps=20000, step_size=3.0, seed=0):
    """Posterior samples from Metropolis-Hastings, used as the 'right answer'."""
    key = id(problem)
    if key not in _MCMC_CACHE:
        start = problem.m_true if problem.m_true is not None else problem.prior_mean
        res = metropolis_hastings(problem, m0=start, n_steps=n_steps, step_size=step_size, seed=seed)
        _MCMC_CACHE[key] = res.posterior_samples
    return _MCMC_CACHE[key]


def _zoom_window(samples, i, j, n_sd=5.0):
    """A window of +/- n_sd standard deviations around the MCMC samples."""
    m, s = samples.mean(axis=0), samples.std(axis=0)
    return (m[i] - n_sd * s[i], m[i] + n_sd * s[i]), (m[j] - n_sd * s[j], m[j] + n_sd * s[j])


def _zoom_background(ax, problem, ref, i, j):
    """Fine misfit slice around the posterior, with MCMC samples as faint dots."""
    xr, yr = _zoom_window(ref, i, j)
    grid = P.sphere_misfit_grid(problem, n=60, x_range=xr, y_range=yr)
    P.plot_misfit(ax, grid, problem, i, j)
    thin = ref[:: max(1, len(ref) // 2000)]
    ax.plot(thin[:, i], thin[:, j], ".", ms=2, alpha=0.25, color=P.COLORS["mcmc"],
            label="MCMC samples (reference)")
    ax.set_xlim(*xr)
    ax.set_ylim(*yr)


def _sd_text(problem, sd_method, sd_ref):
    rows = [f"{n:>6s}: {a:6.1f} vs {b:5.1f} {u}"
            for n, u, a, b in zip(problem.param_names, problem.param_units, sd_method, sd_ref)]
    return "posterior sd  (this method vs MCMC)\n" + "\n".join(rows)


# ---------------------------------------------------------------------------
# Gaussian VI
# ---------------------------------------------------------------------------
def vi_explorer(problem):
    """Watch a Gaussian q move, shrink and tilt onto the posterior as the ELBO climbs."""
    ref = mcmc_reference(problem)
    i, j = P.sphere_view_indices(problem)

    controls = dict(
        family=widgets.Dropdown(options=["mean-field", "full-rank"], value="mean-field",
                                description="Gaussian family", style={"description_width": "initial"}),
        n_iter=int_slider(2000, 200, 4000, 100, "iterations"),
        learning_rate=log_slider(0.05, -2.5, -0.5, "learning rate"),
        seed=int_slider(0, 0, 20, 1, "random seed"),
    )

    def compute(family, n_iter, learning_rate, seed):
        return gaussian_vi(problem, n_iter=n_iter, learning_rate=learning_rate,
                           full_rank=(family == "full-rank"), seed=seed)

    def draw(res, frame, family, **_):
        key = "vi-fullrank" if res.full_rank else "vi-meanfield"
        colour = P.COLORS[key]
        mean, cov = res.mean_history[frame], res.cov_history[frame]
        it = res.record_iters[frame]

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))

        # (a) the whole landscape: q starts wide and shrinks onto the valley
        ax = axes[0]
        P.plot_sphere_misfit(ax, problem)
        trail = res.mean_history[: frame + 1]
        ax.plot(trail[:, i], trail[:, j], "-", color=colour, lw=1)
        P.gaussian_ellipse(ax, mean, cov, i, j, colour, label=f"q: 2σ ellipse ({family})")
        ax.plot(mean[i], mean[j], "o", color=colour, ms=5)
        ax.set_title(f"Whole landscape — iteration {it}")
        ax.legend(loc="upper left")

        # (b) zoomed in on the posterior: does q have the right shape?
        ax = axes[1]
        _zoom_background(ax, problem, ref, i, j)
        P.gaussian_ellipse(ax, mean, cov, i, j, colour, label="q: 2σ ellipse")
        ax.plot(mean[i], mean[j], "o", color=colour, ms=5)
        ax.set_title("Zoomed in on the posterior")
        ax.legend(loc="upper left")

        # (c) the ELBO climbing
        ax = axes[2]
        ax.plot(np.arange(len(res.elbo)), res.elbo, color=colour, lw=0.8, alpha=0.6)
        ax.plot(it, res.elbo[it], "o", color=colour, ms=8)
        ax.set_yscale("symlog", linthresh=10)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("ELBO (noisy estimate, up to a constant)")
        ax.set_title("ELBO: higher = q closer to the posterior")
        ax.text(0.98, 0.04, _sd_text(problem, np.sqrt(np.diag(cov)), ref.std(axis=0)),
                transform=ax.transAxes, ha="right", va="bottom", family="monospace", fontsize=8,
                bbox=dict(facecolor="white", edgecolor="#cccccc"))
        fig.tight_layout()

    return Explorer(controls, compute, draw, n_frames=lambda r: len(r.record_iters),
                    auto=False, interval=150)


def compare_gaussian_families(problem, seed=0):
    """Static figure: mean-field vs full-rank q against the MCMC samples."""
    ref = mcmc_reference(problem)
    i, j = P.sphere_view_indices(problem)
    mf = gaussian_vi(problem, full_rank=False, seed=seed)
    fr = gaussian_vi(problem, full_rank=True, seed=seed)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    _zoom_background(ax, problem, ref, i, j)
    P.gaussian_ellipse(ax, mf.mean, mf.cov, i, j, P.COLORS["vi-meanfield"], label=P.LABELS["vi-meanfield"])
    P.gaussian_ellipse(ax, fr.mean, fr.cov, i, j, P.COLORS["vi-fullrank"], label=P.LABELS["vi-fullrank"])
    ax.set_title("2σ ellipses vs MCMC samples")
    ax.legend(loc="upper left")

    ax = axes[1]
    names = problem.param_names
    x = np.arange(len(names))
    w = 0.27
    for k, (key, sd) in enumerate([("mcmc", ref.std(axis=0)), ("vi-meanfield", mf.sd), ("vi-fullrank", fr.sd)]):
        ax.bar(x + (k - 1) * w, sd, width=w * 0.9, color=P.COLORS[key], label=P.LABELS[key])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n} ({u})" for n, u in zip(names, problem.param_units)])
    ax.set_ylabel("Posterior standard deviation")
    ax.set_title("How uncertain is each parameter?")
    ax.legend()
    fig.tight_layout()
    plt.show()
    return dict(mcmc=ref.std(axis=0), mean_field=mf.sd, full_rank=fr.sd)


# ---------------------------------------------------------------------------
# SVGD
# ---------------------------------------------------------------------------
def svgd_explorer(problem):
    """Watch a swarm of particles flow from the prior onto the posterior."""
    ref = mcmc_reference(problem)
    i, j = P.sphere_view_indices(problem)
    colour = P.COLORS["svgd"]

    controls = dict(
        n_particles=int_slider(60, 10, 150, 10, "particles"),
        n_iter=int_slider(800, 100, 1500, 100, "iterations"),
        seed=int_slider(0, 0, 20, 1, "random seed"),
    )

    def compute(n_particles, n_iter, seed):
        return svgd(problem, n_particles=n_particles, n_iter=n_iter, seed=seed)

    def draw(res, frame, **_):
        parts = res.history[frame]
        it = res.record_iters[frame]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

        ax = axes[0]
        P.plot_sphere_misfit(ax, problem)
        ax.plot(parts[:, i], parts[:, j], "o", ms=4, color=colour, mec="white", mew=0.5,
                label="SVGD particles", zorder=5)
        ax.set_title(f"Whole landscape — iteration {it}")
        ax.legend(loc="upper left")

        ax = axes[1]
        _zoom_background(ax, problem, ref, i, j)
        ax.plot(parts[:, i], parts[:, j], "o", ms=5, color=colour, mec="white", mew=0.5,
                label="SVGD particles", zorder=5)
        ax.set_title("Zoomed in on the posterior")
        ax.legend(loc="upper left")

        # every particle is a complete model: show its predicted data
        ax = axes[2]
        preds = np.array([problem.forward_fn(m) for m in parts])
        for d in preds:
            ax.plot(problem.x_obs, d, color=colour, lw=0.6, alpha=0.4)
        P.plot_data(ax, problem, title="Each particle's predicted data")
        ax.plot([], [], color=colour, lw=1, label="SVGD particles")
        ax.legend(loc="upper left")
        ax.text(0.98, 0.96, _sd_text(problem, parts.std(axis=0), ref.std(axis=0)),
                transform=ax.transAxes, ha="right", va="top", family="monospace", fontsize=8,
                bbox=dict(facecolor="white", edgecolor="#cccccc"))
        fig.tight_layout()

    return Explorer(controls, compute, draw, n_frames=lambda r: len(r.record_iters),
                    auto=False, interval=120)
