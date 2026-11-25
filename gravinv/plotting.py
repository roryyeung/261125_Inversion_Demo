"""Shared plotting helpers, so every section of the notebook looks the same.

Colours are fixed per *method* (Okabe-Ito colour-blind-safe palette) and never
re-used for anything else. Black is reserved for the truth / observed data.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
COLORS = {
    "truth": "#000000",
    "data": "#000000",
    "start": "#666666",
    "gradient-descent": "#E69F00",   # orange
    "gauss-newton": "#0072B2",       # blue
    "mcmc": "#009E73",               # green
    "es-mda": "#CC79A7",             # pink
    "vi-meanfield": "#D55E00",       # vermillion
    "vi-fullrank": "#56B4E9",        # sky blue
    "svgd": "#882255",               # wine
    "prior": "#999999",
}

LABELS = {
    "gradient-descent": "Steepest descent",
    "gauss-newton": "Gauss-Newton",
    "mcmc": "MCMC (Metropolis-Hastings)",
    "es-mda": "ES-MDA",
    "vi-meanfield": "VI (mean-field Gaussian)",
    "vi-fullrank": "VI (full-rank Gaussian)",
    "svgd": "SVGD",
    "prior": "Prior",
}

MISFIT_CMAP = "Greys"   # low misfit = light valley; coloured paths sit on top


def setup_style():
    """Call once at the top of the notebook."""
    plt.rcParams.update({
        "figure.dpi": 100,
        "axes.grid": True,
        "grid.color": "#dddddd",
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "legend.frameon": False,
        "lines.linewidth": 2,
    })


def axis_label(problem, i):
    return f"{problem.param_names[i]} ({problem.param_units[i]})"


# ---------------------------------------------------------------------------
# Data space
# ---------------------------------------------------------------------------
def plot_data(ax, problem, predictions=None, show_true=False, title="Gravity profile"):
    """Observed data (with ±1σ error bars) and any number of predicted curves.

    predictions : dict  label -> (d_pred, colour)   or   label -> (d_pred, colour, kwargs)
    """
    ax.errorbar(problem.x_obs, problem.d_obs, yerr=problem.sigma_d, fmt="o", ms=3,
                color=COLORS["data"], ecolor="#888888", elinewidth=1, label="Observed data", zorder=3)
    if show_true and problem.d_true is not None:
        ax.plot(problem.x_obs, problem.d_true, color=COLORS["truth"], lw=1, ls="--", label="Noise-free data")
    for label, spec in (predictions or {}).items():
        d, colour = spec[0], spec[1]
        kw = dict(lw=2)
        if len(spec) > 2:
            kw.update(spec[2])
        ax.plot(problem.x_obs, d, color=colour, label=label, **kw)
    ax.set_xlabel("Distance along profile (m)")
    ax.set_ylabel("Gravity anomaly $g_z$ (mGal)")
    ax.set_title(title)


# ---------------------------------------------------------------------------
# Model space: sphere
# ---------------------------------------------------------------------------
def plot_sphere_section(ax, problem=None, spheres=(), x_range=(-1000, 1000), max_depth=800,
                        show_stations=True, title="Cross-section"):
    """Draw a vertical cross-section with spheres.

    spheres : iterable of dicts with keys x0, depth, radius and optional
              colour, label, alpha, fill.
    """
    ax.axhline(0, color="#8B5A2B", lw=2)
    if show_stations and problem is not None:
        ax.plot(problem.x_obs, np.zeros_like(problem.x_obs), "v", color="k", ms=4,
                label="Gravity stations", clip_on=False)
    for s in spheres:
        colour = s.get("colour", COLORS["truth"])
        circ = Circle((s["x0"], s["depth"]), s["radius"], facecolor=colour if s.get("fill", False) else "none",
                      edgecolor=colour, lw=2, alpha=s.get("alpha", 1.0), label=s.get("label"))
        ax.add_patch(circ)
    ax.set_xlim(*x_range)
    ax.set_ylim(max_depth, -50)          # depth increases downwards
    ax.set_aspect("equal")
    ax.set_xlabel("Distance (m)")
    ax.set_ylabel("Depth (m)")
    ax.set_title(title)


# ---------------------------------------------------------------------------
# Misfit landscapes
# ---------------------------------------------------------------------------
def misfit_grid(problem, i, j, range_i, range_j, n=60, fixed=None):
    """Phi_d evaluated on an n x n grid of parameters i and j.

    All other parameters are held at ``fixed`` (default: the true model),
    so this is a 2-D *slice* through the full misfit landscape.
    Returns (P_i, P_j, Phi) ready for contour plotting.
    """
    base = np.array(problem.m_true if fixed is None else fixed, float)
    pi = np.linspace(*range_i, n)
    pj = np.linspace(*range_j, n)
    phi = np.empty((n, n))
    for a, vj in enumerate(pj):
        for b, vi in enumerate(pi):
            m = base.copy()
            m[i], m[j] = vi, vj
            phi[a, b] = problem.phi_d(m)
    problem.reset_counters()             # grid evaluations shouldn't count towards any method's cost
    P_i, P_j = np.meshgrid(pi, pj)
    return P_i, P_j, phi


def plot_misfit(ax, grid, problem=None, i=None, j=None, show_truth=True, levels=25, colorbar=False):
    """Filled contours of log10(Phi_d) from :func:`misfit_grid`."""
    P_i, P_j, phi = grid
    cs = ax.contourf(P_i, P_j, np.log10(phi), levels=levels, cmap=MISFIT_CMAP)
    ax.contour(P_i, P_j, np.log10(phi), levels=levels, colors="white", linewidths=0.3, alpha=0.6)
    if colorbar:
        plt.colorbar(cs, ax=ax, label=r"$\log_{10}\,\Phi_d$")
    if show_truth and problem is not None and problem.m_true is not None:
        ax.plot(problem.m_true[i], problem.m_true[j], "*", color="white", mec="k", ms=14,
                label="True model", zorder=5)
    if problem is not None:
        ax.set_xlabel(axis_label(problem, i))
        ax.set_ylabel(axis_label(problem, j))
    ax.grid(False)
    return cs


def plot_path(ax, models, i, j, colour, label=None, marker="o", ms=4, lw=1.5):
    """Iteration path of a deterministic method projected on parameters i, j."""
    models = np.asarray(models)
    ax.plot(models[:, i], models[:, j], "-", color=colour, lw=lw, label=label, zorder=4)
    ax.plot(models[:, i], models[:, j], marker, color=colour, ms=ms, zorder=4)
    ax.plot(models[0, i], models[0, j], "s", color=COLORS["start"], ms=7, zorder=5)


def gaussian_ellipse(ax, mean, cov, i, j, colour, n_sigma=2.0, label=None, lw=2, fill=False, alpha=1.0):
    """n-sigma contour of a Gaussian (mean, cov) projected on parameters i, j."""
    c2 = np.asarray(cov)[np.ix_([i, j], [i, j])]
    vals, vecs = np.linalg.eigh(c2)
    angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    w, h = 2 * n_sigma * np.sqrt(np.maximum(vals[::-1], 0))
    e = Ellipse((mean[i], mean[j]), w, h, angle=angle, edgecolor=colour, lw=lw,
                facecolor=colour if fill else "none", alpha=alpha, label=label, zorder=4)
    ax.add_patch(e)
    return e


# ---------------------------------------------------------------------------
# Posterior summaries
# ---------------------------------------------------------------------------
def corner_plot(problem, sample_sets, gaussians=None, bins=40, fig=None, max_points=3000):
    """Simple corner plot: marginal histograms on the diagonal, scatter below.

    sample_sets : dict  key -> samples (n, n_params), key in COLORS (e.g. 'mcmc')
    gaussians   : dict  key -> (mean, cov) drawn as 2σ ellipses / curves
    """
    d = problem.n_params
    if fig is None:
        fig = plt.figure(figsize=(2.6 * d + 1, 2.6 * d))
    axes = fig.subplots(d, d, squeeze=False)
    gaussians = gaussians or {}
    for r in range(d):
        for c in range(d):
            ax = axes[r, c]
            if c > r:
                ax.set_visible(False)
                continue
            if r == c:
                for key, s in sample_sets.items():
                    ax.hist(s[:, r], bins=bins, density=True, histtype="step", lw=1.8,
                            color=COLORS.get(key, "k"), label=LABELS.get(key, key))
                for key, (mu, cov) in gaussians.items():
                    sd = np.sqrt(cov[r, r])
                    x = np.linspace(mu[r] - 4 * sd, mu[r] + 4 * sd, 200)
                    ax.plot(x, np.exp(-0.5 * ((x - mu[r]) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)),
                            color=COLORS.get(key, "k"), lw=1.8, ls="--", label=LABELS.get(key, key))
                if problem.m_true is not None:
                    ax.axvline(problem.m_true[r], color=COLORS["truth"], lw=1, ls=":")
                ax.set_yticks([])
            else:
                for key, s in sample_sets.items():
                    s = s[:: max(1, len(s) // max_points)]
                    ax.plot(s[:, c], s[:, r], ".", ms=1.5, alpha=0.3, color=COLORS.get(key, "k"))
                for key, (mu, cov) in gaussians.items():
                    gaussian_ellipse(ax, mu, cov, c, r, COLORS.get(key, "k"), lw=1.5)
                if problem.m_true is not None:
                    ax.plot(problem.m_true[c], problem.m_true[r], "*", color="k", ms=10)
            if r == d - 1:
                ax.set_xlabel(axis_label(problem, c))
            if c == 0 and r > 0:
                ax.set_ylabel(axis_label(problem, r))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.98, 0.98))
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Model space: basin
# ---------------------------------------------------------------------------
def plot_basin(ax, problem, profiles=None, bands=None, samples=None, show_true=True,
               max_depth=1200, title="Basin cross-section"):
    """Depth-to-basement section.

    profiles : dict label -> (depths, colour)
    bands    : dict label -> (lower, upper, colour)  e.g. mean ± 2σ
    samples  : (depths_array (n, n_cols), colour) a few individual models
    """
    xe = problem.info["x_edges"]

    def steps(h):
        return np.repeat(xe, 2)[1:-1], np.repeat(h, 2)

    if show_true and problem.m_true is not None:      # drawn first so bands/models sit on top
        x, y = steps(problem.m_true)
        ax.fill_between(x, 0, y, color="#E8D8A8", lw=0, label="True basin fill")
        ax.plot(x, y, color=COLORS["truth"], lw=1.5, zorder=3, label="True basement")
    if bands:
        for label, (lo, hi, colour) in bands.items():
            x, l = steps(lo)
            _, u = steps(hi)
            ax.fill_between(x, l, u, color=colour, alpha=0.25, lw=0, label=label)
    if samples is not None:
        arr, colour = samples
        for h in arr:
            x, y = steps(h)
            ax.plot(x, y, color=colour, lw=0.5, alpha=0.3)
    for label, (h, colour) in (profiles or {}).items():
        x, y = steps(h)
        ax.plot(x, y, color=colour, lw=2, label=label)
    ax.plot(problem.x_obs, np.zeros_like(problem.x_obs), "v", color="k", ms=4, clip_on=False)
    ax.set_ylim(max_depth, -20)
    ax.set_xlim(problem.x_obs.min(), problem.x_obs.max())
    ax.set_xlabel("Distance (m)")
    ax.set_ylabel("Depth (m)")
    ax.set_title(title)


# ---------------------------------------------------------------------------
# The standard sphere view shared by all method sections
# ---------------------------------------------------------------------------
SPHERE_VIEW = dict(x="depth", y="radius", x_range=(150.0, 650.0), y_range=(40.0, 320.0))
_GRID_CACHE = {}


def sphere_view_indices(problem):
    """Indices of the (depth, radius) parameters in this sphere problem."""
    return problem.param_names.index(SPHERE_VIEW["x"]), problem.param_names.index(SPHERE_VIEW["y"])


def sphere_misfit_grid(problem, n=70, x_range=None, y_range=None):
    """Cached Phi_d slice in the (depth, radius) plane at the true values of the other parameters.

    Use this in every section so students always look at the same landscape.
    """
    i, j = sphere_view_indices(problem)
    xr = tuple(x_range or SPHERE_VIEW["x_range"])
    yr = tuple(y_range or SPHERE_VIEW["y_range"])
    key = (id(problem), n, xr, yr)
    if key not in _GRID_CACHE:
        _GRID_CACHE[key] = misfit_grid(problem, i, j, xr, yr, n=n)
    return _GRID_CACHE[key]


def plot_sphere_misfit(ax, problem, **kwargs):
    """Draw the standard (depth, radius) misfit slice; returns (i, j) indices for overlays."""
    i, j = sphere_view_indices(problem)
    plot_misfit(ax, sphere_misfit_grid(problem), problem, i, j, **kwargs)
    ax.set_xlim(*SPHERE_VIEW["x_range"])
    ax.set_ylim(*SPHERE_VIEW["y_range"])
    return i, j
