"""Interactive explorers for the ES-MDA section of the notebook.

    esmda_explorer(problem)        - watch a crowd of models being nudged
                                     towards the data, one assimilation at a time
    assimilation_study(problem)    - how the answer depends on the number of
                                     assimilations and on the ensemble size
    mcmc_reference(problem)        - a long MCMC run used as the "right answer"
"""

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np

from . import plotting
from .esmda import es_mda
from .mcmc import metropolis_hastings
from .widgets_base import Explorer, int_slider

COLOUR = plotting.COLORS["es-mda"]
MCMC_COLOUR = plotting.COLORS["mcmc"]

#: A zoomed-out window, big enough to see the prior ensemble.
WIDE_VIEW = dict(x_range=(0.0, 1300.0), y_range=(0.0, 650.0))

_MCMC_CACHE = {}


# ---------------------------------------------------------------------------
# Reference answer
# ---------------------------------------------------------------------------
def mcmc_reference(problem, n_steps=20000, step_size=3.0, seed=0):
    """Posterior samples from a long Metropolis-Hastings run (cached).

    We treat this as the "right answer" to judge ES-MDA against.
    """
    key = (id(problem), n_steps, step_size, seed)
    if key not in _MCMC_CACHE:
        result = metropolis_hastings(problem, n_steps=n_steps, step_size=step_size, seed=seed)
        _MCMC_CACHE[key] = result.posterior_samples
        problem.reset_counters()
    return _MCMC_CACHE[key]


# ---------------------------------------------------------------------------
# Explorer
# ---------------------------------------------------------------------------
def esmda_explorer(problem, n_ensemble=100, n_assimilations=16, seed=0):
    """Sliders for ensemble size, number of assimilations and random seed.

    Press ▶ to step through the assimilations: frame 0 is the prior ensemble,
    frame k is the ensemble after k updates.
    """
    reference = mcmc_reference(problem)

    controls = {
        "n_ensemble": int_slider(n_ensemble, 5, 300, 5, "Ensemble size $N_e$"),
        "n_assimilations": widgets.Dropdown(options=[1, 2, 4, 8, 16, 32], value=n_assimilations,
                                            description="Assimilations $N_a$",
                                            style={"description_width": "initial"}),
        "seed": int_slider(seed, 0, 20, 1, "Random seed"),
        "wide_view": widgets.Checkbox(value=True, description="Zoomed-out view"),
    }

    def compute(n_ensemble, n_assimilations, seed, wide_view):
        return es_mda(problem, n_ensemble=n_ensemble, n_assimilations=n_assimilations, seed=seed)

    def draw(result, frame, n_ensemble, n_assimilations, seed, wide_view):
        draw_esmda_frame(problem, result, frame, reference, wide_view=wide_view)

    return Explorer(controls, compute, draw, n_frames=lambda r: len(r.ensembles),
                    auto=True, start_at_end=False, interval=700, frame_label="Assimilation step")


def draw_esmda_frame(problem, result, frame, reference=None, wide_view=True):
    """Four panels: ensemble on the misfit map, predicted data, depth and radius histograms."""
    i, j = plotting.sphere_view_indices(problem)
    ensemble = result.ensembles[frame]
    predictions = result.predictions[frame]
    n_e = len(ensemble)
    n_a = len(result.alphas)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    ax_map, ax_data, ax_depth, ax_radius = axes.ravel()

    # (a) the crowd of models on the misfit landscape ------------------------
    if wide_view:
        grid = plotting.sphere_misfit_grid(problem, **WIDE_VIEW)
        plotting.plot_misfit(ax_map, grid, problem, i, j)
        ax_map.set_xlim(*WIDE_VIEW["x_range"]); ax_map.set_ylim(*WIDE_VIEW["y_range"])
    else:
        plotting.plot_sphere_misfit(ax_map, problem)
    if frame > 0:
        previous = result.ensembles[frame - 1]
        for old, new in zip(previous, ensemble):              # each member's nudge
            ax_map.plot([old[i], new[i]], [old[j], new[j]], "-", color=COLOUR, lw=0.5, alpha=0.4)
        ax_map.plot(previous[:, i], previous[:, j], "o", ms=3, mfc="none", mec=COLOUR, alpha=0.35,
                    label="Previous step")
    ax_map.plot(ensemble[:, i], ensemble[:, j], "o", ms=4, color=COLOUR, mec="white", mew=0.5,
                label="Ensemble members", zorder=5)
    if reference is not None:
        plotting.gaussian_ellipse(ax_map, reference.mean(0), np.cov(reference.T), i, j,
                                  MCMC_COLOUR, label="MCMC 95% region", lw=2)
    x_lo, x_hi = ax_map.get_xlim(); y_lo, y_hi = ax_map.get_ylim()
    outside = np.sum((ensemble[:, i] < x_lo) | (ensemble[:, i] > x_hi) |
                     (ensemble[:, j] < y_lo) | (ensemble[:, j] > y_hi))
    if outside:
        ax_map.text(0.02, 0.02, f"{outside} members outside this window", transform=ax_map.transAxes,
                    fontsize=8, color="k", bbox=dict(fc="white", ec="none", alpha=0.8))
    if frame == 0:
        ax_map.set_title("Prior ensemble (before any data)")
    else:
        ax_map.set_title(f"After assimilation {frame} of {n_a}   (α = {result.alphas[frame - 1]:g})")
    ax_map.legend(loc="upper left", fontsize=8, frameon=True)

    # (b) what each member predicts --------------------------------------------
    for d in predictions:
        ax_data.plot(problem.x_obs, d, color=COLOUR, lw=0.7, alpha=0.25)
    ax_data.plot([], [], color=COLOUR, lw=1, label=f"Ensemble predictions ({n_e})")
    plotting.plot_data(ax_data, problem, title="What each member predicts")
    top = 3.0 * problem.d_obs.max()
    ax_data.set_ylim(-0.1 * top, top)
    ax_data.legend(loc="upper right", fontsize=8)

    # (c, d) marginal histograms of depth and radius ---------------------------
    for ax, k in ((ax_depth, i), (ax_radius, j)):
        _histogram_panel(ax, problem, ensemble[:, k], None if reference is None else reference[:, k], k)

    n_runs = n_e * (frame + 1)
    fig.suptitle(f"ES-MDA with $N_e$ = {n_e} members and $N_a$ = {n_a} assimilations — "
                 f"forward runs so far: {n_e} × {frame + 1} = {n_runs}", fontsize=12)
    fig.tight_layout()
    return fig


def _histogram_panel(ax, problem, values, reference, k):
    """Ensemble histogram vs MCMC reference for one parameter."""
    name = plotting.axis_label(problem, k)
    centres = [values.mean()]
    widths = [3 * values.std() + 1e-9]
    if reference is not None:
        centres.append(reference.mean()); widths.append(5 * reference.std())
    lo = max(min(c - w for c, w in zip(centres, widths)), problem.lower[k])
    hi = min(max(c + w for c, w in zip(centres, widths)), problem.upper[k])
    bins = np.linspace(lo, hi, 40)

    # Each histogram is scaled so its tallest bar has height 1: a broad
    # ensemble and a narrow MCMC posterior are then both visible.
    counts, _ = np.histogram(values, bins=bins)
    ax.stairs(counts / max(counts.max(), 1), bins, fill=True, color=COLOUR, alpha=0.5,
              label="ES-MDA ensemble")
    text = f"ES-MDA: {values.mean():.1f} ± {values.std():.1f} m"
    if reference is not None:
        ref_counts, _ = np.histogram(reference, bins=bins)
        ax.stairs(ref_counts / max(ref_counts.max(), 1), bins, lw=2, color=MCMC_COLOUR,
                  label="MCMC reference")
        text += f"\nMCMC:   {reference.mean():.1f} ± {reference.std():.1f} m"
    if problem.m_true is not None:
        ax.axvline(problem.m_true[k], color="k", ls=":", lw=1.5, label="True value")
    ax.text(0.02, 0.97, text, transform=ax.transAxes, va="top", fontsize=9, family="monospace",
            bbox=dict(fc="white", ec="none", alpha=0.8))
    ax.set_xlabel(name)
    ax.set_ylim(0, 1.15)
    ax.set_yticks([])
    ax.set_ylabel("Relative frequency\n(each scaled to its peak)")
    ax.set_title(f"Spread of {problem.param_names[k]} (mean ± standard deviation)")
    ax.legend(loc="upper right", fontsize=8)


# ---------------------------------------------------------------------------
# How many assimilations? How big an ensemble?
# ---------------------------------------------------------------------------
def assimilation_study(problem, ensemble_sizes=(10, 50, 200), assimilations=(1, 2, 4, 8, 16, 32),
                       n_seeds=5):
    """Plot the ES-MDA estimate of depth (mean and spread) against N_a.

    Each point is the median over ``n_seeds`` random seeds; the shaded band is
    the MCMC answer. Returns the figure.
    """
    reference = mcmc_reference(problem)
    k = problem.param_names.index("depth")
    ref_mean, ref_sd = reference[:, k].mean(), reference[:, k].std()

    fig, (ax_mean, ax_sd) = plt.subplots(1, 2, figsize=(12, 4.5))
    shades = np.linspace(0.45, 1.0, len(ensemble_sizes))
    line_styles = [":", "--", "-", "-."]
    for n_e, shade, ls in zip(ensemble_sizes, shades, line_styles * 3):
        means, sds = [], []
        for n_a in assimilations:
            runs = [es_mda(problem, n_ensemble=n_e, n_assimilations=n_a, seed=s).final[:, k]
                    for s in range(n_seeds)]
            means.append(np.median([r.mean() for r in runs]))
            sds.append(np.median([r.std() for r in runs]))
        style = dict(color=COLOUR, alpha=shade, marker="o", ls=ls, label=f"$N_e$ = {n_e}")
        ax_mean.plot(assimilations, means, **style)
        ax_sd.plot(assimilations, sds, **style)
    problem.reset_counters()

    ax_mean.axhspan(ref_mean - ref_sd, ref_mean + ref_sd, color=MCMC_COLOUR, alpha=0.2,
                    label="MCMC mean ± 1 sd")
    ax_mean.axhline(problem.m_true[k], color="k", ls=":", label="True depth")
    ax_sd.axhline(ref_sd, color=MCMC_COLOUR, lw=2, label="MCMC standard deviation")
    for ax in (ax_mean, ax_sd):
        ax.set_xscale("log", base=2)
        ax.set_xticks(assimilations)
        ax.set_xticklabels([str(a) for a in assimilations])
        ax.set_xlabel("Number of assimilations $N_a$")
        ax.legend(fontsize=8)
    ax_mean.set_ylabel("Estimated depth (m)")
    ax_mean.set_title("Ensemble mean of depth")
    ax_sd.set_yscale("log")
    ax_sd.set_ylabel("Standard deviation of depth (m)")
    ax_sd.set_title("Ensemble spread of depth (our uncertainty)")
    fig.suptitle(f"ES-MDA vs number of assimilations (median over {n_seeds} seeds)", fontsize=12)
    fig.tight_layout()
    return fig
