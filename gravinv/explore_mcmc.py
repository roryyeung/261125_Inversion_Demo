"""Interactive explorers for the MCMC section (Metropolis-Hastings on the sphere).

Public functions
----------------
mcmc_explorer(problem)          watch a Metropolis-Hastings chain walk over the misfit landscape
step_size_comparison(problem)   too-small / about-right / too-large step sizes side by side
reference_posterior(problem)    a long, well-tuned chain: the "reference answer" for later sections
summarise(problem, samples)     print mean, standard deviation and 95% range of each parameter
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

from . import plotting
from .mcmc import autocorrelation, effective_sample_size, metropolis_hastings
from .widgets_base import Explorer, int_slider, log_slider

import ipywidgets as widgets

MCMC_COLOUR = plotting.COLORS["mcmc"]
REJECT_COLOUR = "#8c8c8c"        # neutral grey for rejected proposals


def _start_model(problem):
    """Start every chain at the prior mean - deliberately away from the answer,
    so students can see the chain 'burn in'."""
    return problem.prior_mean.copy()


def _pct(fraction):
    """Acceptance rate as a percentage; one decimal place when it is small."""
    if not np.isfinite(fraction):
        return "–"
    return f"{100 * fraction:.1f}%" if fraction < 0.1 else f"{100 * fraction:.0f}%"


def _frame_schedule(n_steps, n_slow=300, slow_stride=3, n_fast=25):
    """Which chain step to show in each animation frame.

    The first ``n_slow`` steps are shown a few at a time (so you can follow
    individual accept/reject decisions); after that we jump ahead quickly.
    """
    slow = list(range(0, min(n_slow, n_steps) + 1, slow_stride))
    if n_steps > n_slow:
        fast = np.unique(np.geomspace(n_slow, n_steps, n_fast).astype(int)).tolist()
        slow += [k for k in fast if k > slow[-1]]
    if slow[-1] != n_steps:
        slow.append(n_steps)
    return slow


# ---------------------------------------------------------------------------
# 1. The main explorer
# ---------------------------------------------------------------------------
def mcmc_explorer(problem, step_size=3.0, n_steps=3000, proposal="local", seed=0):
    """Run Metropolis-Hastings on the sphere problem and animate the chain.

    Controls: step size (metres), proposal type, chain length, random seed.
    Press **Run**, then ▶ to watch the walker.
    """
    i, j = plotting.sphere_view_indices(problem)

    controls = {
        "step_size": log_slider(step_size, np.log10(0.3), 2, "Step size (m)", step=0.05),
        "proposal": widgets.Dropdown(options=[("local random walk", "local"),
                                              ("global (draw from prior)", "global")],
                                     value=proposal, description="Proposal",
                                     style={"description_width": "initial"}),
        "n_steps": int_slider(n_steps, 500, 20000, 500, "Chain length"),
        "seed": int_slider(seed, 0, 20, 1, "Random seed"),
    }

    def compute(step_size, proposal, n_steps, seed):
        result = metropolis_hastings(problem, m0=_start_model(problem), n_steps=n_steps,
                                     step_size=step_size, proposal=proposal, seed=seed)
        result.schedule = _frame_schedule(n_steps)
        return result

    def draw(result, frame, **values):
        draw_chain(problem, result, result.schedule[frame], i, j)

    return Explorer(controls, compute, draw, n_frames=lambda r: len(r.schedule),
                    auto=False, start_at_end=False, interval=400, frame_label="Frame")


def draw_chain(problem, result, k, i, j, window=300):
    """Draw the chain after ``k`` steps: landscape, histograms and traces."""
    samples = result.samples[: k + 1]
    burn = result.burn_in
    fig = plt.figure(figsize=(13, 8))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.25, 1], width_ratios=[1.35, 1, 1],
                  hspace=0.38, wspace=0.3)

    # -- (a) the walk on the misfit landscape -------------------------------
    ax = fig.add_subplot(gs[0, 0])
    plotting.plot_sphere_misfit(ax, problem)
    if k > window:            # older samples as faint dots
        old = samples[: k - window]
        ax.plot(old[:, i], old[:, j], ".", color=MCMC_COLOUR, ms=2, alpha=0.25)
    lo = max(0, k - window)
    recent = samples[lo:]
    ax.plot(recent[:, i], recent[:, j], "-", color=MCMC_COLOUR, lw=1, alpha=0.9, label="Chain (accepted moves)")
    rejected = result.proposals[lo:k][~result.accepted[lo:k]]
    if len(rejected):
        ax.plot(rejected[:, i], rejected[:, j], "x", color=REJECT_COLOUR, ms=4, mew=1,
                label="Rejected proposals")
    ax.plot(samples[0, i], samples[0, j], "s", color=plotting.COLORS["start"], ms=7, label="Start")
    ax.plot(samples[-1, i], samples[-1, j], "o", color=MCMC_COLOUR, mec="white", mew=1.5, ms=10,
            label="Current model", zorder=6)
    ax.set_title(f"The walk after {k} steps")
    ax.legend(loc="upper left", fontsize=8, frameon=True, framealpha=0.85)

    # -- (b, c) histograms of depth and radius ------------------------------
    post_all = result.samples[burn:]
    for col, p in zip([1, 2], [i, j]):
        axh = fig.add_subplot(gs[0, col])
        lo_p, hi_p = np.percentile(post_all[:, p], [0.5, 99.5])
        pad = 0.15 * (hi_p - lo_p + 1e-9)
        edges = np.linspace(lo_p - pad, hi_p + pad, 40)
        if k > burn + 20:
            axh.hist(samples[burn:, p], bins=edges, color=MCMC_COLOUR, alpha=0.8,
                     label=f"{k - burn} samples after burn-in")
        else:
            axh.text(0.5, 0.5, "still burning in…\n(samples not yet counted)", ha="center",
                     va="center", transform=axh.transAxes, color="#555555")
        if problem.m_true is not None:
            axh.axvline(problem.m_true[p], color=plotting.COLORS["truth"], ls="--", lw=1.5, label="True value")
        axh.set_xlim(edges[0], edges[-1])
        axh.set_xlabel(plotting.axis_label(problem, p))
        axh.set_ylabel("Number of samples")
        axh.set_title(f"Posterior of {problem.param_names[p]}")
        axh.legend(fontsize=8, loc="upper right")

    # -- (d, e, f) trace plots ----------------------------------------------
    steps = np.arange(len(result.samples))
    for p in range(problem.n_params):
        axt = fig.add_subplot(gs[1, p])
        axt.axvspan(0, burn, color="#dddddd", lw=0, label="Burn-in (discarded)")
        axt.plot(steps[: k + 1], samples[:, p], color=MCMC_COLOUR, lw=0.8)
        if problem.m_true is not None:
            axt.axhline(problem.m_true[p], color=plotting.COLORS["truth"], ls="--", lw=1)
        ymin, ymax = result.samples[:, p].min(), result.samples[:, p].max()
        pad = 0.05 * (ymax - ymin + 1e-9)
        axt.set_ylim(ymin - pad, ymax + pad)
        axt.set_xlim(0, len(result.samples) - 1)
        axt.set_xlabel("Step number")
        axt.set_ylabel(plotting.axis_label(problem, p))
        axt.set_title(f"Trace of {problem.param_names[p]}")
        if p == 0:
            axt.legend(fontsize=8, loc="upper right")

    # -- headline numbers ---------------------------------------------------
    acc = result.accepted[:k].mean() if k > 0 else float("nan")
    if k > burn + 50:
        ess = min(effective_sample_size(samples[burn:, p]) for p in range(problem.n_params))
        ess_txt = f"effective sample size ≈ {ess:.0f} (of {k - burn})"
    else:
        ess_txt = "effective sample size: wait until after burn-in"
    fig.suptitle(f"Metropolis-Hastings   |   acceptance rate so far = {_pct(acc)}   |   "
                 f"{ess_txt}   |   forward runs = {k}", fontsize=11)
    return fig


# ---------------------------------------------------------------------------
# 2. Choosing the step size ("Goldilocks")
# ---------------------------------------------------------------------------
def step_size_comparison(problem, step_sizes=(0.5, 3.0, 30.0), n_steps=10000, seed=0, max_lag=400):
    """Three chains with too-small, about-right and too-large steps.

    Top row: trace of depth. Bottom row: autocorrelation of depth - how many
    steps before the chain 'forgets' where it was.
    """
    names = ["Too small", "About right", "Too large"]
    depth = problem.param_names.index("depth")
    fig, axes = plt.subplots(2, len(step_sizes), figsize=(13, 6.5), sharey="row")
    for c, (s, name) in enumerate(zip(step_sizes, names)):
        r = metropolis_hastings(problem, m0=_start_model(problem), n_steps=n_steps,
                                step_size=s, seed=seed)
        post = r.posterior_samples[:, depth]
        ess = effective_sample_size(post)

        ax = axes[0, c]
        ax.axvspan(0, r.burn_in, color="#dddddd", lw=0, label="Burn-in")
        ax.plot(r.samples[:, depth], color=MCMC_COLOUR, lw=0.7)
        if problem.m_true is not None:
            ax.axhline(problem.m_true[depth], color=plotting.COLORS["truth"], ls="--", lw=1, label="True depth")
        ax.set_title(f"{name}: step = {s:g} m\nacceptance {_pct(r.acceptance_rate)},  ESS ≈ {ess:.0f}")
        ax.set_xlabel("Step number")
        if c == 0:
            ax.set_ylabel("depth (m)")
            ax.legend(fontsize=8, loc="upper right")

        ax = axes[1, c]
        rho = autocorrelation(post, max_lag=max_lag)
        ax.plot(rho, color=MCMC_COLOUR)
        ax.axhline(0, color="#999999", lw=1)
        ax.set_ylim(-0.2, 1.05)
        ax.set_xlabel("Lag (steps)")
        if c == 0:
            ax.set_ylabel("Autocorrelation of depth")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. A reference posterior for later sections
# ---------------------------------------------------------------------------
_REFERENCE_CACHE = {}


def reference_posterior(problem, n_steps=25000, step_size=3.0, burn_in=5000, seed=0):
    """A long, well-tuned Metropolis-Hastings chain (cached).

    Returns the post-burn-in samples, shape (n_steps - burn_in + 1, n_params).
    Later sections compare ES-MDA and variational inference against this.
    Takes a couple of seconds the first time; instant afterwards.
    """
    key = (id(problem), n_steps, step_size, burn_in, seed)
    if key not in _REFERENCE_CACHE:
        r = metropolis_hastings(problem, m0=_start_model(problem), n_steps=n_steps,
                                step_size=step_size, burn_in=burn_in, seed=seed)
        _REFERENCE_CACHE[key] = r.posterior_samples
    return _REFERENCE_CACHE[key]


def summarise(problem, samples, label="MCMC"):
    """Print a small table: posterior mean, standard deviation and 95% range."""
    print(f"{label}: {len(samples)} samples")
    print(f"{'parameter':>10} {'true':>8} {'mean':>8} {'std':>7} {'95% range':>20}")
    for p, name in enumerate(problem.param_names):
        lo, hi = np.percentile(samples[:, p], [2.5, 97.5])
        true = f"{problem.m_true[p]:8.1f}" if problem.m_true is not None else " " * 8
        print(f"{name:>10} {true} {samples[:, p].mean():8.1f} {samples[:, p].std():7.1f} "
              f"   [{lo:7.1f}, {hi:7.1f}] {problem.param_units[p]}")
    if problem.n_params >= 2:
        i, j = plotting.sphere_view_indices(problem) if problem.name == "sphere" else (0, 1)
        r = np.corrcoef(samples[:, i], samples[:, j])[0, 1]
        print(f"correlation between {problem.param_names[i]} and {problem.param_names[j]}: {r:+.2f}")
