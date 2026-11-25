"""Interactive explorers for the deterministic (gradient-based) inversions.

Sphere (section 03):
    descent_explorer(problem)      steepest descent vs Gauss-Newton, animated
    sensitivity_explorer(problem)  columns of the Jacobian: what each parameter does to the data

Basin (section 09):
    basin_forward_explorer()       change the basin shape, watch the gravity low
    regularisation_explorer(problem)  Tikhonov alpha, roughness type, L-curve
    density_explorer()             invert with the wrong density contrast
"""

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np

from . import deterministic as det
from . import plotting as P
from .problems import make_basin_problem
from .widgets_base import Explorer, int_slider, log_slider, slider

GD, GN = "gradient-descent", "gauss-newton"


# ---------------------------------------------------------------------------
# Section 03: stepping downhill on the sphere problem
# ---------------------------------------------------------------------------
def run_both(problem, start, step_size=20.0, line_search=True, max_iter=300):
    """Run steepest descent and Gauss-Newton from the same starting model."""
    gd = det.gradient_descent(problem, start, step_size=step_size,
                              line_search=line_search, max_iter=max_iter)
    gn = det.gauss_newton(problem, start, line_search=line_search,
                          max_iter=min(max_iter, 50))
    return {GD: gd, GN: gn}


def _frame_of(result, frame):
    """A finished method just sits at its last iteration."""
    return min(frame, len(result.models) - 1)


def draw_descent(problem, results, frame):
    """Three panels: paths on the misfit map, misfit vs iteration, data fit now."""
    fig = plt.figure(figsize=(14, 4.4))
    ax_map, ax_conv, ax_fit = fig.subplots(1, 3, gridspec_kw=dict(width_ratios=[1.05, 1, 1.1]))

    # (a) paths on the standard (depth, radius) slice
    i, j = P.plot_sphere_misfit(ax_map, problem)
    for key, res in results.items():
        k = _frame_of(res, frame)
        P.plot_path(ax_map, res.models[: k + 1], i, j, P.COLORS[key], label=P.LABELS[key], ms=3, lw=1.3)
        ax_map.plot(res.models[k, i], res.models[k, j], "o", ms=9, mfc=P.COLORS[key], mec="white", zorder=6)
    x0_true = problem.m_true[problem.param_names.index("x0")]
    ax_map.set_title(f"Misfit landscape (slice at x0 = {x0_true:.0f} m)")
    ax_map.legend(loc="lower right")

    # (b) misfit against iteration
    for key, res in results.items():
        it = np.arange(len(res.phi_d))
        ax_conv.semilogy(it, res.phi_d, color=P.COLORS[key],
                         label=f"{P.LABELS[key]}: {len(it) - 1} iterations, {res.n_forward} forward runs")
        k = _frame_of(res, frame)
        ax_conv.semilogy(k, res.phi_d[k], "o", color=P.COLORS[key], ms=7)
    ax_conv.axhline(problem.n_data, color="k", ls=":", lw=1, label=f"Φd = N = {problem.n_data} (fits to the noise)")
    ax_conv.axvline(frame, color="#999999", lw=1)
    ax_conv.set_xscale("symlog", linthresh=10)       # linear for the first 10, then logarithmic
    ax_conv.set_xlim(left=0)
    ax_conv.set_xlabel("Iteration (linear to 10, then log scale)")
    ax_conv.set_ylabel("Data misfit Φd")
    ax_conv.set_title("Misfit vs iteration")
    ax_conv.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.9, edgecolor="none")

    # (c) data fit of the current models
    preds = {}
    for key, res in results.items():
        k = _frame_of(res, frame)
        preds[f"{P.LABELS[key]} (iteration {k})"] = (problem.forward(res.models[k]), P.COLORS[key])
    P.plot_data(ax_fit, problem, preds, title="Data fit at this iteration")
    span = problem.d_obs.max() - problem.d_obs.min()       # keep the data in view even if a model is wild
    ax_fit.set_ylim(problem.d_obs.min() - 0.15 * span, problem.d_obs.max() + 0.6 * span)
    ax_fit.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.9, edgecolor="none")
    problem.reset_counters()
    fig.tight_layout()


def descent_explorer(problem, start=(-300.0, 600.0, 260.0)):
    """Steepest descent vs Gauss-Newton from a starting model you choose.

    Press ▶ to watch both methods walk downhill on the misfit landscape.
    """
    controls = {
        "x0": slider(start[0], -900, 900, 10, "start x0 (m)"),
        "depth": slider(start[1], 160, 1000, 10, "start depth (m)"),
        "radius": slider(start[2], 20, 500, 10, "start radius (m)"),
        "step_size": slider(20.0, 1.0, 100.0, 1.0, "descent step (m)"),
        "line_search": widgets.Checkbox(value=True, description="line search (both methods)"),
        "max_iter": int_slider(300, 10, 500, 10, "max iterations"),
    }

    def compute(x0, depth, radius, step_size, line_search, max_iter):
        return run_both(problem, [x0, depth, radius], step_size, line_search, max_iter)

    def draw(results, frame, **_):
        draw_descent(problem, results, frame)

    return Explorer(controls, compute, draw,
                    n_frames=lambda r: max(len(res.models) for res in r.values()),
                    interval=120)


def sensitivity_explorer(problem, delta=10.0):
    """Plot each column of the Jacobian J at a chosen model.

    Column j of J is  ∂g/∂m_j : how the whole gravity profile changes when
    parameter j is nudged. We show it scaled by ``delta`` metres, i.e. "the
    change in the data if this parameter increased by 10 m".
    """
    m0 = problem.m_true
    controls = {name: slider(float(v), lo, hi, 10, f"{name} (m)") for name, v, lo, hi in
                zip(problem.param_names, m0, [-900, 160, 20], [900, 1000, 500])}

    def compute(**vals):
        m = np.array([vals[n] for n in problem.param_names])
        J = problem.jacobian(m)
        problem.reset_counters()
        J_fd, n_runs = det.finite_difference_jacobian(problem, m)
        problem.reset_counters()
        return dict(m=m, J=J, J_fd=J_fd, n_runs=n_runs)

    def draw(res, frame, **_):
        d = problem.n_params
        fig, axes = plt.subplots(1, d, figsize=(4.4 * d, 3.6), sharey=True)
        for k, ax in enumerate(axes):
            name, unit = problem.param_names[k], problem.param_units[k]
            ax.plot(problem.x_obs, delta * res["J"][:, k], color="k", label="analytic")
            ax.plot(problem.x_obs, delta * res["J_fd"][:, k], "o", ms=4, mfc="none", color="#E69F00",
                    label="finite difference")
            ax.axhline(0, color="#999999", lw=0.8)
            ax.set_title(f"+{delta:.0f} {unit} of {name}")
            ax.set_xlabel("Distance along profile (m)")
        axes[0].set_ylabel("Change in $g_z$ (mGal)")
        axes[0].legend(loc="lower left")
        err = np.abs(res["J"] - res["J_fd"]).max() / np.abs(res["J"]).max()
        fig.suptitle(f"Columns of the Jacobian.  Analytic: formula, no extra forward runs.  "
                     f"Finite differences: {res['n_runs']} forward runs (largest difference {100 * err:.1e} %)",
                     fontsize=10)
        fig.tight_layout()

    return Explorer(controls, compute, draw)


# ---------------------------------------------------------------------------
# Section 09: the basin
# ---------------------------------------------------------------------------
def basin_shape(x, max_depth=800.0, centre=-200.0, width=800.0, fault_x=650.0):
    """A simple basin: a Gaussian trough cut off by a steep fault at ``fault_x``."""
    x = np.asarray(x, float)
    trough = max_depth * np.exp(-((x - centre) / width) ** 2)
    fault = 1.0 / (1.0 + np.exp((x - fault_x) / 60.0))
    return 60.0 + trough * fault


def basin_forward_explorer():
    """Change the shape of the basin and its density; watch the gravity low."""
    controls = {
        "max_depth": slider(750, 100, 1500, 25, "max depth (m)"),
        "centre": slider(-200, -1000, 1000, 50, "trough centre (m)"),
        "width": slider(800, 200, 1500, 50, "trough width (m)"),
        "fault_x": slider(650, -1000, 1500, 50, "fault position (m)"),
        "drho": slider(-400, -800, -100, 25, "Δρ (kg/m³)"),
    }

    def compute(max_depth, centre, width, fault_x, drho):
        xe = np.linspace(-1500, 1500, 31)
        xc = 0.5 * (xe[1:] + xe[:-1])
        return make_basin_problem(true_depths=basin_shape(xc, max_depth, centre, width, fault_x), drho=drho)

    def draw(prob, frame, **_):
        fig, (ax_d, ax_m) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True,
                                         gridspec_kw=dict(height_ratios=[1, 1.2]))
        P.plot_data(ax_d, prob, show_true=True, title="Gravity profile across the basin")
        ax_d.legend(loc="lower left")
        ax_d.set_xlabel("")
        P.plot_basin(ax_m, prob, max_depth=1600)
        ax_m.legend(loc="lower left")
        fig.tight_layout()

    return Explorer(controls, compute, draw)


_LCURVE_CACHE = {}
LCURVE_ALPHAS = np.logspace(-7, 0, 29)   # below 1e-7 Gauss-Newton stalls (phi_d is flat) and the curve wiggles


def _setup_regularisation(problem, kind):
    R = det.roughness_matrix(problem.n_params, kind)
    return R, problem.prior_mean


def l_curve_for(problem, kind):
    """Phi_d and Phi_m over a grid of alphas (computed once, then cached).

    We sweep alpha from large (very smooth, easy) to small (rough, hard) and
    start each inversion from the previous answer ("continuation"), so every
    point on the curve is properly converged.
    """
    key = (id(problem), kind)
    if key not in _LCURVE_CACHE:
        R, m_ref = _setup_regularisation(problem, kind)
        phid, phim = np.empty(len(LCURVE_ALPHAS)), np.empty(len(LCURVE_ALPHAS))
        m = problem.prior_mean.copy()
        for k in range(len(LCURVE_ALPHAS) - 1, -1, -1):          # largest alpha first
            res = det.gauss_newton(problem, m, alpha=LCURVE_ALPHAS[k], R=R, m_ref=m_ref, max_iter=30)
            m = res.m
            phid[k], phim[k] = res.phi_d[-1], res.phi_m[-1]
        problem.reset_counters()
        _LCURVE_CACHE[key] = (phid, phim)
    return _LCURVE_CACHE[key]


def invert_basin(problem, alpha, kind="smooth", max_iter=100):
    """Gauss-Newton with Tikhonov regularisation, starting from a flat 400 m basin."""
    R, m_ref = _setup_regularisation(problem, kind)
    return det.gauss_newton(problem, problem.prior_mean, alpha=alpha, R=R, m_ref=m_ref,
                            max_iter=max_iter)


def regularisation_explorer(problem):
    """Choose alpha and the kind of regularisation; watch Gauss-Newton and the L-curve."""
    controls = {
        "alpha": log_slider(1e-3, -8, 0, "α (regularisation weight)"),
        "kind": widgets.Dropdown(options=[("smoothness (first differences)", "smooth"),
                                          ("damping (stay near 400 m)", "damping")],
                                 value="smooth", description="R:"),
    }

    def compute(alpha, kind):
        res = invert_basin(problem, alpha, kind)
        return dict(res=res, lcurve=l_curve_for(problem, kind))

    def draw(out, frame, alpha, kind):
        res = out["res"]
        k = min(frame, len(res.models) - 1)
        m = res.models[k]
        fig = plt.figure(figsize=(14, 6.5))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.6, 1])
        ax_m = fig.add_subplot(gs[0, 0])
        ax_d = fig.add_subplot(gs[1, 0])
        ax_l = fig.add_subplot(gs[:, 1])

        P.plot_basin(ax_m, problem, profiles={f"Gauss-Newton, iteration {k}": (m, P.COLORS[GN])},
                     title=f"Recovered basin (α = {alpha:.2g}, {len(res.models) - 1} iterations)")
        ax_m.legend(loc="lower left")
        P.plot_data(ax_d, problem, {"Predicted": (problem.forward(m), P.COLORS[GN])},
                    title=f"Data fit: Φd = {res.phi_d[k]:.1f}   (N = {problem.n_data})")
        ax_d.legend(loc="lower left")

        phid, phim = out["lcurve"]
        ax_l.loglog(phid, phim, "-", color="#999999", lw=1.5, zorder=1)
        ax_l.scatter(phid, phim, c=np.log10(LCURVE_ALPHAS), cmap="Greys", s=25, edgecolor="#666666",
                     lw=0.5, zorder=2)
        for a, x, y in zip(LCURVE_ALPHAS[8::8], phid[8::8], phim[8::8]):     # label α = 1e-6 ... 1
            ax_l.annotate(f"α={a:.0e}", (x, y), textcoords="offset points", xytext=(6, 4), fontsize=8)
        ax_l.loglog(res.phi_d[-1], max(res.phi_m[-1], 1e-12), "o", ms=12, color=P.COLORS[GN],
                    mec="white", zorder=3, label="your α")
        ax_l.axvline(problem.n_data, color="k", ls=":", lw=1, label="Φd = N (discrepancy principle)")
        ax_l.set_xlabel("Data misfit Φd  (fit to data →  worse)")
        ax_l.set_ylabel("Model roughness Φm  (simplicity → worse)" if kind == "smooth"
                        else "Model size Φm (distance from 400 m)")
        ax_l.set_title("L-curve")
        ax_l.legend(loc="upper right")
        problem.reset_counters()
        fig.tight_layout()

    return Explorer(controls, compute, draw, n_frames=lambda o: len(o["res"].models),
                    start_at_end=True, interval=400)


def density_explorer(alpha=1e-4, **basin_kwargs):
    """Invert the same data assuming different density contrasts."""
    true_drho = make_basin_problem(**basin_kwargs).info["drho"]
    controls = {"assumed_drho": slider(true_drho, -800, -200, 25, "assumed Δρ (kg/m³)")}

    def compute(assumed_drho):
        prob = make_basin_problem(assumed_drho=assumed_drho, **basin_kwargs)
        return prob, invert_basin(prob, alpha)

    def draw(out, frame, assumed_drho):
        prob, res = out
        fig, (ax_m, ax_d) = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw=dict(width_ratios=[1.4, 1]))
        P.plot_basin(ax_m, prob, profiles={f"Recovered with Δρ = {assumed_drho:.0f}": (res.m, P.COLORS[GN])},
                     max_depth=1600,
                     title=f"True Δρ = {true_drho:.0f} kg/m³, assumed Δρ = {assumed_drho:.0f} kg/m³")
        ax_m.legend(loc="lower left")
        P.plot_data(ax_d, prob, {"Predicted": (prob.forward(res.m), P.COLORS[GN])},
                    title=f"Data fit: Φd = {res.phi_d[-1]:.1f}  (N = {prob.n_data})")
        ax_d.legend(loc="lower left")
        prob.reset_counters()
        fig.tight_layout()

    return Explorer(controls, compute, draw)
