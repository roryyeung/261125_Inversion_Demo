"""Interactive explorers for the first two notebook sections.

* Section 1 - the forward problem: gravity of a buried sphere, and why
  different spheres can give the same data (non-uniqueness).
* Section 2 - inversion with one unknown (depth) and two unknowns
  (depth, radius): misfit curves and surfaces, grid search, Newton-Raphson
  in 1-D, and a first look at a Bayesian posterior.

Every explorer returns a :class:`gravinv.widgets_base.Explorer`; just put it
as the last line of a notebook cell to display it.
"""

import time

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display

from . import forward, plotting, problems
from .plotting import COLORS
from .widgets_base import Explorer, int_slider, slider

import ipywidgets as widgets

X_PROFILE = np.linspace(-1000.0, 1000.0, 201)   # a smooth profile for drawing curves
GUESS = "#444444"   # neutral dark grey for "your model" (method colours are reserved for methods)


# ===========================================================================
# Section 1: the forward problem
# ===========================================================================
def forward_explorer():
    """Sliders for a sphere's position, depth, radius and density contrast.

    Shows the gravity profile it produces and a cross-section. A second
    "twin" sphere with the *same mass* but a different radius can be
    switched on to show that it produces exactly the same data.
    """
    truth = problems.SPHERE_TRUE
    controls = dict(
        x0=slider(truth["x0"], -600, 600, 10, "x₀ position (m)"),
        depth=slider(truth["depth"], 100, 800, 10, "depth to centre (m)"),
        radius=slider(truth["radius"], 20, 300, 5, "radius R (m)"),
        drho=slider(truth["drho"], 50, 2000, 25, "density contrast Δρ (kg/m³)"),
        noise=slider(0.0, 0.0, 0.1, 0.005, "data noise σ (mGal)"),
        twin=widgets.Checkbox(value=False, description="show a twin sphere with the same mass"),
        twin_radius=slider(80.0, 20, 300, 5, "twin radius (m)"),
    )
    noise_draws = np.random.default_rng(0).standard_normal(41)   # same "random" noise every time

    def compute(x0, depth, radius, drho, noise, twin, twin_radius):
        g = forward.sphere_gz(X_PROFILE, x0, depth, drho, radius)
        x_st = np.linspace(-1000, 1000, 41)
        d_obs = forward.sphere_gz(x_st, x0, depth, drho, radius) + noise * noise_draws
        mass = 4.0 / 3.0 * np.pi * radius**3 * drho
        # the twin has the same mass: R^3 * drho is unchanged
        twin_drho = drho * (radius / twin_radius) ** 3
        g_twin = forward.sphere_gz(X_PROFILE, x0, depth, twin_drho, twin_radius)
        return dict(g=g, x_st=x_st, d_obs=d_obs, mass=mass, twin_drho=twin_drho, g_twin=g_twin)

    def draw(r, frame, x0, depth, radius, drho, noise, twin, twin_radius):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7.5), height_ratios=[1, 1.1])
        ax1.plot(X_PROFILE, r["g"], color=COLORS["truth"], label="Sphere")
        if noise > 0:
            ax1.errorbar(r["x_st"], r["d_obs"], yerr=noise, fmt="o", ms=3, color=COLORS["data"],
                         ecolor="#888888", elinewidth=1, label="Noisy measurements")
        if twin:
            ax1.plot(X_PROFILE, r["g_twin"], color=COLORS["start"], ls="--", lw=2.5,
                     label=f"Twin (R = {twin_radius:.0f} m, Δρ = {r['twin_drho']:.0f} kg/m³)")
        ax1.set_xlim(-1000, 1000)
        ax1.set_xlabel("Distance along profile (m)")
        ax1.set_ylabel("Gravity anomaly $g_z$ (mGal)")
        ax1.set_title(f"Peak anomaly {r['g'].max():.3f} mGal   ·   excess mass {r['mass']:.2e} kg")
        ax1.legend(loc="upper right")

        spheres = [dict(x0=x0, depth=depth, radius=radius, colour=COLORS["truth"], label="Sphere")]
        if twin:
            spheres.append(dict(x0=x0, depth=depth, radius=twin_radius, colour=COLORS["start"],
                                label="Twin sphere"))
        plotting.plot_sphere_section(ax2, None, spheres, max_depth=1100, show_stations=False)
        ax2.plot(r["x_st"], np.zeros_like(r["x_st"]), "v", color="k", ms=4, clip_on=False,
                 label="Gravity stations")
        if radius >= depth or (twin and twin_radius >= depth):
            ax2.text(0.02, 0.05, "⚠ a sphere sticks out of the ground - not physical!",
                     transform=ax2.transAxes, color="#D55E00")
        ax2.legend(loc="lower right")
        fig.tight_layout()

    return Explorer(controls, compute, draw)


# ===========================================================================
# Section 2a: one unknown (depth)
# ===========================================================================
def misfit_curve(problem, depths):
    """Phi_d for each trial depth (all other parameters fixed at their true values)."""
    phi = np.array([problem.phi_d(np.array([z])) for z in depths])
    problem.reset_counters()
    return phi


def misfit_1d_explorer(problem, z_range=(160.0, 900.0)):
    """'Be the inversion algorithm': guess a depth, see the data fit and the misfit.

    Left: observed data and the prediction for your guess.
    Right: the misfit curve Phi_d(depth), with your guess marked.
    """
    z_curve = np.linspace(*z_range, 300)
    phi_curve = misfit_curve(problem, z_curve)
    n = problem.n_data
    controls = dict(depth=slider(500.0, z_range[0], z_range[1], 5, "your guess: depth (m)"))

    def compute(depth):
        d_pred = problem.forward(np.array([depth]))
        return dict(d_pred=d_pred, phi=problem.phi_d(np.array([depth]), d_pred))

    def draw(r, frame, depth):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
        plotting.plot_data(ax1, problem, {f"Prediction (depth = {depth:.0f} m)": (r["d_pred"], GUESS)})
        ax1.legend(loc="upper left")

        ax2.semilogy(z_curve, phi_curve, color=COLORS["truth"], lw=1.5, label=r"$\Phi_d$(depth)")
        ax2.axhline(n, color="#888888", ls="--", lw=1, label=rf"$\Phi_d = N = {n}$ (fits to noise level)")
        ax2.plot(depth, r["phi"], "o", ms=10, color=GUESS, label="Your guess")
        ax2.set_xlabel("depth (m)")
        ax2.set_ylabel(r"Data misfit $\Phi_d$ (log scale)")
        ax2.set_title(rf"$\Phi_d$ = {r['phi']:.1f}     $\Phi_d / N$ = {r['phi'] / n:.2f}")
        ax2.legend(loc="upper right")
        fig.tight_layout()

    return Explorer(controls, compute, draw)


def grid_search_1d(problem, n_points, z_range=(160.0, 900.0)):
    """Try n evenly spaced depths and keep the one with the smallest misfit."""
    problem.reset_counters()
    z_try = np.linspace(*z_range, n_points)
    phi_try = np.array([problem.phi_d(np.array([z])) for z in z_try])
    best = int(np.argmin(phi_try))
    return dict(z=z_try, phi=phi_try, z_best=z_try[best], phi_best=phi_try[best],
                n_forward=problem.n_forward)


def grid_search_1d_explorer(problem, z_range=(160.0, 900.0)):
    """Grid search: how many trial depths do we need to pin the depth down?"""
    z_curve = np.linspace(*z_range, 300)
    phi_curve = misfit_curve(problem, z_curve)
    controls = dict(n_points=int_slider(8, 3, 200, 1, "number of trial depths"))

    def compute(n_points):
        return grid_search_1d(problem, n_points, z_range)

    def draw(r, frame, n_points):
        fig, ax = plt.subplots(figsize=(8, 3.8))
        ax.semilogy(z_curve, phi_curve, color="#bbbbbb", lw=1.5, label=r"True $\Phi_d$ curve")
        ax.semilogy(r["z"], r["phi"], "o", color=COLORS["truth"], ms=4, label="Trial depths")
        ax.semilogy(r["z_best"], r["phi_best"], "*", color="white", mec="k", ms=18,
                    label=f"Best trial: {r['z_best']:.1f} m")
        spacing = r["z"][1] - r["z"][0]
        ax.set_title(f"{r['n_forward']} forward runs · grid spacing {spacing:.1f} m "
                     f"(so the answer is only known to about ±{spacing / 2:.1f} m)")
        ax.set_xlabel("depth (m)")
        ax.set_ylabel(r"$\Phi_d$ (log scale)")
        ax.legend(loc="upper right")
        fig.tight_layout()

    return Explorer(controls, compute, draw)


# ---------------------------------------------------------------------------
# Newton-Raphson in one dimension
# ---------------------------------------------------------------------------
def phi_derivatives(problem, z, h=0.5):
    """Phi_d and its first two derivatives at depth z, by finite differences.

        Phi'(z)  ~ [Phi(z+h) - Phi(z-h)] / (2h)
        Phi''(z) ~ [Phi(z+h) - 2 Phi(z) + Phi(z-h)] / h^2

    (3 forward runs: at z-h, z and z+h; h = 0.5 m.)
    """
    f_minus = problem.phi_d(np.array([z - h]))
    f_0 = problem.phi_d(np.array([z]))
    f_plus = problem.phi_d(np.array([z + h]))
    return f_0, (f_plus - f_minus) / (2 * h), (f_plus - 2 * f_0 + f_minus) / h**2


def newton_raphson_1d(problem, z0, max_iter=10, tol=0.01, z_max=3000.0):
    """Newton-Raphson on dPhi/dz = 0:   z_{k+1} = z_k - Phi'(z_k) / Phi''(z_k).

    Stops when the step is smaller than ``tol`` metres, or when the iterate
    runs off beyond ``z_max`` (the method has failed).
    Returns a dict of arrays: z, phi, dphi, d2phi for every iterate.
    """
    problem.reset_counters()
    z = float(z0)
    zs, phis, d1s, d2s = [], [], [], []
    for _ in range(max_iter + 1):
        f, d1, d2 = phi_derivatives(problem, z)
        zs.append(z); phis.append(f); d1s.append(d1); d2s.append(d2)
        if len(zs) > 1 and abs(zs[-1] - zs[-2]) < tol:
            break
        if not (problem.lower[0] < z < z_max) or d2 == 0:
            break
        z = z - d1 / d2
    return dict(z=np.array(zs), phi=np.array(phis), dphi=np.array(d1s), d2phi=np.array(d2s),
                n_forward=problem.n_forward)


def newton_1d_explorer(problem, z_range=(160.0, 1500.0)):
    """Animate Newton-Raphson: follow the tangent of Phi'(z) down to zero.

    Top: the misfit curve with the iterates. Bottom: the slope Phi'(z); at each
    iterate we draw its tangent line, and where that line crosses zero is the
    next iterate. The shaded band is where Phi'' < 0 (the curve bends the wrong
    way) - start there and Newton-Raphson heads off in the wrong direction.
    """
    z_curve = np.linspace(*z_range, 400)
    derivs = np.array([phi_derivatives(problem, z) for z in z_curve])
    problem.reset_counters()
    phi_c, d1_c, d2_c = derivs[:, 0], derivs[:, 1], derivs[:, 2]
    concave = d2_c < 0
    controls = dict(z0=slider(250.0, 170.0, 1200.0, 10, "starting depth z₀ (m)"))

    def compute(z0):
        return newton_raphson_1d(problem, z0)

    def draw(r, frame, z0):
        zs = r["z"][: frame + 1]
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
        for ax in (ax1, ax2):
            ax.fill_between(z_curve, 0, 1, where=concave, transform=ax.get_xaxis_transform(),
                            color="#D55E00", alpha=0.08, lw=0)
        ax1.semilogy(z_curve, phi_c, color=COLORS["truth"], lw=1.5, label=r"$\Phi_d(z)$")
        ax1.semilogy(zs, r["phi"][: frame + 1], "o-", color=COLORS["gauss-newton"], ms=6, lw=1,
                     label="Newton-Raphson iterates")
        ax1.set_ylabel(r"$\Phi_d$ (log scale)")
        ax1.legend(loc="upper right")

        ax2.plot(z_curve, d1_c, color=COLORS["truth"], lw=1.5, label=r"slope $\Phi_d'(z)$")
        ax2.axhline(0, color="#888888", lw=1)
        ax2.plot(zs, r["dphi"][: frame + 1], "o", color=COLORS["gauss-newton"], ms=6)
        # tangent at the current iterate, extended to where it crosses zero
        zk, f1, f2 = r["z"][frame], r["dphi"][frame], r["d2phi"][frame]
        if f2 != 0:
            z_next = zk - f1 / f2
            zt = np.linspace(min(zk, z_next) - 30, max(zk, z_next) + 30, 50)
            ax2.plot(zt, f1 + f2 * (zt - zk), "--", color=COLORS["gauss-newton"], lw=1.5,
                     label="tangent → next iterate")
            ax2.plot(z_next, 0, "x", color=COLORS["gauss-newton"], ms=10, mew=2)
        # zoom the vertical axis on the iterates seen so far, so the tangents are visible
        visible = np.abs(r["dphi"][: frame + 1][r["z"][: frame + 1] < z_range[1]])
        y_max = 1.5 * max(visible.max() if visible.size else 0.0, 12.0)
        ax2.set_ylim(-y_max, y_max)
        ax2.set_xlim(*z_range)
        ax2.set_xlabel("depth z (m)")
        ax2.set_ylabel(r"$\Phi_d'(z)$  (per m)")
        ax2.legend(loc="lower right")

        status = f"iteration {frame}: z = {zk:.1f} m"
        if r["z"][-1] > z_range[1] or r["z"][-1] >= 3000:
            status += f"   ·   ⚠ diverging - final iterate {r['z'][-1]:.0f} m (off the plot)"
        elif frame == len(r["z"]) - 1:
            status += f"   ·   ✓ converged ({r['n_forward']} forward runs)"
        ax1.set_title(status + "\nshaded: $\\Phi_d'' < 0$ (curve bends the wrong way)")
        fig.tight_layout()

    return Explorer(controls, compute, draw, n_frames=lambda r: len(r["z"]),
                    frame_label="Iteration", interval=700)


# ---------------------------------------------------------------------------
# A first look at Bayes: the posterior for depth
# ---------------------------------------------------------------------------
def posterior_1d(problem, z_grid):
    """p(z | d) on a grid, for a flat prior: p ∝ exp(-Phi_d / 2), normalised to integrate to 1."""
    phi = misfit_curve(problem, z_grid)
    unnorm = np.exp(-0.5 * (phi - phi.min()))       # subtract the minimum to avoid underflow
    dz = z_grid[1] - z_grid[0]
    return unnorm / (unnorm.sum() * dz)


def posterior_1d_explorer(z_range=(200.0, 420.0)):
    """How does the uncertainty in depth depend on the noise in the data?"""
    z_grid = np.linspace(*z_range, 600)
    dz = z_grid[1] - z_grid[0]
    controls = dict(noise=slider(0.02, 0.002, 0.1, 0.002, "data noise σ (mGal)"))

    def compute(noise):
        prob = problems.make_sphere_problem(unknowns=("depth",), noise=noise)
        post = posterior_1d(prob, z_grid)
        mean = (z_grid * post).sum() * dz
        sd = np.sqrt((((z_grid - mean) ** 2) * post).sum() * dz)
        return dict(problem=prob, post=post, mean=mean, sd=sd)

    def draw(r, frame, noise):
        prob = r["problem"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
        plotting.plot_data(ax1, prob, {"Best-fitting depth":
                                       (prob.forward(np.array([z_grid[np.argmax(r['post'])]])),
                                        GUESS)}, title="Data (noise level from the slider)")
        ax1.legend(loc="upper left")
        ax2.fill_between(z_grid, r["post"], color=GUESS, alpha=0.2, lw=0)
        ax2.plot(z_grid, r["post"], color=GUESS, label="Posterior $p(z\\,|\\,d)$")
        ax2.axvline(prob.m_true[0], color=COLORS["truth"], ls=":", label="True depth")
        ax2.set_xlabel("depth (m)")
        ax2.set_ylabel("probability density (per m)")
        ax2.set_title(f"depth = {r['mean']:.1f} ± {r['sd']:.1f} m  (mean ± 1 standard deviation)")
        ax2.legend(loc="upper right")
        fig.tight_layout()

    return Explorer(controls, compute, draw)


# ===========================================================================
# Section 2b: two unknowns (depth, radius)
# ===========================================================================
def misfit_2d_explorer(problem):
    """Place a model (depth, radius) by hand on the misfit surface.

    Left: the misfit landscape Phi_d(depth, radius), your model, and (optional)
    the best point of a coarse grid search. Right: data fit and cross-section.
    """
    i, j = plotting.sphere_view_indices(problem)
    controls = dict(
        depth=slider(450.0, 160.0, 640.0, 5, "depth (m)"),
        radius=slider(200.0, 45.0, 315.0, 5, "radius (m)"),
        show_grid=widgets.Checkbox(value=False, description="show a 15 × 15 grid search"),
    )

    def compute(depth, radius, show_grid):
        m = np.zeros(problem.n_params)
        m[i], m[j] = depth, radius
        d_pred = problem.forward(m)
        out = dict(m=m, d_pred=d_pred, phi=problem.phi_d(m, d_pred))
        if show_grid:
            out["grid"] = grid_search_2d(problem, 15)
        return out

    def draw(r, frame, depth, radius, show_grid):
        fig = plt.figure(figsize=(12, 7))
        gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15])
        ax_s = fig.add_subplot(gs[:, 0])
        ax_d = fig.add_subplot(gs[0, 1])
        ax_x = fig.add_subplot(gs[1, 1])

        plotting.plot_sphere_misfit(ax_s, problem, colorbar=True)
        if show_grid:
            g = r["grid"]
            ax_s.plot(g["models"][:, i], g["models"][:, j], ".", color=COLORS["start"], ms=3)
            ax_s.plot(g["best"][i], g["best"][j], "D", color="white", ms=9, mec="k", mew=1.5,
                      label=f"Grid best ({g['n_forward']} runs)")
        ax_s.plot(depth, radius, "o", color=GUESS, ms=11, mec="white", mew=1.5,
                  label="Your model")
        ax_s.set_title(rf"Misfit landscape: $\Phi_d$ = {r['phi']:.1f}  ($\Phi_d/N$ = {r['phi'] / problem.n_data:.2f})")
        ax_s.legend(loc="lower right")

        plotting.plot_data(ax_d, problem, {"Your model": (r["d_pred"], GUESS)})
        ax_d.legend(loc="upper left")
        truth = problem.info["truth"]
        plotting.plot_sphere_section(ax_x, problem, [
            dict(x0=truth["x0"], depth=problem.m_true[i], radius=problem.m_true[j],
                 colour=COLORS["truth"], label="True sphere"),
            dict(x0=truth["x0"], depth=depth, radius=radius, colour=GUESS, label="Your model")],
            max_depth=1000)
        ax_x.legend(loc="lower right", fontsize=8)
        fig.tight_layout()

    return Explorer(controls, compute, draw)


def grid_search_2d(problem, n_per_axis):
    """Evaluate Phi_d on an n x n grid over the standard (depth, radius) view; keep the best."""
    i, j = plotting.sphere_view_indices(problem)
    problem.reset_counters()
    depths = np.linspace(*plotting.SPHERE_VIEW["x_range"], n_per_axis)
    radii = np.linspace(*plotting.SPHERE_VIEW["y_range"], n_per_axis)
    models, phis = [], []
    for z in depths:
        for R in radii:
            m = np.zeros(problem.n_params)
            m[i], m[j] = z, R
            models.append(m)
            phis.append(problem.phi_d(m))
    models = np.array(models)
    best = int(np.argmin(phis))
    return dict(models=models, phi=np.array(phis), best=models[best], n_forward=problem.n_forward)


def grid_search_cost_table(problem, n_per_axis=50, dims=(1, 2, 3, 10, 30)):
    """Show how the cost of a grid search explodes with the number of unknowns.

    Times one forward run, then prints n^d runs and the time they'd take.
    """
    m = problem.m_true
    n_rep = 2000
    t0 = time.perf_counter()
    for _ in range(n_rep):
        problem.forward(m)
    t_one = (time.perf_counter() - t0) / n_rep
    problem.reset_counters()

    def human(seconds):
        for unit, size in [("years", 3.15e7), ("days", 86400), ("hours", 3600), ("minutes", 60)]:
            if seconds >= size:
                value = seconds / size
                return f"{value:.3g} {unit}" if value < 1e6 else f"{value:.1e} {unit}"
        return f"{seconds:.3g} s"

    rows = ["| unknowns d | forward runs nᵈ | time on this computer |", "|---|---|---|"]
    for d in dims:
        runs = float(n_per_axis) ** d
        rows.append(f"| {d} | {runs:.3g} | {human(runs * t_one)} |")
    note = (f"\n\nOne forward run takes about **{t_one * 1e6:.0f} µs** here; "
            f"{n_per_axis} trial values per unknown. For comparison, the age of the Universe is about 1.4 × 10¹⁰ years.")
    display(Markdown("\n".join(rows) + note))
