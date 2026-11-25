# %% make_sphere
from gravinv import explore_deterministic as det_x

sphere = problems.make_sphere_problem()          # unknowns: x0, depth, radius
print("True model:", dict(zip(sphere.param_names, sphere.m_true)))
print("Number of data N =", sphere.n_data, "  noise σ =", sphere.sigma_d[0], "mGal")


# %% misfit_landscape
fig, ax = plt.subplots(figsize=(6, 4.5))
plotting.plot_sphere_misfit(ax, sphere, colorbar=True)
ax.legend(loc="lower right"); ax.set_title("Misfit landscape: depth–radius slice");


# %% sensitivity_explorer
det_x.sensitivity_explorer(sphere)


# %% descent_explorer
det_x.descent_explorer(sphere)
