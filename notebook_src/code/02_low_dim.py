# %% misfit_1d_explorer
sphere1 = problems.make_sphere_problem(unknowns=("depth",))   # only the depth is unknown
basics.misfit_1d_explorer(sphere1)


# %% grid_search_1d_explorer
basics.grid_search_1d_explorer(sphere1)


# %% newton_1d_explorer
basics.newton_1d_explorer(sphere1)


# %% posterior_1d_explorer
basics.posterior_1d_explorer()


# %% misfit_2d_explorer
sphere2 = problems.make_sphere_problem(unknowns=("depth", "radius"))
basics.misfit_2d_explorer(sphere2)


# %% grid_search_cost_table
basics.grid_search_cost_table(sphere2, n_per_axis=50)
