# %% make_basin
basin = problems.make_basin_problem()            # 30 unknown depths, Δρ = -400 kg/m³ known
print(f"Unknowns M = {basin.n_params},  data N = {basin.n_data},  noise σ = {basin.sigma_d[0]} mGal")


# %% basin_forward_explorer
det_x.basin_forward_explorer()


# %% regularisation_explorer
det_x.regularisation_explorer(basin)


# %% density_explorer
det_x.density_explorer()
