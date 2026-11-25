# %% mcmc_explorer
from gravinv import explore_mcmc as mc

mc.mcmc_explorer(sphere)


# %% step_size_comparison
mc.step_size_comparison(sphere);


# %% corner_plot
mcmc_samples = mc.reference_posterior(sphere)   # 25,000 steps, step size 3 m (takes a few seconds)
mc.summarise(sphere, mcmc_samples)
plotting.corner_plot(sphere, {"mcmc": mcmc_samples});
