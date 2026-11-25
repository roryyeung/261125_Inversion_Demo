# Geophysical inversion with gravity data — an interactive teaching notebook

An interactive Jupyter notebook for 2nd/3rd-year geophysics undergraduates. Using synthetic gravity
surveys over a buried sphere and a sedimentary basin, it shows:

- **deterministic inversion**: misfit landscapes, steepest descent vs Gauss-Newton (Newton-Raphson),
  Tikhonov regularisation and the L-curve, plus an aside on the adjoint method;
- **stochastic (Bayesian) inversion**: Metropolis-Hastings MCMC, ES-MDA, and variational inference
  (mean-field / full-rank Gaussian VI and SVGD);
- how these methods connect: regularisation ⇔ prior, the Laplace approximation, and their cost in forward runs.
  The notebook also points out parallels with training deep-learning models.

Every figure has sliders, and every iterative method can be animated step by step with ▶ Play.

## Run it

**Locally**

```bash
conda env create -f environment.yml
conda activate gravinv
jupyter lab Gravity_Inversion_Demo.ipynb
```

**Google Colab**: open `Gravity_Inversion_Demo.ipynb` in Colab. The first code cell clones this
repository so the `gravinv` helper package is available (set `REPO_URL` in that cell once the repo is public).

## For developers

The notebook is generated: edit the section files in `notebook_src/`, then

```bash
python build_notebook.py            # rebuild Gravity_Inversion_Demo.ipynb
python build_notebook.py --execute  # rebuild and run it top to bottom
python -m pytest -q                 # tests
```

All the physics and algorithms are in `gravinv/`. They are written to be read, so open them.
See `CLAUDE.md` for the conventions and `docs/references.md` for further reading.
