# 11. Summary

| | Steepest descent | Gauss-Newton | MCMC | ES-MDA | Gaussian VI | SVGD |
|---|---|---|---|---|---|---|
| **Gives you** | one model | one model (+ Laplace error bars) | samples of the posterior | an ensemble (≈ samples) | a Gaussian | a set of particles |
| **Needs derivatives (J or gradient)?** | gradient | Jacobian | no | **no** | gradient | gradient |
| **Typical cost (forward runs)** | 100s–1000s | ~10s | 10⁴–10⁷ | N_e × (N_a + 1), ~10³ | ~10⁴ | ~10⁴–10⁵ |
| **Handles non-Gaussian posteriors?** | – | no | **yes** (exact if run long enough) | partly | no | yes |
| **Main pitfall** | slow zig-zag in narrow valleys | can diverge without line search; local minima | tuning the step size; slow mixing in high dimensions | too few assimilations or members | mean-field ignores trade-offs | kernel/step-size tuning |

**Key messages**

1. **Inversion is optimisation**: choose a misfit and walk downhill. Using the *curvature*
   (Gauss-Newton) instead of only the slope (steepest descent) turns hundreds of steps into a handful.
2. **Real inverse problems are non-unique.** Regularisation picks one answer, and it is
   mathematically the same as a **prior**: it encodes what we believed before collecting the data.
3. **The best model is not the whole answer.** Bayesian methods describe *every* model that fits,
   which tells us what the data can and cannot resolve.
4. **There is no free lunch**: the more faithfully a method describes the posterior, the more forward runs
   it usually costs. Choosing a method means trading accuracy against cost.

## Exercises

1. **Noise.** Re-create the sphere problem with `noise=0.1` (five times noisier). Predict, then
   check, what happens to the misfit valley, to Gauss-Newton's convergence, and to the posterior width.
2. **Survey design.** Use only 11 stations, or a profile that does not pass over the sphere
   (`profile_halfwidth`, or a large true `x0`). Which parameter becomes poorly resolved first?
3. **Starting model.** Find a starting model from which Gauss-Newton *without* line search fails.
   Explain the failure using the shape of the misfit landscape.
4. **MCMC tuning.** Find the step size that maximises the effective sample size per forward run.
   How does the acceptance rate at that step size compare with the textbook ~23% (high dimensions)
   or ~44% (one dimension)?
5. **Regularisation.** For the basin, choose α using (a) the L-curve corner and (b) the
   discrepancy principle Φd ≈ N. Do they agree? Which recovers the fault better?
6. **Wrong assumptions.** Invert the basin with Δρ = −300 kg/m³ instead of the true −400. Does the data
   fit tell you anything is wrong? What does this say about "fitting the data" as evidence of a correct model?
7. **Read the code.** Open `gravinv/esmda.py` and find the line that is the ES-MDA update equation.
   Which quantity plays the role of the Jacobian?

<!-- cell -->

## Beyond this notebook

Gravity was chosen because it is the "hello world" of geophysical inversion. The physics is a
one-line formula, every method runs in seconds, and we can draw the whole misfit landscape. Real
surveys use the same ideas at a much larger scale.

<details><summary>🌊 Aside: why seismic inversion is much harder than gravity</summary>

Seismic methods resolve the subsurface far better than gravity, but inverting seismic data is
harder in almost every respect:

| | Gravity (this notebook) | Seismic full-waveform inversion (FWI) |
|---|---|---|
| **Forward model** | an explicit integral: microseconds | solve the **wave equation** on a 3-D mesh for every source: minutes to hours on a supercomputer |
| **Unknowns** | 3–30 | 10⁶–10⁹ (velocity, density, attenuation, anisotropy, … in every cell) |
| **Data** | tens of numbers | thousands of sources × thousands of receivers × thousands of time samples |
| **Non-linearity** | mild (one smooth valley) | severe: **cycle skipping**. If the predicted wave is more than half a cycle out of step with the observed one, the misfit has a *local* minimum at the wrong cycle, so a gradient method converges to the wrong model |
| **Jacobian** | tiny; just compute it | far too large to store. The gradient comes from the **adjoint method** (Section 3): one forward and one "backward" wave simulation per source |
| **Optimiser** | Gauss-Newton | quasi-Newton (L-BFGS) or truncated Newton, using gradients only |
| **Uncertainty** | MCMC in seconds | full MCMC is impossible. Variational methods and other approximations are an active research area (e.g. Zhang & Curtis, 2020) |

Practitioners work around these problems with tricks that all appear in this notebook in simpler form:

* **Good starting models**, e.g. from travel-time tomography. Travel times are less non-linear than whole waveforms. With straight rays, travel-time tomography is even *linear*, which is why it is a classic first inversion exercise (see the Imperial course in Further reading).
* **Multiscale inversion**: fit the low frequencies first. Long wavelengths make the misfit landscape smoother, like starting on a coarse grid.
* **Regularisation and priors**, exactly as in Sections 4 and 9.

So the gravity examples here are the same problem in miniature: a misfit, a landscape to descend,
non-uniqueness to tame, and uncertainty to quantify. Seismic just makes every one of these harder.
</details>

### Software you would use in practice

This notebook writes every method from scratch in NumPy so you can read each line. For real work, use maintained packages:

| Task | Packages |
|---|---|
| Gravity and potential-field modelling and inversion | [SimPEG](https://docs.simpeg.xyz), [pyGIMLi](https://www.pygimli.org), [Harmonica](https://www.fatiando.org/harmonica) |
| Electrical resistivity (ERT/IP) | [ResIPy](https://hkex.gitlab.io/resipy/) (wraps Binley's R2/R3t), [pyGIMLi](https://www.pygimli.org), [SimPEG](https://docs.simpeg.xyz) |
| Seismic | [Devito](https://www.devitoproject.org), [SPECFEM](https://specfem.org) + [SeisFlows](https://seisflows.readthedocs.io), [Deepwave](https://ausargeo.com/deepwave) (PyTorch), [ObsPy](https://docs.obspy.org) (data handling, not inversion) |
| Optimisation and gradients | [scipy.optimize](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html), [JAX](https://docs.jax.dev), [PyTorch](https://pytorch.org/docs/stable/autograd.html) |
| MCMC | [emcee](https://emcee.readthedocs.io), [PyMC](https://www.pymc.io), [Stan](https://mc-stan.org/cmdstanpy/), [BayesBay](https://bayes-bay.readthedocs.io) |
| Ensemble methods (ES-MDA) | [pyesmda](https://pyesmda.readthedocs.io), [iterative_ensemble_smoother](https://iterative-ensemble-smoother.readthedocs.io), [PEST++](https://github.com/pestpp/pestpp) |
| Variational inference | [PyMC](https://www.pymc.io), [NumPyro](https://num.pyro.ai), [BlackJAX](https://blackjax-devs.github.io/blackjax/), [VIP](https://github.com/xin2zhang/VIP) |
| Comparing many methods on one problem | [CoFI](https://cofi.readthedocs.io) + [Espresso](https://geo-espresso.readthedocs.io) |

<details><summary>📦 Full verified package list: what each package does, how to install it, licence and citation</summary>

<!-- include: ../../docs/software.md -->
</details>

<!-- cell -->

<!-- include: ../../docs/references.md -->
