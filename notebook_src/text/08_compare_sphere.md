# 8. All methods side by side: the sphere

We now have five ways of describing the posterior for the same three unknowns
(x0, depth, radius):

* **Gauss-Newton + Laplace**: one optimisation, then a Gaussian built from the curvature (Section 4);
* **MCMC**: a long random walk — slow but, run long enough, *exact*. We treat it as the reference answer;
* **ES-MDA**: an ensemble nudged towards the data in a few steps, without any derivatives;
* **VI (mean-field / full-rank)**: the best-fitting Gaussian, found by optimisation;
* **SVGD**: a swarm of particles that can take any shape.

The figure is a **corner plot**. The diagonal panels show each parameter's *marginal* distribution
(its uncertainty on its own); the panels below the diagonal show pairs of parameters (their
*trade-offs*). Gaussian methods are drawn as dashed curves and 2σ ellipses; sampling methods as
histograms and dots. The black star marks the true model.

Tick the boxes to compare. **The first run takes about half a minute**, because it runs every method. After that it's instant.

<!-- code: compare_sphere -->

**Things to look for**

1. Do all methods agree on the **centre** (the most likely sphere)? Why would you expect them to?
2. Compare **mean-field VI** with MCMC in the depth–radius panel. Mean-field VI assumes the
   parameters are independent, so its ellipse cannot tilt. To fit inside the tilted valley it has to
   shrink, and it **under-estimates the uncertainty**. Full-rank VI can tilt and does much better.
3. Look at the **forward runs** column. That is the real cost when each forward run is a big 3-D
   simulation rather than a one-line formula. Gauss-Newton is cheapest by far, MCMC is the most
   expensive, and ES-MDA and VI sit in between. Zhang et al. (2021) report the same ordering for
   seismic tomography, with costs from about 10⁴ forward runs (ADVI) to about 10⁷ (MCMC).
4. For this nearly-linear problem the cheap **Laplace** ellipse is already very close to MCMC.
   When is that *not* true? (Try a noisier survey, or fewer stations, by changing
   `problems.make_sphere_problem(noise=..., n_stations=...)` and re-running this section.)
