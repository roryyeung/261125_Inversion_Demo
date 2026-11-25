# 10. How deep is the basin, really? Uncertainty with 30 unknowns

In Section 9 regularisation gave us **one** smooth basin. But how far can we trust it? Which
parts of the basin floor are well constrained, and which are guesswork?

To find out, we use the Bayesian view from Section 4. The smoothing regulariser becomes a
**correlated Gaussian prior**: we expect neighbouring columns to have similar depths, with a
correlation that fades over about 400 m:

$$ (\mathbf{C}_m)_{jk} = \sigma_\text{prior}^2 \exp\!\left(-\frac{|x_j - x_k|}{\ell}\right), \qquad \sigma_\text{prior} = 300\ \text{m},\ \ \ell = 400\ \text{m}. $$

In words: column $j$ and column $k$ are expected to differ by little if they are close together
($|x_j-x_k| \ll \ell$), and to be unrelated if they are far apart.

With 30 unknowns we cannot draw misfit landscapes any more. Instead, for each method we plot
the **mean model** and a band of **±2 standard deviations**, plus some individual models drawn
from the posterior. Each model drawn is a basin that fits the data within the noise *and*
respects the prior.

Pick a method from the menu. **Each method runs the first time you select it** (from a few
seconds for Gauss-Newton up to about 30 s for MCMC and SVGD), and is then remembered.

<details><summary>Show the maths: why MCMC needs help in 30 dimensions</summary>

A random walk that proposes independent steps in every direction gets rejected almost every
time in 30 dimensions, because almost every direction is "uphill" when the posterior is a long thin
ellipse. So we shape the steps using the Laplace covariance from Gauss-Newton:
$\mathbf{m}' = \mathbf{m} + s\,\mathbf{L}\mathbf{z}$ with $\mathbf{L}\mathbf{L}^T = \mathbf{C}_\text{post}$,
$\mathbf{z}\sim\mathcal{N}(0,\mathbf{I})$ and $s = 2.38/\sqrt{30}$. This is a classic rule of
thumb for efficient random-walk Metropolis (Haario et al., 2001). The deterministic and the
stochastic methods work best *together*.
</details>

<!-- code: basin_uncertainty_explorer -->

Now compare the uncertainty of every method along the profile (this runs any method you haven't
selected yet, so it may take about a minute the first time):

<!-- code: basin_sd_comparison -->

**Things to look for**

1. **Where** is the depth most uncertain? Compare the edges of the basin, the deepest part,
   and the steep fault on the right. Gravity "sees" mass, and it struggles to tell a narrow
   deep feature from a broader, shallower one.
2. Outside the basin the uncertainty does not vanish, even though the true depth there is
   small. Why? (Hint: what does the gravity of a very thin column look like, compared with the noise?)
3. **Mean-field VI** is far too confident here, much worse than for the sphere. With 30 strongly
   correlated columns, ignoring the correlations is a bad approximation.
4. Compare the cost table with the sphere's. Which methods scale well as the number of unknowns
   grows? This is the central practical question of modern geophysical inversion, where 3-D models
   have millions of cells.
