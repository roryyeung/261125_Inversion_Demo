# 4. From "the best model" to "all plausible models": Bayes' rule

So far we have looked for **one** model: the bottom of the misfit valley. But the valley
has width: many slightly different spheres fit the data equally well within the noise. How
wide is it? How confident should we be? To answer that we need probability, and the tool for
that is **Bayes' rule**. The good news: it turns out we have been doing (half of) Bayesian
inversion all along.

### Step 1 — the noise tells us the *likelihood*

We assume each measurement is the true signal plus random Gaussian noise of standard
deviation $\sigma_i$:

$$ d_i = G_i(\mathbf{m}_\text{true}) + \varepsilon_i, \qquad \varepsilon_i \sim \mathcal{N}(0, \sigma_i^2). $$

So for any candidate model $\mathbf{m}$, the probability of having observed our data is a
product of bell curves, one per station:

$$ p(\mathbf{d}\,|\,\mathbf{m}) \;\propto\; \prod_i \exp\!\left[-\frac{1}{2}\left(\frac{d_i - G_i(\mathbf{m})}{\sigma_i}\right)^2\right]
\;=\; \exp\!\left(-\tfrac{1}{2}\,\Phi_d(\mathbf{m})\right). $$

In words: **the likelihood is just the misfit, exponentiated.** Small misfit ⇒ high probability.
Minimising $\Phi_d$ is the same as *maximising the likelihood*.

### Step 2 — what we knew beforehand: the *prior*

Before the survey we already know something: the sphere is underground, it is probably a few
hundred metres deep, it is not 10 km wide. We write this as a **prior** probability
$p(\mathbf{m})$. Here we use a broad Gaussian centred on a reference model
$\mathbf{m}_\text{prior}$ with covariance $\mathbf{C}_m$ (its diagonal holds the prior variances —
how unsure we are about each parameter):

$$ p(\mathbf{m}) \;\propto\; \exp\!\left[-\tfrac{1}{2}(\mathbf{m}-\mathbf{m}_\text{prior})^T\,\mathbf{C}_m^{-1}\,(\mathbf{m}-\mathbf{m}_\text{prior})\right]. $$

### Step 3 — combine them with Bayes' rule

$$ \underbrace{p(\mathbf{m}\,|\,\mathbf{d})}_{\text{posterior}} \;=\;
\frac{\overbrace{p(\mathbf{d}\,|\,\mathbf{m})}^{\text{likelihood}}\;\overbrace{p(\mathbf{m})}^{\text{prior}}}{\underbrace{p(\mathbf{d})}_{\text{evidence (a constant)}}} $$

* **posterior** — what we believe about the model *after* seeing the data (this is the answer we want);
* **likelihood** — how well the model explains the data (Step 1);
* **prior** — what we believed *before* the data (Step 2);
* **evidence** — a normalising constant that makes the probabilities add up to 1. It doesn't depend on $\mathbf{m}$, so we can usually ignore it.

### Step 4 — the punchline: regularisation *is* a prior

Take $-2\log$ of the posterior:

$$ -2\log p(\mathbf{m}\,|\,\mathbf{d}) \;=\; \underbrace{\Phi_d(\mathbf{m})}_{\text{data misfit}} \;+\;
\underbrace{(\mathbf{m}-\mathbf{m}_\text{prior})^T\,\mathbf{C}_m^{-1}\,(\mathbf{m}-\mathbf{m}_\text{prior})}_{\text{a Tikhonov regularisation term!}} \;+\; \text{const.} $$

This is exactly the regularised objective $\Phi = \Phi_d + \alpha\,\Phi_m$ from Gauss-Newton,
with $\alpha\mathbf{R} = \mathbf{C}_m^{-1}$ and $\mathbf{m}_\text{ref} = \mathbf{m}_\text{prior}$. So:

* the **regularised best-fit model** is the **most probable model** — the *maximum a posteriori* (MAP) model;
* a **large $\alpha$** (strong regularisation) means a **narrow prior** (we're very sure beforehand);
  a **small $\alpha$** means a **broad prior** (we let the data speak);
* a **smoothing** regulariser ($\mathbf{R}$ = differences between neighbours) means a prior that
  expects neighbouring cells to be **correlated** — we use exactly this for the basin in Section 9.

<details><summary>Show the maths: the Laplace approximation — uncertainty from Gauss-Newton "for free"</summary>

Near the MAP model, expand $-2\log p$ to second order (a Taylor series). The first-order term
vanishes (we're at the minimum) and the second-order term is the Gauss-Newton Hessian:

$$ -2\log p(\mathbf{m}\,|\,\mathbf{d}) \approx \text{const} + (\mathbf{m}-\mathbf{m}_\text{MAP})^T
\left(\mathbf{J}^T\mathbf{W}_d^T\mathbf{W}_d\mathbf{J} + \mathbf{C}_m^{-1}\right)(\mathbf{m}-\mathbf{m}_\text{MAP}). $$

That is the exponent of a Gaussian, so near its peak the posterior is approximately
$\mathcal{N}(\mathbf{m}_\text{MAP}, \mathbf{C}_\text{post})$ with

$$ \mathbf{C}_\text{post} = \left(\mathbf{J}^T\mathbf{W}_d^T\mathbf{W}_d\mathbf{J} + \mathbf{C}_m^{-1}\right)^{-1}. $$

The matrix we already built to take Gauss-Newton steps, inverted, *is* an estimate of the
posterior covariance. Its square-rooted diagonal gives error bars; its off-diagonal terms give
the trade-offs between parameters. The catch: it is exact only if $G$ is linear. For a
non-linear problem it describes the bottom of the valley only.
</details>

Below: the prior (grey) is huge compared with what the data allow. The blue ellipse is the
Laplace approximation of the posterior around the MAP model, drawn on the familiar misfit landscape.

<!-- code: bridge_figure -->

The ellipse is long and tilted. **Depth and radius trade off**: a deeper sphere with a slightly
larger radius produces almost the same anomaly. The correlation printed above quantifies this.

### So why not stop here?

The Laplace approximation assumes the posterior is a Gaussian (an ellipse). Look at the misfit
valley: it **curves**. For non-linear problems the posterior can be banana-shaped, skewed, or
even have several separate peaks, and then a single ellipse misleads us. To describe the
posterior properly we need to explore it. The rest of the notebook covers three ways to do that:

| Method | Strategy | Section |
|---|---|---|
| **MCMC** | a random walker that visits models in proportion to their probability | 5 |
| **ES-MDA** | a crowd of models, nudged towards the data together | 6 |
| **Variational inference** | fit a simple distribution (or a swarm of particles) to the posterior by optimisation | 7 |

> **🔗 Link to deep learning:** "L2 weight decay" in neural-network training adds
> $\alpha\lVert\mathbf{w}\rVert^2$ to the loss. It is the same Tikhonov term, and it is
> equivalent to a Gaussian prior on the network weights, so training with weight decay finds
> the MAP weights (Goodfellow, Bengio & Courville, 2016, *Deep Learning*, §5.6.1 and §7.1.1,
> https://www.deeplearningbook.org).
