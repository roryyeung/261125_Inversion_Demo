## 7. Variational inference: turning sampling into optimisation

MCMC (Section 5) gives us the posterior as a big collection of samples, but it can need
a lot of forward-model runs, and we have to wait for the chain to wander everywhere.
ES-MDA (Section 6) is cheaper but leans on a linear-Gaussian update.

**Variational inference (VI)** takes a third route:

1. pick a *simple family* of probability distributions $q(\mathbf{m})$ that we know how to
   describe with a few numbers - here, a **Gaussian** (a "bell-shaped blob" with a centre and a
   width in each direction);
2. adjust those numbers until $q$ is **as close as possible** to the true posterior
   $p(\mathbf{m}\mid\mathbf{d})$.

Step 2 is an *optimisation* problem - just like the deterministic inversions of Section 3 - except
that instead of searching for one best model we are searching for the best *distribution*.

<!-- cell -->

### 7.1 How do we measure "as close as possible"?

We use the **Kullback-Leibler (KL) divergence**:

$$
\mathrm{KL}\big(q \,\|\, p\big) \;=\; \mathbb{E}_{q}\!\left[\log \frac{q(\mathbf{m})}{p(\mathbf{m}\mid\mathbf{d})}\right]
$$

In words: draw models from $q$, and for each one compare how probable $q$ thinks it is with how
probable the true posterior thinks it is (on a log scale); average. It is zero only when
$q = p$, and it gets large when $q$ puts probability where the posterior has very little.

We cannot evaluate this directly, because the posterior $p(\mathbf{m}\mid\mathbf{d}) = p(\mathbf{d}\mid\mathbf{m})\,p(\mathbf{m})/p(\mathbf{d})$
contains the unknown normalising constant $p(\mathbf{d})$ (the "evidence"). Instead we **maximise** the
**evidence lower bound (ELBO)**, which is the same thing up to that constant:

$$
\mathrm{ELBO}(q) \;=\; \underbrace{\mathbb{E}_{q}\big[\log p(\mathbf{d}\mid\mathbf{m}) + \log p(\mathbf{m})\big]}_{\text{fit the data (and the prior)}}
\;+\; \underbrace{\mathcal{H}[q]}_{\text{stay spread out}}
$$

* The first term is the average log-posterior of models drawn from $q$. With our Gaussian noise,
  $\log p(\mathbf{d}\mid\mathbf{m}) = -\tfrac{1}{2}\Phi_d(\mathbf{m}) + \text{const}$, so this term
  rewards putting $q$ where the **data misfit is small** - exactly what Gauss-Newton did.
* The second term is the **entropy** of $q$, a measure of how spread out it is. On its own the first
  term would shrink $q$ to a single point at the best-fitting model; the entropy stops that and keeps
  $q$ as wide as the data allow. *That* width is our uncertainty estimate.

<details><summary>Show the maths: why maximising the ELBO minimises the KL divergence</summary>

Write the posterior with Bayes' rule, $p(\mathbf{m}\mid\mathbf{d}) = p(\mathbf{d}\mid\mathbf{m})p(\mathbf{m})/p(\mathbf{d})$, and substitute into the KL divergence:

$$
\mathrm{KL}(q\,\|\,p) = \mathbb{E}_q[\log q(\mathbf{m})] - \mathbb{E}_q[\log p(\mathbf{d}\mid\mathbf{m}) + \log p(\mathbf{m})] + \log p(\mathbf{d}).
$$

The entropy is $\mathcal{H}[q] = -\mathbb{E}_q[\log q]$, so rearranging gives

$$
\log p(\mathbf{d}) = \underbrace{\mathbb{E}_q[\log p(\mathbf{d}\mid\mathbf{m}) + \log p(\mathbf{m})] + \mathcal{H}[q]}_{\mathrm{ELBO}(q)} \;+\; \mathrm{KL}(q\,\|\,p).
$$

The left-hand side does not depend on $q$ at all. So whatever we do to $q$, ELBO + KL stays constant:
pushing the ELBO **up** pushes the KL divergence **down**. And because KL $\ge 0$, the ELBO is always
*below* $\log p(\mathbf{d})$ - hence "lower bound".
</details>

<!-- cell -->

### 7.2 Gaussian VI and the "reparameterisation trick"

Our family is the multivariate Gaussian

$$
q(\mathbf{m}) = \mathcal{N}\big(\boldsymbol{\mu},\; \mathbf{L}\mathbf{L}^{\mathsf T}\big),
$$

where $\boldsymbol{\mu}$ (in metres) is the centre of the blob and $\mathbf{L}$ (a lower-triangular
matrix, also in metres) sets its width and orientation; $\mathbf{L}\mathbf{L}^{\mathsf T}$ is the covariance.
We consider two versions:

* **mean-field**: $\mathbf{L}$ is *diagonal*, so each parameter gets its own width but the
  parameters are assumed **independent** (the blob's axes must line up with the parameter axes);
* **full-rank**: $\mathbf{L}$ is a full lower-triangular matrix, so the blob can **tilt** and capture
  trade-offs between parameters.

**How do we climb the ELBO?** The expectation $\mathbb{E}_q[\cdot]$ is an average over $q$, which we
estimate with a handful of random models. The trick is to write each random model as

$$
\mathbf{m} = \boldsymbol{\mu} + \mathbf{L}\,\boldsymbol{\varepsilon}, \qquad \boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),
$$

i.e. "take standard random numbers $\boldsymbol\varepsilon$, then stretch them by $\mathbf{L}$ and shift them
by $\boldsymbol\mu$". Now the randomness no longer depends on $\boldsymbol\mu$ and $\mathbf{L}$, so we can
differentiate through it (the **reparameterisation trick**). For the centre, the gradient is simply

$$
\nabla_{\boldsymbol\mu}\,\mathrm{ELBO} \;\approx\; \frac{1}{K}\sum_{k=1}^{K} \nabla_{\mathbf{m}} \log p(\mathbf{m}_k\mid\mathbf{d}),
\qquad
\nabla_{\mathbf{m}} \log p(\mathbf{m}\mid\mathbf{d}) = \mathbf{J}^{\mathsf T}\mathbf{W}_d^{\mathsf T}\mathbf{W}_d\big(\mathbf{d}-G(\mathbf{m})\big) - \mathbf{C}_m^{-1}(\mathbf{m}-\mathbf{m}_{\text{prior}}):
$$

the average, over $K$ random models, of the **same downhill direction we used for steepest descent**
(the Jacobian $\mathbf{J}$ again!). VI is therefore "gradient descent with a cloud of models instead of one".

<details><summary>Show the maths: the gradient with respect to the width L</summary>

Using $\mathbf{m}_k = \boldsymbol\mu + \mathbf{L}\boldsymbol\varepsilon_k$ and the chain rule,
$\partial \mathbf{m}_k/\partial L_{ij} = \varepsilon_{k,j}\,\mathbf{e}_i$, so

$$
\nabla_{\mathbf{L}}\,\mathbb{E}_q[\log p] \approx \frac{1}{K}\sum_k \mathbf{g}_k\,\boldsymbol\varepsilon_k^{\mathsf T},
\qquad \mathbf{g}_k = \nabla_{\mathbf{m}} \log p(\mathbf{m}_k\mid\mathbf{d})
$$

(keeping only the lower triangle; only the diagonal for mean-field). The entropy of a Gaussian is
$\mathcal{H} = \sum_i \log |L_{ii}| + \text{const}$, whose gradient $1/L_{ii}$ always pushes the diagonal
to **grow** - the "stay spread out" force. The data term pushes it to shrink where the misfit rises
steeply. The balance point is the posterior width.
</details>

**How the steps are taken.** We climb with **Adam**, the standard optimiser for training neural
networks, using $K = 8$ random models per step. One practical detail (hidden in `gravinv/variational.py`):
every 100 iterations we re-centre and re-scale our coordinates on the current $q$, so the learning rate means
*"move by about 5 % of the current uncertainty per step"*. Early on, when $q$ is wide, the steps are
large; once $q$ has shrunk onto the posterior they are tiny. Over the last quarter of the run the learning
rate also shrinks, so the random jitter from using only 8 samples settles down.

<!-- cell -->

**Try it.** Press **Run**, then ▶ **Play** to watch $q$ (the 2σ ellipse - it contains about 86 % of $q$'s
probability in this 2-D view) start wide at the prior and slide down into the misfit valley. The middle
panel zooms in on the answer, with MCMC samples (green dots) as a reference; the right panel shows the ELBO
climbing and compares $q$'s standard deviations with MCMC's.

The background is the same (depth, radius) slice of the misfit landscape used in earlier sections
(with $x_0$ fixed at its true value); the ellipse is $q$'s marginal in that plane.

<!-- code: vi_explorer -->

**Things to try**

1. **Mean-field**, then switch to **full-rank** and run again. Which one has the right *shape*? Compare the
   standard deviations in the box with MCMC's.
2. Make the **learning rate** large (0.3): the ELBO gets noisy and $q$ jitters. Make it small (0.005):
   $q$ does not reach the posterior before the iterations run out. (Exactly the trade-off when choosing a
   learning rate to train a neural network.)
3. Change the **random seed**. VI is an optimisation driven by random samples, so each run is slightly
   different - but much less so than an MCMC chain of similar cost.

<!-- cell -->

### 7.3 Why does mean-field VI underestimate the uncertainty?

Depth and radius **trade off**: a deeper sphere can be compensated by a bigger one, so the
posterior is a long, thin, *tilted* valley (correlation ≈ 0.94). A mean-field $q$ is not allowed to tilt.
KL$(q\,\|\,p)$ heavily penalises $q$ for putting probability where the posterior has almost none (outside
the valley), so the best axis-aligned blob is one that **fits inside** the valley - and is therefore much
too narrow along it. The result looks confident, but it is wrong: the true depth uncertainty is about
three times larger.

<details><summary>Show the maths: how small does mean-field get?</summary>

For a Gaussian posterior with covariance $\mathbf{C}$ and precision (inverse covariance) $\mathbf{H} = \mathbf{C}^{-1}$,
the best mean-field $q$ has the correct mean and standard deviations $\sigma_i^{\text{MF}} = 1/\sqrt{H_{ii}}$.
That is the width of the posterior **if all the other parameters were known exactly** (the conditional width),
not the true marginal width $\sqrt{C_{ii}}$. For two parameters with correlation $\rho$,

$$
\sigma^{\text{MF}} = \sigma\sqrt{1-\rho^2} \approx 0.34\,\sigma \quad\text{for } \rho = 0.94 .
$$

The full-rank Gaussian can represent $\mathbf{C}$ exactly, so for a near-Gaussian posterior like ours it gets
the right answer.
</details>

The cell below fits both families and compares them with MCMC directly.

<!-- code: compare_gaussian_families -->

### 7.4 Stein variational gradient descent (SVGD): a swarm of particles

A Gaussian is a fixed shape. If the posterior is curved (a banana) or has several peaks, even full-rank
Gaussian VI cannot follow it. **SVGD** (Liu & Wang, 2016) drops the fixed shape and instead represents
$q$ by a set of $n$ **particles** - $n$ complete models $\mathbf{m}_1, \dots, \mathbf{m}_n$ - that move together.
Every iteration, each particle $\mathbf{m}_i$ takes a step $\epsilon\,\boldsymbol\phi(\mathbf{m}_i)$, with

$$
\boldsymbol\phi(\mathbf{m}_i) = \frac{1}{n}\sum_{j=1}^{n}
\Big[\underbrace{k(\mathbf{m}_j,\mathbf{m}_i)\,\nabla_{\mathbf{m}}\log p(\mathbf{m}_j\mid\mathbf{d})}_{\text{attraction: go uphill in probability}}
\;+\; \underbrace{\nabla_{\mathbf{m}_j} k(\mathbf{m}_j,\mathbf{m}_i)}_{\text{repulsion: keep away from neighbours}}\Big].
$$

* $k(\mathbf{m}_j,\mathbf{m}_i) = \exp\!\big(-\lVert\mathbf{m}_j-\mathbf{m}_i\rVert^2/h\big)$ is a **kernel**: close to 1 for
  particles near each other, close to 0 for particles far apart. Its width $h$ is set automatically from
  the typical spacing of the swarm.
* The **attraction** term is a (kernel-smoothed) version of the gradient we already know: on its own,
  every particle would just do gradient ascent and they would all pile up on the single best model.
* The **repulsion** term pushes particles away from each other - the swarm's version of the entropy
  "stay spread out" force.

When the two balance, the particles are spread out like samples from the posterior - whatever its shape.
(As with Gaussian VI, the step size $\epsilon$ shrinks during the run so the swarm can settle.)

SVGD sits neatly between the methods we have met:

| | uses | each iteration moves | result |
|---|---|---|---|
| **MCMC** | posterior values (accept/reject) | one model, at random | correlated samples |
| **ES-MDA** | an ensemble, no gradients | all members, by a linear update | an ensemble |
| **Gaussian VI** | gradients | the mean and width of one Gaussian | a Gaussian |
| **SVGD** | gradients + kernel | all particles, deterministically | a set of particles |

<!-- code: svgd_explorer -->

**Things to try**

1. Press **Run**, then ▶ **Play**. The particles start scattered across the prior (their predicted data, right
   panel, are all over the place), flow down into the valley and then spread out along it.
2. Use only **10 particles**: the swarm still lands in the right place, but 10 points are a poor description of
   the uncertainty. Use **150**: a better picture, at a higher cost (each particle needs a forward run *and* a
   gradient every iteration - the cost grows with $n^2$ for the kernel and with $n$ for the physics).
3. Compare the cost. With the default settings Gaussian VI uses 2000 iterations × 8 samples = **16 000**
   forward runs, SVGD 800 × 60 = **48 000**, and the MCMC reference 20 000. VI's real advantage appears in
   problems with many parameters, where a random-walk MCMC chain needs vastly more steps
   (Section 10 tries the 30-parameter basin).

In their review of VI for geophysics, Zhang, Nawaz, Zhao & Curtis (2021) compare these methods on
seismic travel-time tomography and find the same pattern we see here: ADVI (Gaussian VI) is by far the
cheapest but its Gaussian shape misses the true structure of the uncertainty, whereas SVGD's uncertainty
estimates resemble MCMC's at much lower cost than MCMC.

<!-- cell -->

<details><summary>🧰 Aside: variational inference in practice — software</summary>

Our `gaussian_vi` and `svgd` are written from scratch in NumPy so that every step is visible. In practice,
people use **probabilistic-programming libraries** that compute the gradients automatically:

* [PyMC](https://www.pymc.io/projects/docs/en/stable/api/vi.html): `pm.fit(method="advi")` (mean-field), `"fullrank_advi"` and `"svgd"`.
* [NumPyro](https://num.pyro.ai/en/stable/svi.html) and [Pyro](https://docs.pyro.ai/en/stable/inference_algos.html): stochastic VI with automatic Gaussian "guides", plus Stein VI / SVGD.
* [Stan](https://mc-stan.org/cmdstanpy/api.html): ADVI and Pathfinder. [BlackJAX](https://blackjax-devs.github.io/blackjax/) offers mean-field and full-rank VI, Pathfinder and SVGD on *any* JAX log-density, which makes it a good match for a hand-written forward model like ours.
* Geophysics: [VIP](https://github.com/xin2zhang/VIP) (Zhang & Curtis) applies ADVI, SVGD and stochastic SVGD to travel-time tomography and full-waveform inversion. The original SVGD reference code by Liu & Wang is [on GitHub](https://github.com/dilinwang820/Stein-Variational-Gradient-Descent).
</details>

<!-- cell -->

> **🔗 Link to deep learning:** fitting $q$ by stochastic gradient ascent on the ELBO, with a few random
> samples per step and the reparameterisation trick, is exactly how **variational autoencoders** are trained
> (Goodfellow, Bengio & Courville, 2016, *Deep Learning*, §20.10.3; Ch. 19 covers the ELBO and approximate
> inference). Our optimiser, **Adam**, is the standard neural-network optimiser (§8.5.3), and our noisy
> 8-sample gradient plays the role of a mini-batch gradient in stochastic gradient descent (§8.3.1).
> [deeplearningbook.org](https://www.deeplearningbook.org)

**Beyond Gaussians: normalising flows.** Another way past the fixed Gaussian shape is to *warp* a simple
Gaussian into a complicated distribution through a chain of invertible transformations whose parameters
are learned by maximising the ELBO - a **normalising flow**. Flows are usually built from small neural
networks, so they need an automatic-differentiation library (PyTorch, JAX) and are beyond this notebook;
Zhang et al. (2021) give a geophysical introduction.

**Further reading for this section** (full details in the reference list at the end):
Blei, Kucukelbir & McAuliffe (2017) - the standard introduction to VI and the ELBO;
Kucukelbir et al. (2017) - ADVI, mean-field and full-rank Gaussian VI;
Liu & Wang (2016) - SVGD;
Zhang, Nawaz, Zhao & Curtis (2021) - VI for geophysical inverse problems
([arXiv:2205.08861](https://arxiv.org/abs/2205.08861));
Zhang & Curtis (2020) - ADVI and SVGD compared with MCMC for seismic tomography.
