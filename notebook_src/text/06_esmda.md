## 6. ES-MDA: learning from a crowd of models

MCMC gave us the posterior, but it took tens of thousands of forward runs, one after another. **ES-MDA**
(*Ensemble Smoother with Multiple Data Assimilation*, Emerick & Reynolds, 2013) gets a good approximation
with far fewer runs, and it never needs a Jacobian.

The idea, in four steps:

1. **Draw a crowd.** Sample, say, $N_e = 100$ spheres from the prior. This *ensemble* is our current
   state of knowledge: a wide spread of possible depths and radii.
2. **Run every member forward.** Each sphere predicts a gravity profile $G(\mathbf{m}_j)$.
3. **Learn from the crowd.** Across the ensemble we can *measure* how the model parameters and the
   predicted data vary together. For example, in this crowd, deeper spheres predict broader, weaker
   anomalies. That statistical relationship plays the role the Jacobian played in Gauss-Newton.
4. **Nudge every member towards the data**, using that relationship. Then repeat a few times, taking
   a gentle step each time.

When it finishes, the ensemble *is* the answer. Its spread is our uncertainty.

<!-- cell -->

### The update equation, symbol by symbol

At assimilation step $i$, every member $j = 1, \dots, N_e$ is moved by

$$
\mathbf{m}_j \;\leftarrow\; \mathbf{m}_j \;+\; \underbrace{\mathbf{C}_{md}\,\big(\mathbf{C}_{dd} + \alpha_i\,\mathbf{C}_d\big)^{-1}}_{\mathbf{K}\ \text{("Kalman gain")}}\;
\Big(\underbrace{\mathbf{d}_{obs} + \sqrt{\alpha_i}\,\mathbf{e}_j}_{\text{perturbed data}} \;-\; G(\mathbf{m}_j)\Big).
$$

Reading it from right to left:

* $G(\mathbf{m}_j)$ is the gravity profile predicted by member $j$ (mGal).
* $\mathbf{d}_{obs} + \sqrt{\alpha_i}\,\mathbf{e}_j$ is the **observed data with a fresh dose of noise** added,
  $\mathbf{e}_j \sim \mathcal{N}(\mathbf{0}, \mathbf{C}_d)$. Each member aims at a slightly different,
  equally plausible version of the data. Without this the whole crowd would converge on the same
  model and understate the uncertainty.
* The bracket is therefore a **data mismatch**: how far member $j$ is from (its version of) the data.
* $\mathbf{C}_d = \mathrm{diag}(\sigma^2)$ is the data-noise covariance (mGal²), the same $\sigma$ as in $\Phi_d$.
* $\mathbf{C}_{md} = \frac{1}{N_e-1}\sum_j (\mathbf{m}_j - \bar{\mathbf{m}})(G(\mathbf{m}_j) - \bar{G})^T$ is the
  **cross-covariance** between model parameters and predicted data, measured across the crowd
  (units m·mGal). It answers questions like "when a member is deeper than average, how does its predicted
  gravity differ from average?" This is an *ensemble-estimated sensitivity*, standing in for the Jacobian.
* $\mathbf{C}_{dd}$ is the covariance of the predicted data across the crowd (mGal²).
* $\mathbf{K} = \mathbf{C}_{md}(\mathbf{C}_{dd} + \alpha_i\mathbf{C}_d)^{-1}$ (units m per mGal) converts a data
  mismatch into a model change. It is essentially a **linear regression of model parameters on predicted
  data, learned from the crowd**. When the data noise $\alpha_i\mathbf{C}_d$ is large compared with the
  spread of predictions $\mathbf{C}_{dd}$, $\mathbf{K}$ is small and members move cautiously. When the crowd
  disagrees a lot about the data, $\mathbf{K}$ is large and the data pull hard.
* $\alpha_i \ge 1$ is an **inflation factor** for the noise, explained next.

### Why several small steps, and why $\sum_i 1/\alpha_i = 1$?

A single update ($N_a = 1$, $\alpha_1 = 1$) is exact only if the forward model is *linear*. Our sphere's
gravity depends non-linearly on depth and radius, so one giant step based on a straight-line regression
overshoots. ES-MDA therefore assimilates the **same data $N_a$ times**, but pretends each time that the noise
is larger ($\alpha_i\mathbf{C}_d$) so that each step is gentle. The condition $\sum_{i=1}^{N_a} 1/\alpha_i = 1$
makes sure the data are not *over-counted*: in total they carry exactly the weight of using them once.
We use the simplest choice, $\alpha_i = N_a$ for every step.

<details><summary>Show the maths: why Σ 1/αᵢ = 1 means "using the data exactly once"</summary>

With Gaussian noise, each assimilation with inflated noise $\alpha_i\mathbf{C}_d$ multiplies our belief by a
likelihood

$$p_i(\mathbf{d}\mid\mathbf{m}) \propto \exp\!\Big(-\tfrac{1}{2\alpha_i}\,(\mathbf{d}-G(\mathbf{m}))^T\mathbf{C}_d^{-1}(\mathbf{d}-G(\mathbf{m}))\Big)
= \exp\!\Big(-\tfrac{1}{2\alpha_i}\,\Phi_d(\mathbf{m})\Big).$$

Multiplying $N_a$ of these likelihoods together adds up their exponents:

$$\prod_{i=1}^{N_a} p_i \;\propto\; \exp\!\Big(-\tfrac{1}{2}\Big(\sum_i \tfrac{1}{\alpha_i}\Big)\Phi_d(\mathbf{m})\Big).$$

This equals the ordinary likelihood $\exp(-\tfrac12\Phi_d)$, the one MCMC samples, exactly when
$\sum_i 1/\alpha_i = 1$. With $\alpha_i = N_a$ we have $N_a \times 1/N_a = 1$.
</details>

<details><summary>Show the maths: the connection to the Kalman filter and to Gauss-Newton</summary>

Suppose the forward model were linear, $G(\mathbf{m}) = \mathbf{G}\mathbf{m}$, and the ensemble were infinitely
large with prior covariance $\mathbf{C}_m$. Then the ensemble statistics become exact:

$$\mathbf{C}_{md} = \mathbf{C}_m\mathbf{G}^T, \qquad \mathbf{C}_{dd} = \mathbf{G}\,\mathbf{C}_m\mathbf{G}^T,$$

and the gain is

$$\mathbf{K} = \mathbf{C}_m\mathbf{G}^T\big(\mathbf{G}\mathbf{C}_m\mathbf{G}^T + \mathbf{C}_d\big)^{-1},$$

which is the **Kalman gain** from the Kalman filter (the method used in weather forecasting and GPS
navigation; the ensemble version is Evensen's 1994 *Ensemble Kalman Filter*). A matrix identity shows this is
the same as

$$\mathbf{K} = \big(\mathbf{G}^T\mathbf{C}_d^{-1}\mathbf{G} + \mathbf{C}_m^{-1}\big)^{-1}\mathbf{G}^T\mathbf{C}_d^{-1},$$

which is precisely the matrix in a **Gauss-Newton step** with the prior as regulariser (Section 4). So, for a
linear problem, one ES-MDA update moves each member by a Gauss-Newton step and the ensemble ends up
distributed exactly as the Gaussian posterior.

For a *non-linear* problem, ES-MDA is like Gauss-Newton with an **averaged Jacobian**, estimated from the
spread of the crowd rather than from derivatives at one point. When the crowd is wide, that average is a poor
description of the curved valley, which is why several gentle steps are needed.
</details>

<!-- cell -->

### Try it

The explorer below starts from the prior ensemble. Press ▶ to watch the assimilations one by one:

* **Top left:** the crowd on the misfit map from Section 3 (depth against radius). Thin lines show how far
  each member moved in the last step. The green ellipse is the 95% region from MCMC (Section 5).
* **Top right:** the gravity profile each member predicts. Watch the spaghetti tighten around the data.
* **Bottom:** histograms of depth and radius compared with MCMC, with the mean ± standard deviation of each.

Untick *Zoomed-out view* to zoom in once the crowd has converged.

<!-- code: esmda_explorer -->

**Things to try**

1. **Too few steps.** Set *Assimilations* to 4 and play to the end. The crowd ends up spread along the valley,
   reaching depths of 200 to 450 m: depth comes out at about 314 ± 67 m, against MCMC's 297 ± 8 m. Now try 16.
   The histograms sit on top of MCMC's. With 1 or 2 steps the result is wrong entirely. *Why?* Each step
   trusts a straight-line regression, and the misfit valley is curved.
2. **Too small a crowd.** Set *Ensemble size* to 5 and try a few seeds. Sometimes all five members agree
   with each other and with nobody else: a confident, narrow, **wrong** answer, and you can see their
   predictions miss the data. This is **ensemble collapse**. With only 5 members the "regression" in
   $\mathbf{K}$ is estimated from almost no information. Around 20 members is enough for this 3-parameter problem;
   real applications with thousands of parameters need tricks (localisation, inflation) to cope.
3. **Cost.** Read the forward-run counter in the title. 100 members × 17 runs = **1 700 forward runs**,
   compared with roughly 20 000 for our MCMC chain. Every member can also run *at the same time* on a
   computer cluster, whereas an MCMC chain is inherently one step after another.

The study below repeats the experiment systematically: the median over five random seeds of the depth estimate
and its spread, for several ensemble sizes and numbers of assimilations.

<!-- code: assimilation_study -->

With enough assimilations (around 16 here) the ensemble mean lands on the MCMC answer, and the spread drops
to the MCMC standard deviation of about 8 m. With too few steps the spread stays far too large, and the
smallest ensemble ($N_e = 10$) is the least reliable.

### Strengths and weaknesses

| | ES-MDA |
|---|---|
| Needs derivatives? | **No**, only forward runs. It can wrap any "black-box" simulator (it was developed for oil-reservoir simulators). |
| Cost | $N_e \times (N_a + 1)$ forward runs, all of which can run in parallel. |
| Gives uncertainty? | Yes: the spread of the final ensemble. |
| Assumes | Roughly Gaussian uncertainty. A posterior with two separate peaks (two different spheres that both fit) would be squashed into one blob. |
| Pitfalls | Too few assimilations for a non-linear problem; ensemble collapse with small ensembles. |

<details><summary>🧰 Aside: ES-MDA in practice — software</summary>

Our `es_mda` (in `gravinv/esmda.py`) is about 15 lines of NumPy, written for teaching rather than speed. Real projects use:

* [pyesmda](https://pyesmda.readthedocs.io): a compact Python ES-MDA implementation, the closest to ours.
* Equinor's [iterative_ensemble_smoother](https://iterative-ensemble-smoother.readthedocs.io) (ES-MDA with localisation, and related smoothers). It is the engine behind Equinor's [ERT](https://ert.readthedocs.io), which runs whole ensembles of reservoir simulations.
* [PEST++](https://github.com/pestpp/pestpp) (`pestpp-ies`, with the [pyEMU](https://github.com/pypest/pyemu) front end): the standard ensemble smoother in groundwater modelling. It treats the simulator as a black box, which is ES-MDA's big strength.
* [DAPPER](https://nansencenter.github.io/DAPPER) (NERSC): a sandbox for experimenting with and comparing data-assimilation methods on toy models. For large operational systems, see [DART](https://docs.dart.ucar.edu) (NCAR) and [PDAF](https://pdaf.awi.de).
</details>

> **🔗 Link to deep learning:** this is only a loose analogy. Neural networks are trained with *exact*
> gradients computed by backpropagation (Goodfellow, Bengio & Courville, 2016, §6.5). ES-MDA instead
> *estimates* how the output responds to the parameters statistically, from a population of models.
> That is closer in spirit to derivative-free, population-based optimisers than to backprop. Deep learning also
> uses *ensembles of models* (bagging, §7.11), but there the ensemble is averaged to reduce prediction error;
> in ES-MDA the spread of the ensemble *is* the answer: our uncertainty.

**Further reading:** Emerick, A. A. & Reynolds, A. C. (2013), *Ensemble smoother with multiple data
assimilation*, Computers & Geosciences 55, 3–15 ([doi](https://doi.org/10.1016/j.cageo.2012.03.011));
Evensen, G. (1994), the original ensemble Kalman filter, JGR Oceans 99(C5), 10143–10162
([doi](https://doi.org/10.1029/94JC00572)); Evensen, G. (2009), *Data Assimilation: The Ensemble Kalman Filter*,
Springer ([doi](https://doi.org/10.1007/978-3-642-03711-5)). See also the full reference list at the end of the notebook.
