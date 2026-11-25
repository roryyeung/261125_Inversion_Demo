## 5. Markov chain Monte Carlo: drawing samples from the posterior

In Section 4 we wrote the answer to the inverse problem as a probability distribution,
the **posterior** $p(\mathbf{m}\,|\,\mathbf{d})$. For our Gaussian noise and Gaussian prior,

$$
p(\mathbf{m}\,|\,\mathbf{d}) \;\propto\; \exp\!\left(-\tfrac{1}{2}\,\Phi(\mathbf{m})\right),
\qquad
\Phi(\mathbf{m}) = \Phi_d(\mathbf{m}) + (\mathbf{m}-\mathbf{m}_{\rm prior})^{\mathsf T}\mathbf{C}_m^{-1}(\mathbf{m}-\mathbf{m}_{\rm prior}).
$$

In words: a model is **more probable the lower its total misfit** $\Phi$. The total misfit is the
data misfit $\Phi_d$ (how badly the model fits the gravity readings) plus a prior term (how far the
model is from what we expected before the survey, measured in prior standard deviations).
The symbol $\propto$ means "proportional to": we know the *shape* of the distribution but not
the constant that makes it integrate to one.

With one or two unknowns we could simply evaluate this on a grid (Section 2). With three unknowns
and 100 grid values per parameter that is already $100^3 = 10^6$ forward runs, and the basin in
Section 9 has 30 unknowns. So instead of mapping the whole distribution, we **draw samples** from
it: a long list of models in which probable models appear often and improbable ones rarely.
A histogram of the samples then *is* the posterior.

**How do we draw samples from a distribution we can only evaluate point by point?**

<!-- cell -->

### 5.1 The idea: a random walker on the misfit landscape

Imagine a walker on the misfit landscape from Sections 2–3, in thick fog, carrying an altimeter
that reads $\Phi$. At every step the walker:

1. **Proposes** a random step to a nearby model $\mathbf{m}'$.
2. **Compares** the probability there with the probability here.
3. **Moves** if the new model is more probable (downhill in misfit). If it is *less* probable
   (uphill in misfit), the walker moves only *sometimes*, by flipping a biased coin.
   Otherwise it stays put, and the current model is **counted again**.

Because uphill moves are sometimes allowed, the walker does not just sit at the bottom of the valley
the way Gauss-Newton does. It wanders around it. And it does so in a very particular way:
**in the long run, the fraction of time it spends near any model is proportional to that model's
posterior probability.** The list of places it visits is our set of samples.

This list is called a *Markov chain* because each step depends only on where the walker is now.
"*Monte Carlo*" means using random numbers to do a calculation. The method is
**Markov chain Monte Carlo (MCMC)**.

<!-- cell -->

### 5.2 The Metropolis-Hastings rule

The proposal is a random step of typical size $s$ (in metres) in every parameter:

$$
\mathbf{m}' = \mathbf{m} + s\,\mathbf{z}, \qquad \mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}).
$$

Here $\mathbf{z}$ is a vector of independent standard normal random numbers ("roll a Gaussian die
for each parameter"), so each parameter moves by about $\pm s$ metres.

The proposed model is **accepted** with probability

$$
\alpha \;=\; \min\!\left(1,\; \frac{p(\mathbf{m}'\,|\,\mathbf{d})}{p(\mathbf{m}\,|\,\mathbf{d})}\right)
\;=\; \min\!\left(1,\; \exp\!\left[-\tfrac{1}{2}\big(\Phi(\mathbf{m}') - \Phi(\mathbf{m})\big)\right]\right).
$$

- $\alpha$ is the probability of accepting the move; $\min(1, \cdot)$ caps it at 1.
- If the proposal **lowers** the misfit ($\Phi(\mathbf{m}') < \Phi(\mathbf{m})$), the ratio is
  bigger than 1, so $\alpha = 1$: **downhill moves are always accepted**.
- If it **raises** the misfit by $\Delta\Phi$, then $\alpha = e^{-\Delta\Phi/2}$:
  for $\Delta\Phi = 1$ we accept 61% of the time, for $\Delta\Phi = 2$ 37%, and for $\Delta\Phi = 10$
  only 0.7%. Small uphill moves are common; big ones are rare.
- In practice we draw a uniform random number $u$ between 0 and 1 and accept if $u < \alpha$.

Notice that the unknown normalising constant $p(\mathbf{d})$ in Bayes' rule **cancels in the ratio**.
That is why MCMC is practical: we never need to know how to normalise the posterior.
Each step costs exactly **one forward run**, to compute $\Phi(\mathbf{m}')$.

The rule is due to Metropolis et al. (1953), who used it to simulate atoms in a gas, and was generalised
by Hastings (1970). Mosegaard & Tarantola (1995) brought it into geophysical inversion, and their worked
example is a gravity problem.

<!-- cell -->

<details>
<summary><b>Show the maths: why does this rule sample the posterior?</b></summary>

Write $\pi(\mathbf{m}) = p(\mathbf{m}\,|\,\mathbf{d})$ for the target, and $T(\mathbf{m}\to\mathbf{m}')$
for the probability that one step of the walker takes it from $\mathbf{m}$ to $\mathbf{m}'$
(propose *and* accept).

Suppose that at some moment we have a huge crowd of walkers, spread out exactly like $\pi$.
After everyone takes one step, the crowd is still spread out like $\pi$ if, for every pair of models,
**as many walkers go from $\mathbf{m}$ to $\mathbf{m}'$ as come back the other way**:

$$
\pi(\mathbf{m})\,T(\mathbf{m}\to\mathbf{m}') \;=\; \pi(\mathbf{m}')\,T(\mathbf{m}'\to\mathbf{m}).
$$

This is called **detailed balance**. Check that Metropolis satisfies it. With a symmetric proposal
density $q$ (a step of $+\mathbf{z}$ is as likely as $-\mathbf{z}$),
$T(\mathbf{m}\to\mathbf{m}') = q\,\min\!\big(1, \pi(\mathbf{m}')/\pi(\mathbf{m})\big)$, so

$$
\pi(\mathbf{m})\,T(\mathbf{m}\to\mathbf{m}') = q\,\min\!\big(\pi(\mathbf{m}),\,\pi(\mathbf{m}')\big),
$$

which is symmetric in $\mathbf{m}$ and $\mathbf{m}'$, so detailed balance holds. The distribution $\pi$ is
therefore *stationary*: once the walkers are distributed like the posterior, they stay that way.
Provided the walker can eventually reach every region (the chain is *ergodic*), it also *converges*
to that distribution from any starting point. The early part of the chain, before it has converged,
is the **burn-in**.

If the proposal is *not* symmetric (for example, the "global" proposal below draws $\mathbf{m}'$
from the prior regardless of where we are), Hastings' correction multiplies the ratio by
$q(\mathbf{m}\,|\,\mathbf{m}')/q(\mathbf{m}'\,|\,\mathbf{m})$ to restore detailed balance.
</details>

<!-- cell -->

### 5.3 Watch the chain

The explorer below runs Metropolis-Hastings on the three-parameter sphere ($x_0$, depth, radius)
from Section 3. The chain starts at the prior mean (the grey square), deliberately far from the
answer. Press **Run**, then **▶** to watch it.

- **Top left:** the walk on the same depth–radius misfit landscape as before. The green line is the
  path of accepted moves, and grey crosses are proposals that were **rejected**.
- **Top middle/right:** histograms of the samples collected after the burn-in. These *are* our
  estimates of the posterior for depth and radius.
- **Bottom:** *trace plots*, each parameter against step number. The grey band is the burn-in,
  which we throw away.

<!-- code: mcmc_explorer -->

**Things to try**

1. Play the default run. How many steps does the chain need to reach the valley? Does the grey
   burn-in band cover that?
2. Set the step size to **0.5 m**. The acceptance rate shoots up, yet the chain is *worse*. Why?
3. Set it to **50 m**. Now almost every proposal is rejected. Look at the trace plots: what do the
   long flat stretches mean?
4. Look at the shape of the cloud of samples on the landscape. It is stretched along the valley:
   **depth and radius trade off**, because a deeper sphere needs to be bigger to produce the same anomaly.
   A single best-fit model (Section 3) cannot tell you this.
5. Change the random seed. Do the histograms change much? What does that tell you about chain length?

<!-- cell -->

### 5.4 Is the chain any good? Burn-in, autocorrelation and effective sample size

Consecutive samples in a Markov chain are **not independent**: each one is a small step from the last.
Three diagnostics are worth knowing.

- **Burn-in.** Discard the start of the chain, before it reached the high-probability region.
  Here we discard the first 20% of the steps.
- **Autocorrelation** $\rho(k)$. This is the correlation between the chain and a copy of itself shifted by
  $k$ steps. $\rho(0) = 1$, and the faster $\rho(k)$ falls to zero, the sooner the chain "forgets" where it was.
- **Effective sample size (ESS).** This says how many *independent* samples the correlated chain is worth:

$$
\text{ESS} \;=\; \frac{N}{1 + 2\sum_{k=1}^{\infty} \rho(k)}.
$$

$N$ is the number of samples kept. The denominator is the number of steps the chain needs to produce
one effectively new sample. Our estimate sums $\rho(k)$ until it first drops below zero.

Some people also **thin** the chain, keeping every 10th sample for example. That saves memory but never
adds information. The ESS is what matters.

The step size controls all of this. The figure runs three chains of 10,000 steps:

<!-- code: step_size_comparison -->

This is a **Goldilocks** problem:

- **Too small** (0.5 m): almost every step is accepted, but each one is tiny, so the chain diffuses
  slowly. The burn-in alone takes thousands of steps, and the autocorrelation barely decays.
- **Too large** (30 m): the proposals land far up the valley walls and are almost all rejected,
  so the chain sits still for hundreds of steps.
- **About right** (3 m): roughly **20–40% acceptance**, with the autocorrelation gone within a hundred
  or so steps. That gives the largest ESS for the same number of forward runs.

The best step depends on the *width of the posterior*, which is what we are trying to find. In practice
the step is tuned during burn-in. A neat trick is to shape the proposal using the Gauss-Newton estimate
of the posterior covariance from Section 3, as we will do for the 30-parameter basin in Section 10.
Haario et al. (2001) do this automatically ("adaptive Metropolis").

<!-- cell -->

### 5.5 Local versus global proposals, and multiple minima

In the explorer, switch **Proposal** to *global (draw from prior)*. Each proposal is now a completely
fresh model drawn from the prior, independent of where the chain is. That makes the steps very large.
Here the acceptance rate collapses to almost zero, because the prior is far wider than the posterior,
so a random model from the prior almost never fits the data.

So why would anyone use big jumps? Some misfit landscapes have **several separate valleys**
(several local minima: different models that fit the data almost equally well). A local walker
can get stuck in one valley for the whole run, and so can Gauss-Newton. Occasional large or global
jumps let a sampler hop between valleys. Our sphere has only one valley, so local steps win here.

**Cost.** Every step is one forward run. The run above used 3,000; a good reference answer below
uses 25,000. Gauss-Newton needed only a few tens (Section 3). Sampling is far more expensive than optimisation,
but in exchange we get the *whole* posterior: uncertainties, trade-offs, and the chance to notice
multiple solutions.

<!-- cell -->

### 5.6 The reference answer

With a well-tuned step and a long chain we can trust the result. We'll treat this long chain as the
**reference posterior** and compare the faster approximate methods of Sections 6–8 against it.

<!-- code: corner_plot -->

Read the corner plot as follows. The diagonal panels are the posterior of each parameter on its own
(its **marginal** distribution). The panels below the diagonal show pairs of parameters, and the star
marks the true model. The true values sit comfortably inside the clouds; they are not exactly at the
centre, because of the noise in the data. The depth–radius panel is a thin, tilted ellipse, a
correlation of about +0.94. The data constrain a *combination* of depth and radius much better than either
one alone. Section 7 will show why this matters for variational inference.

<details><summary>🧰 Aside: MCMC in practice — software</summary>

Our `metropolis_hastings` (in `gravinv/mcmc.py`) is about 40 lines of NumPy. In practice:

* [emcee](https://emcee.readthedocs.io): an *ensemble* MCMC sampler that only needs a function returning $\log p(\mathbf{m}|\mathbf{d})$, so you can wrap it round any forward model. Easy to try on this notebook's problems (`sphere.log_posterior`).
* [PyMC](https://www.pymc.io), [Stan](https://mc-stan.org/cmdstanpy/), [NumPyro](https://num.pyro.ai) and [BlackJAX](https://blackjax-devs.github.io/blackjax/) use **Hamiltonian Monte Carlo / NUTS**. These samplers use the posterior's *gradient* to make long, well-aimed moves, and they mix far better than a random walk in many dimensions.
* [ArviZ](https://python.arviz.org) (diagnostics: R-hat, effective sample size, trace plots) and [corner](https://corner.readthedocs.io) (corner plots like the ones in this notebook).
* Geophysics-specific: [BayesBay](https://bayes-bay.readthedocs.io) for *trans-dimensional* MCMC, where even the number of layers or cells is unknown. [dynesty](https://dynesty.readthedocs.io) (nested sampling) also computes the evidence $p(\mathbf{d})$ for comparing different model types.
</details>

> **🔗 Link to deep learning:** Training a neural network normally finds *one* best set of weights,
> just as Gauss-Newton finds one best model. Bayesian deep learning instead asks for the posterior
> over weights, and MCMC is the "gold standard" way to sample it (Goodfellow, Bengio & Courville, 2016,
> *Deep Learning*, Ch. 17, especially §17.3). With millions of weights, a random walk like ours is
> hopelessly slow, which is why the field relies on gradient-based samplers and on variational
> inference (our Section 7).

**Further reading:**
[Metropolis et al. (1953)](https://doi.org/10.1063/1.1699114) ·
[Hastings (1970)](https://doi.org/10.1093/biomet/57.1.97) ·
[Mosegaard & Tarantola (1995)](https://doi.org/10.1029/94JB03097) ·
[Sambridge & Mosegaard (2002)](https://doi.org/10.1029/2000RG000089) ·
[Chi Feng's interactive MCMC gallery](https://chi-feng.github.io/mcmc-demo/), where you can watch
Metropolis-Hastings, HMC and SVGD explore 2-D targets in your browser.
