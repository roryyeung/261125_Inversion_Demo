## 2. Inversion with one unknown, then two

We start as simply as possible. Suppose we already know where the sphere is ($x_0$), how big it is ($R$) and its density contrast ($\Delta\rho$). The only unknown is its **depth** $z$. The model is a single number, $\mathbf{m} = [z]$.

### 2.1 Measuring how well a model fits: the data misfit

For a trial depth we run the forward model and compare the predicted data $G(\mathbf{m})$ with the observed data $\mathbf{d}$. We need a single number that says how good the fit is. The standard choice is the **data misfit**:

$$\Phi_d(\mathbf{m}) \;=\; \sum_{i=1}^{N} \left(\frac{d_i - G_i(\mathbf{m})}{\sigma_i}\right)^2$$

In words: for each of the $N$ stations, take the **residual** (observed minus predicted), divide it by that measurement's **noise level** $\sigma_i$, square it, and add them all up.

* Dividing by $\sigma_i$ measures each misfit **in units of the noise**. A residual of 0.02 mGal is "one standard deviation" if $\sigma_i = 0.02$ mGal, and it counts the same as a residual of 0.1 mGal on a station whose noise is 0.1 mGal.
* **Squaring** makes positive and negative misfits count equally and punishes large misfits heavily.

**How small should $\Phi_d$ be?** If the model were exactly right, each residual would just be noise, about $\pm1\sigma$, so each squared term would average about 1 and $\Phi_d \approx N$. So:

| $\Phi_d / N$ | meaning |
|---|---|
| $\gg 1$ | the model does not explain the data |
| $\approx 1$ | the model fits the data **to within the noise**, which is the goal |
| $\ll 1$ | the model is fitting the noise itself (**over-fitting**): suspicious |

<details><summary><b>Show the maths:</b> the same thing in matrix form (as in the review paper)</summary>

Writing the data as a vector, the misfit is

$$\Phi_d = (\mathbf{d} - G(\mathbf{m}))^T\, W_d^T W_d\, (\mathbf{d} - G(\mathbf{m})), \qquad W_d = \mathrm{diag}(1/\sigma_1, \dots, 1/\sigma_N).$$

$W_d$ is the **data weighting matrix**. Multiplying the residual vector by $W_d$ divides each residual by its standard deviation. $\mathbf{r}^T\mathbf{r}$ is just the sum of squares, so the two forms are identical. Statisticians call $\Phi_d$ the **chi-squared** ($\chi^2$) statistic, and its expected value for the true model is $N$.
</details>

Use the slider to **be the inversion algorithm**: find the depth that makes $\Phi_d$ as small as possible.

<!-- code: misfit_1d_explorer -->

**Things to try**

* Find the minimum of the misfit curve. Does it sit exactly at the true depth (300 m)? (It shouldn't quite: the noise pulls it slightly away.)
* At the minimum, is $\Phi_d/N$ close to 1?
* The curve is **not symmetric**. It is very steep for shallow depths and flattens out for deep ones. Why? (Hint: compare how much the predicted curve changes when you move from 200 → 250 m and from 700 → 750 m.)

### 2.2 Grid search: try everything

The most obvious algorithm is to try many depths and keep the best. This is a **grid search**. It is foolproof in one dimension: it can't get stuck or diverge. But it costs one forward run per trial, and its precision is limited by the grid spacing.

<!-- code: grid_search_1d_explorer -->

### 2.3 Newton-Raphson: use the slope and the curvature

Can we be cleverer? At the minimum of $\Phi_d(z)$ the curve is flat, so its slope is zero:

$$\Phi_d'(z) = \frac{d\Phi_d}{dz} = 0.$$

So **minimising the misfit is the same as finding the root of its slope**, and the classic root-finder is **Newton-Raphson**. Starting from a guess $z_k$, we approximate the slope curve $\Phi_d'(z)$ by its **tangent line** at $z_k$ and jump to where that line crosses zero:

$$z_{k+1} = z_k - \frac{\Phi_d'(z_k)}{\Phi_d''(z_k)}$$

In words: the new depth is the old depth minus (slope ÷ curvature).

* $\Phi_d'$ (the **slope** or **gradient**) says which way is downhill.
* $\Phi_d''$ (the **curvature**) says how quickly the slope is changing, and so how far away the bottom is likely to be. A sharply curved bowl means "the bottom is close, take a small step"; a gently curved one means "take a big step".

<details><summary><b>Show the maths:</b> deriving the Newton-Raphson step from a Taylor series</summary>

Close to $z_k$, any smooth function looks like a straight line. A first-order Taylor expansion of the slope gives

$$\Phi_d'(z_k + \Delta z) \approx \Phi_d'(z_k) + \Phi_d''(z_k)\,\Delta z.$$

We want the slope at the new point to be zero, so we set this to zero and solve for the step: $\Delta z = -\Phi_d'(z_k)/\Phi_d''(z_k)$. Equivalently, we fit a **parabola** to $\Phi_d$ at $z_k$ (matching its value, slope and curvature) and jump to the bottom of the parabola. Near the answer the error roughly **squares** at every step ("quadratic convergence"), so the number of correct digits about doubles each iteration.

**How we get the derivatives here.** We use *finite differences*, i.e. we nudge the depth by $h = 0.5$ m and see how the misfit changes:
$\Phi_d' \approx [\Phi_d(z+h) - \Phi_d(z-h)]/2h$ and $\Phi_d'' \approx [\Phi_d(z+h) - 2\Phi_d(z) + \Phi_d(z-h)]/h^2$.
That costs 3 forward runs per iteration. (Section 3 shows faster ways.)
</details>

In the animation, the **top panel** shows the misfit curve and the iterates. The **bottom panel** shows the slope $\Phi_d'(z)$: the dashed tangent at the current iterate crosses zero (✕) at the next iterate. Press ▶ to watch.

<!-- code: newton_1d_explorer -->

**Things to try**

* Start at **250 m**. Newton-Raphson reaches the best depth in about five iterations (~18 forward runs). Compare that with how many grid points you needed for the same precision.
* Now start at **500 m**. It runs off to ever greater depths and **diverges**. In the shaded region, beyond about 420 m, the misfit curve bends the "wrong" way ($\Phi_d'' < 0$, it is concave). The tangent to the slope then points away from the minimum, and Newton-Raphson heads for where the slope goes to zero far away: the flat tail as $z\to\infty$.
* Find the boundary: what is the deepest starting depth that still converges? (It is about 375 m, *shallower* than the shaded region. Between about 380 and 420 m the curvature is still positive but very small, so "slope ÷ curvature" is a huge step that overshoots into the shaded region.)

**Lesson:** Newton-type methods are *fast* but *local*. They trust the local slope and curvature, and if the start is poor that trust is misplaced. Section 3 shows two standard fixes: an approximate curvature that is always positive (**Gauss-Newton**) and refusing steps that make things worse (a **line search**).

### 2.4 A first taste of Bayes: the answer is a distribution

So far we have looked for *the* best depth. But the data are noisy: with different noise we'd get a slightly different best depth. A more honest answer is a **probability distribution** for the depth.

If the noise is Gaussian (bell-shaped) and, before seeing the data, we consider all depths equally likely (a *flat prior*), the probability of each depth given the data is

$$p(z \mid \mathbf{d}) \;\propto\; \exp\!\left(-\tfrac{1}{2}\,\Phi_d(z)\right)$$

In words: **the lower the misfit, the more probable the depth**, and probability falls off exponentially as the misfit rises. ($\propto$ means "proportional to"; we scale the curve so its total area is 1.)

<details><summary><b>Show the maths:</b> why $\exp(-\Phi_d/2)$?</summary>

If the noise on station $i$ is Gaussian with standard deviation $\sigma_i$, the probability of observing $d_i$ when the true value is $G_i(z)$ is proportional to $\exp\!\big(-\tfrac12 (d_i - G_i(z))^2/\sigma_i^2\big)$. The noise at different stations is independent, so we multiply these probabilities together, which means *adding* the exponents:

$$p(\mathbf{d} \mid z) \propto \prod_i \exp\!\Big(-\tfrac12\tfrac{(d_i-G_i)^2}{\sigma_i^2}\Big) = \exp\!\Big(-\tfrac12\sum_i \tfrac{(d_i-G_i)^2}{\sigma_i^2}\Big) = \exp\!\big(-\tfrac12 \Phi_d(z)\big).$$

This is the **likelihood**. Bayes' rule (Section 4) says posterior ∝ likelihood × prior; with a flat prior, the posterior is just the likelihood. It also explains why least squares is the "right" misfit for Gaussian noise: the model with the smallest $\Phi_d$ is the most likely one.
</details>

<!-- code: posterior_1d_explorer -->

**Things to try:** double the noise. Roughly how does the width (standard deviation) of the posterior change? Then make the noise tiny. Does the peak move towards the true depth?

### 2.5 Two unknowns: depth *and* radius

Now suppose we don't know the radius either: $\mathbf{m} = [z, R]$. The misfit is now a function of two variables, a **misfit landscape** that we can draw as a contour map. Light colours are low misfit: valleys. The white star is the truth.

Move your model around the landscape with the sliders.

<!-- code: misfit_2d_explorer -->

**Things to try**

* Find the lowest point by hand. It's harder than in 1-D!
* The low-misfit region is a long, **curved valley** running from shallow-and-small to deep-and-large. A deeper sphere is further away, so it must be heavier (bigger) to give a similar peak. The data can tell these models apart only through the *width* of the anomaly. This **trade-off** between parameters is typical of inverse problems.
* Tick *"show a 15 × 15 grid search"*. 225 forward runs, and the best grid point is still only roughly right.

### 2.6 Why we need better algorithms: the curse of dimensionality

A grid search with $n$ trial values per unknown needs $n^d$ forward runs for $d$ unknowns. That number explodes:

<!-- code: grid_search_cost_table -->

Our forward model is about as cheap as forward models get. A real 3-D gravity, resistivity or seismic model might take seconds to hours per run and have thousands to millions of unknowns. Even the 30-unknown basin problem in Section 9 is impossible by grid search.

So we need algorithms that **use the shape of the landscape** to head straight for the low ground (Section 3), and algorithms that **map out the uncertainty without visiting every point** (Sections 5–7).

> **🔗 Link to deep learning:** Training a neural network means minimising a loss (the network's "misfit") over millions of weights, so grid search is out of the question and everything rests on gradients. Newton's method is the textbook *second-order* method, but deep learning rarely uses it. The Hessian (the many-dimensional $\Phi''$) is far too big to store, and, exactly as you saw above, where the curvature is negative Newton's method is drawn towards the wrong kind of flat point, such as saddle points (Goodfellow, Bengio & Courville, 2016, *Deep Learning*, Ch. 4.3 and 8.6.1).
