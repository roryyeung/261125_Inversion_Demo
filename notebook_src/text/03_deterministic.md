# 3. Three unknowns: stepping downhill

Now we pretend we know only the density contrast ($\Delta\rho = 500$ kg/m³) and must find **three**
unknowns: the sphere's horizontal position $x_0$, its depth $z$ and its radius $R$. We collect them
into one *model vector*

$$\mathbf{m} = \begin{pmatrix} x_0 \\ z \\ R \end{pmatrix} \quad\text{(all in metres).}$$

A grid search with 100 values per parameter would need $100^3 = 10^6$ forward runs. That is fine
for a sphere, but hopeless for a model with thousands of cells. Instead we start somewhere and **walk
downhill on the misfit landscape** until we reach the bottom. This is the idea behind almost every
*deterministic* inversion, and behind the training of neural networks.

<!-- code: make_sphere -->

### The misfit landscape

As before, the **data misfit** measures how badly a model $\mathbf{m}$ explains the observations:

$$\Phi_d(\mathbf{m}) = \sum_{i=1}^{N} \left( \frac{d_i - g_i(\mathbf{m})}{\sigma_i} \right)^2
= \big(\mathbf{d} - G(\mathbf{m})\big)^T \mathbf{W}_d^T \mathbf{W}_d \big(\mathbf{d} - G(\mathbf{m})\big),
\qquad \mathbf{W}_d = \mathrm{diag}(1/\sigma_i).$$

In words: for each station $i$, take the difference between the observed gravity $d_i$ and the
gravity $g_i(\mathbf{m})$ predicted by the model, measure it in units of that reading's noise
$\sigma_i$, square it so that misses in either direction count, and add up over all $N$ stations.
The matrix form on the right says the same thing. $\mathbf{W}_d$ is the *data weighting matrix*: it
divides each residual by its standard deviation, so noisy readings count for less. If a model fits
the data exactly as well as the noise allows, each term is about 1 and **$\Phi_d \approx N$**.

We can't draw a 3-D landscape, so we show a **slice**: $\Phi_d$ as a function of depth and radius,
with $x_0$ held at its true value.

<!-- code: misfit_landscape -->

The minimum is not a round bowl but a **long, curved valley**. Along the valley floor a deeper sphere
with a bigger radius produces almost the same anomaly as a shallower, smaller one, so the data can't
tell them apart very well. This is a *trade-off* between parameters. Keep an eye on this valley: it
makes life hard for some methods and is the main feature of the uncertainty later on.

### Which way is downhill? The gradient and the Jacobian

The **gradient** $\nabla\Phi_d$ is the vector of slopes of the landscape, one per parameter:
$\partial\Phi_d/\partial m_j$ tells us how fast the misfit increases if we increase parameter $j$.
Differentiating $\Phi_d$ term by term with the chain rule gives

$$\frac{\partial \Phi_d}{\partial m_j} = -2 \sum_{i=1}^{N} \frac{d_i - g_i(\mathbf{m})}{\sigma_i^2}\,
\frac{\partial g_i}{\partial m_j}
\qquad\Longleftrightarrow\qquad
\nabla \Phi_d = -2\, \mathbf{J}^T \mathbf{W}_d^T \mathbf{W}_d \big(\mathbf{d} - G(\mathbf{m})\big).$$

- $\mathbf{d} - G(\mathbf{m})$ is the **residual**, what the model fails to explain.
- $\mathbf{W}_d^T\mathbf{W}_d = \mathrm{diag}(1/\sigma_i^2)$ weights each residual by how much we trust that reading.
- $\mathbf{J}$ is the **Jacobian** or *sensitivity matrix*: $J_{ij} = \partial g_i / \partial m_j$, the
  change in reading $i$ when parameter $j$ is nudged. Multiplying by $\mathbf{J}^T$ asks, for
  each parameter, "if I changed this, would it reduce the residuals?"

The columns of $\mathbf{J}$ are worth looking at. Each one is the *pattern* in the data that one
parameter can produce. Move the sliders to change the model at which $\mathbf{J}$ is evaluated. The
orange circles are a brute-force check (finite differences, explained in the aside below).

<!-- code: sensitivity_explorer -->

**What to notice.** Moving the sphere sideways ($x_0$) produces an antisymmetric pattern, which is
easy to distinguish from the others. Deepening it and enlarging it produce **similar, bell-shaped
patterns of opposite sign**: a bit more depth can be cancelled by a bit more radius. That is exactly
the valley in the landscape. When two columns of $\mathbf{J}$ look alike, the data can't separate
those two parameters.

### Method 1: steepest descent

The simplest strategy is to always step straight downhill, i.e. opposite to the gradient:

$$\mathbf{m}_{k+1} = \mathbf{m}_k - s\,\frac{\nabla\Phi_d(\mathbf{m}_k)}{\lVert\nabla\Phi_d(\mathbf{m}_k)\rVert}.$$

Here $k$ counts iterations, the fraction is a *unit vector* pointing downhill, and $s$ is the
**step length in metres**. With a **line search** we try the step, halve it if the misfit went *up*,
and make it 1.5× bigger after each success, so the step adapts to the terrain. Without one, every
step is exactly $s$ metres.

### Method 2: Gauss-Newton (Newton-Raphson for least squares)

In Section 2 we used Newton-Raphson in one dimension: use the slope *and the curvature* to jump
straight to the bottom of the local parabola, $m_{k+1} = m_k - \Phi'(m_k)/\Phi''(m_k)$. In many
dimensions the slope becomes the gradient and the curvature becomes the **Hessian matrix**
$\mathbf{H}$ (all the second derivatives $\partial^2\Phi/\partial m_j\partial m_l$), giving
$\mathbf{H}\,\Delta\mathbf{m} = -\nabla\Phi$. For a least-squares misfit the Hessian is
approximately $\mathbf{H} \approx 2\mathbf{J}^T\mathbf{W}_d^T\mathbf{W}_d\mathbf{J}$, which needs
only the Jacobian we already have. This gives the **Gauss-Newton** update (see e.g. Aster, Borchers &
Thurber, 2019), with no regularisation yet ($\alpha = 0$):

$$\big(\mathbf{J}^T\mathbf{W}_d^T\mathbf{W}_d\mathbf{J}\big)\,\Delta\mathbf{m}
= \mathbf{J}^T\mathbf{W}_d^T\mathbf{W}_d\big(\mathbf{d} - G(\mathbf{m}_k)\big),
\qquad \mathbf{m}_{k+1} = \mathbf{m}_k + \Delta\mathbf{m}.$$

The right-hand side is (minus half) the gradient: which way is downhill. The matrix on the left
describes how the landscape curves, so solving this small $3\times3$ linear system tells us **both
which way and how far** to go. In a long valley it points *along* the valley floor rather than
across it.

<details>
<summary><b>Show the maths: deriving Gauss-Newton from a Taylor expansion</b></summary>

Near the current model, approximate the forward model by a straight line (first-order Taylor expansion):

$$G(\mathbf{m}_k + \Delta\mathbf{m}) \approx G(\mathbf{m}_k) + \mathbf{J}\,\Delta\mathbf{m}.$$

Substitute this into the misfit, writing $\mathbf{r} = \mathbf{d} - G(\mathbf{m}_k)$ for the current residual:

$$\Phi_d(\mathbf{m}_k + \Delta\mathbf{m}) \approx (\mathbf{r} - \mathbf{J}\Delta\mathbf{m})^T\mathbf{W}_d^T\mathbf{W}_d(\mathbf{r} - \mathbf{J}\Delta\mathbf{m}).$$

This is a *quadratic bowl* in $\Delta\mathbf{m}$. Its minimum is where the derivative with respect to $\Delta\mathbf{m}$ is zero:

$$-2\mathbf{J}^T\mathbf{W}_d^T\mathbf{W}_d(\mathbf{r} - \mathbf{J}\Delta\mathbf{m}) = 0
\;\;\Rightarrow\;\; (\mathbf{J}^T\mathbf{W}_d^T\mathbf{W}_d\mathbf{J})\,\Delta\mathbf{m} = \mathbf{J}^T\mathbf{W}_d^T\mathbf{W}_d\,\mathbf{r}.$$

**What was thrown away?** The exact Hessian of $\Phi_d$ is

$$\frac{\partial^2\Phi_d}{\partial m_j \partial m_l} = 2\sum_i \frac{1}{\sigma_i^2}\frac{\partial g_i}{\partial m_j}\frac{\partial g_i}{\partial m_l}
\;-\; 2\sum_i \frac{r_i}{\sigma_i^2}\,\frac{\partial^2 g_i}{\partial m_j\,\partial m_l}.$$

Gauss-Newton keeps the first term ($2\mathbf{J}^T\mathbf{W}_d^T\mathbf{W}_d\mathbf{J}$) and drops the
second. The dropped term is small when the residuals $r_i$ are small (near a good fit) or when $G$
is nearly linear. Gauss-Newton never needs second derivatives of the physics, and
$\mathbf{J}^T\mathbf{W}_d^T\mathbf{W}_d\mathbf{J}$ is never negative, so the step always goes downhill.
</details>

### Race them

Choose a starting model and press **▶** to watch both methods walk. The left panel shows both paths
on the landscape. Remember it's a *slice* at the true $x_0$, but $x_0$ is changing too, so the paths
can appear to cut across contours. The middle panel shows $\Phi_d$ against iteration, and the dotted
line marks $\Phi_d = N$. The right panel shows the predicted gravity at the current iteration. The
legend counts iterations and **forward runs**, which measure how much work each method did.

**Things to try**

1. **Default start.** Gauss-Newton reaches the noise level in about 6 iterations. Steepest descent
   takes about 300 iterations, because it zig-zags down the narrow valley.
2. **Untick "line search".** Steepest descent now takes fixed 20 m steps. It reaches the valley and
   then bounces from side to side, never settling ($\Phi_d \approx 250$ after 300 iterations). Try
   other step sizes: small is slow, large is jumpy.
3. **Make Gauss-Newton misbehave.** With line search off, start at $x_0 = -800$, depth $= 500$,
   radius $= 250$ m. The first steps assume the problem is linear and badly overshoot: the model
   jumps to the edge of the allowed region and $\Phi_d$ shoots *up* past $10^5$ before it recovers
   after about 16 iterations. Turn the line search back on and it gets there smoothly in about 11.
   Newton's method is fast near the answer but needs care far from it.

<!-- code: descent_explorer -->

**Why is Gauss-Newton so much faster?** Steepest descent only feels the *slope* under its feet. In a
narrow valley the steepest direction points across the valley, not along it, so it zig-zags.
Gauss-Newton also uses the *curvature*, so it can see the shape of the valley and head along it.
Each Gauss-Newton iteration costs a bit more (it needs the whole Jacobian and solves a linear system),
but it needs far fewer of them.

Both methods only ever find **one model**, and which one depends on the starting point: they
converge to the bottom of whatever valley they start in. They also don't tell us how *uncertain*
that model is. Hold on to both points for Section 4.

<details>
<summary><b>Aside: the adjoint method, or how big codes get the gradient</b></summary>

Every downhill method needs the gradient $\nabla\Phi_d$ (and Gauss-Newton needs $\mathbf{J}$). There
are three ways to get it:

1. **Finite differences.** Nudge each parameter in turn and re-run the forward model:
   $\partial g_i/\partial m_j \approx [g_i(\mathbf{m} + h\mathbf{e}_j) - g_i(\mathbf{m})]/h$.
   This costs $M + 1$ forward runs for $M$ parameters: 4 for our sphere, but a million for a
   1,000,000-cell 3-D model. The explorer above reports this count.
2. **Analytic derivatives.** Differentiate the formula by hand, as `gravinv/forward.py` does for the
   sphere. That's only possible when the forward model *is* a formula.
3. **The adjoint method.** For forward models that solve a differential equation on a grid (ERT,
   seismic, and gravity on a mesh), you get the **whole gradient for the price of one extra
   simulation**, no matter how many parameters there are.

**Gravity as a PDE.** The gravitational potential $\phi$ satisfies Poisson's equation
$\nabla^2\phi = 4\pi G\rho$. Discretised on a grid, this becomes a linear system

$$\mathbf{A}\,\mathbf{u} = \mathbf{q}(\mathbf{m}),$$

where $\mathbf{u}$ is the potential at every grid node, $\mathbf{A}$ is the discrete Laplacian, and the
source $\mathbf{q}$ depends on the model (the density in each cell). The predicted data are read off
the solution by a matrix $\mathbf{P}$ that takes the vertical derivative at the stations:
$G(\mathbf{m}) = \mathbf{P}\mathbf{u}$. (In ERT the matrix itself depends on the model,
$\mathbf{A}(\mathbf{m})$, because conductivity sits inside $\nabla\cdot\sigma\nabla\phi$. The recipe
below handles that case too.)

**The direct approach.** Differentiating $\mathbf{A}\mathbf{u} = \mathbf{q}$ with respect to $m_j$ gives

$$\frac{\partial \mathbf{u}}{\partial m_j} = \mathbf{A}^{-1}\Big(\frac{\partial \mathbf{q}}{\partial m_j} - \frac{\partial \mathbf{A}}{\partial m_j}\mathbf{u}\Big),$$

which is one linear solve **per parameter**, no cheaper than finite differences. The gradient is

$$\frac{\partial\Phi_d}{\partial m_j} = -2\,\mathbf{r}^T\mathbf{W}_d^T\mathbf{W}_d\,\mathbf{P}\,\frac{\partial \mathbf{u}}{\partial m_j},
\qquad \mathbf{r} = \mathbf{d} - \mathbf{P}\mathbf{u}.$$

**The adjoint trick.** Group the terms differently. Everything to the left of $\mathbf{A}^{-1}$ is the
same for every $j$, so compute it **once** by solving the *adjoint equation*

$$\mathbf{A}^T\boldsymbol{\lambda} = \mathbf{P}^T\mathbf{W}_d^T\mathbf{W}_d\,\mathbf{r}.$$

Then every component of the gradient is just a cheap dot product:

$$\frac{\partial\Phi_d}{\partial m_j} = -2\,\boldsymbol{\lambda}^T\Big(\frac{\partial \mathbf{q}}{\partial m_j} - \frac{\partial \mathbf{A}}{\partial m_j}\mathbf{u}\Big).$$

That's one forward solve for $\mathbf{u}$ plus one adjoint solve for $\boldsymbol{\lambda}$, **whatever
the number of parameters**. Physically, the adjoint field $\boldsymbol{\lambda}$ comes from putting
the weighted data residuals back in as sources at the stations and "propagating them backwards" into
the model. For gravity, $\mathbf{A}$ is symmetric ($\mathbf{A}^T = \mathbf{A}$), so the adjoint solve
is just another gravity simulation.

If you need the full Jacobian rather than only the gradient, the same idea costs one adjoint solve
per *datum* (instead of one per *parameter*), which is a huge saving when there are far fewer data
than cells. ERT codes do exactly this, using reciprocity. Very large problems (seismic full-waveform
inversion) skip $\mathbf{J}$ entirely and use adjoint gradients with gradient-based optimisers.

*Further reading:* Plessix, R.-E. (2006), A review of the adjoint-state method for computing the gradient
of a functional with geophysical applications, *Geophys. J. Int.* 167, 495–503,
[doi:10.1111/j.1365-246X.2006.02978.x](https://doi.org/10.1111/j.1365-246X.2006.02978.x).
</details>

<details><summary>🧰 Aside: optimisation in practice — software</summary>

Our `gradient_descent` and `gauss_newton` (in `gravinv/deterministic.py`) are written out step by step for teaching. In practice:

* [`scipy.optimize.least_squares`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html) does damped Gauss-Newton (Levenberg-Marquardt, `method="lm"`) and trust-region versions with bounds. [`scipy.optimize.minimize(method="L-BFGS-B")`](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html) is the quasi-Newton workhorse used when only gradients are available.
* **Automatic differentiation** libraries, [JAX](https://docs.jax.dev) and [PyTorch](https://pytorch.org/docs/stable/autograd.html), compute Jacobians and gradients of any forward model written in them (reverse mode = the adjoint method). [Optimistix](https://docs.kidger.site/optimistix/) provides Gauss-Newton and Levenberg-Marquardt in JAX.
* For real gravity (and magnetic, DC resistivity, EM …) inversion, use a geophysical framework: [SimPEG](https://docs.simpeg.xyz) or [pyGIMLi](https://www.pygimli.org). Both implement exactly the regularised Gauss-Newton inversion of this notebook on 3-D meshes.
</details>

> **🔗 Link to deep learning:** Training a neural network is this same downhill walk. The misfit
> $\Phi_d$ is the *loss function*, the model parameters are the network *weights*, and steepest
> descent with step $s$ is *gradient descent* with a *learning rate*. Deep learning uses its
> stochastic variants (Goodfellow, Bengio & Courville, 2016, *Deep Learning*, §4.3 and §8.3,
> https://www.deeplearningbook.org). Networks have millions of weights, so the $M\times M$
> Gauss-Newton matrix is out of reach and second-order methods are rarely used (§8.6). The gradient
> itself is computed by **backpropagation** (§6.5), which is the adjoint method above applied to the
> network's layers: one forward pass, one backward pass, the whole gradient.
