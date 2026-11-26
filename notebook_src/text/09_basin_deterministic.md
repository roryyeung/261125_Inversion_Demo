# 9. A sedimentary basin: many unknowns and regularisation

So far the sphere had only three unknowns. Real inversions usually describe the subsurface with many
**cells**. Here is a classic gravity problem: how deep is a sedimentary basin?

- The basin is split into **30 vertical columns**, each 100 m wide. The unknown in each column is
  the **depth to basement** $h_j$, so the model is $\mathbf{m} = (h_1, h_2, \dots, h_{30})$, all in metres.
- The sediments are lighter than the basement rock beneath them. We assume their **density contrast is
  known**: $\Delta\rho = -400$ kg/m³. The negative sign means the basin produces a gravity *low*.
- We measure gravity at $N = 41$ stations along a profile that extends beyond the basin edges.
- Each column is a 2-D rectangle running a long way along strike (into the page), and the gravity
  of the basin is the sum of its columns.

<details>
<summary><b>Show the maths: gravity of a rectangular column</b></summary>

For a 2-D body (infinitely long along strike) with density contrast $\Delta\rho$, the vertical
gravity at a station at $x$ on the surface is

$$g_z(x) = 2G\Delta\rho \iint_{\text{body}} \frac{z'}{(x'-x)^2 + z'^2}\,dx'\,dz',$$

where $G$ is the gravitational constant and $(x', z')$ runs over the body (depth $z'$ positive downwards).
The fraction says that mass directly below the station, at shallow depth, pulls hardest. For a rectangle
from $x_1$ to $x_2$ and from the surface down to depth $h$, the integral can be done exactly:

$$g_z = 2G\Delta\rho\,\big[F(a_2,h) - F(a_1,h) - F(a_2,0) + F(a_1,0)\big],
\quad F(a,z) = z\arctan\frac{a}{z} + \frac{a}{2}\ln(a^2+z^2),\quad a_k = x_k - x.$$

The sensitivity to the depth of the column, one entry of the Jacobian, is simply the gravity of a
thin horizontal strip at the column's base:

$$\frac{\partial g_z}{\partial h} = 2G\Delta\rho\left[\arctan\frac{a_2}{h} - \arctan\frac{a_1}{h}\right].$$

Deep columns have small, broad sensitivities, so gravity "sees" deep structure only blurrily. A very
wide column reproduces the familiar Bouguer slab $g_z = 2\pi G\Delta\rho h$. Both formulas are in
`gravinv/forward.py` and are checked against numerical integration in the tests.
</details>

<!-- code: make_basin -->

### The forward problem

Change the shape of the basin and watch the gravity low. Notice how **smooth** the gravity profile is,
even when the basin has a sharp fault. And notice that a deeper basin changes the *size* of the low
far more than its *shape*.

<!-- code: basin_forward_explorer -->

### Why we need regularisation

We have 30 unknowns and 41 noisy data. That sounds like enough, but the data are **not independent**:
neighbouring columns produce almost identical, smooth gravity patterns (their Jacobian columns look
alike, as depth and radius did for the sphere). Many different, often wildly jagged, basins fit the
data equally well. If we just minimise $\Phi_d$, the inversion is free to invent spikes that chase the
noise. The problem is **non-unique** and **unstable**.

The standard cure is **Tikhonov regularisation**: add a penalty for models we consider implausible,
and minimise

$$\Phi(\mathbf{m}) = \Phi_d(\mathbf{m}) + \alpha\,\Phi_m(\mathbf{m}),
\qquad \Phi_m = (\mathbf{m} - \mathbf{m}_{\text{ref}})^T\,\mathbf{R}\,(\mathbf{m} - \mathbf{m}_{\text{ref}}).$$

- $\Phi_d$ is the data misfit, as before: fit the data.
- $\Phi_m$ is the **model norm**: keep the model simple. Two common choices of the matrix $\mathbf{R}$:
  - **Smoothness** ($\mathbf{R} = \mathbf{D}^T\mathbf{D}$ with $\mathbf{D}$ the first-difference matrix):
    $\Phi_m = \sum_j (h_{j+1} - h_j)^2$ penalises jumps between neighbouring columns.
  - **Damping** ($\mathbf{R} = \mathbf{I}$): $\Phi_m = \sum_j (h_j - 400\text{ m})^2$ penalises
    distance from a reference model $\mathbf{m}_{\text{ref}}$ (a flat 400 m basin).
- $\alpha$ is the **regularisation weight**: how much we care about simplicity compared with fitting the data.

Gauss-Newton works exactly as before, now including the penalty. This is the full regularised update
(see e.g. Oldenburg & Li, 2005; Aster, Borchers & Thurber, 2019):

$$\big(\mathbf{J}^T\mathbf{W}_d^T\mathbf{W}_d\mathbf{J} + \alpha\mathbf{R}\big)\,\Delta\mathbf{m}
= \mathbf{J}^T\mathbf{W}_d^T\mathbf{W}_d\big(\mathbf{d} - G(\mathbf{m}_k)\big) - \alpha\mathbf{R}\,(\mathbf{m}_k - \mathbf{m}_{\text{ref}}).$$

Compared with Section 3 there are two new terms. On the left, $\alpha\mathbf{R}$ adds the penalty's
curvature, which makes the matrix well-conditioned so that a sensible solution exists. On the right,
$-\alpha\mathbf{R}(\mathbf{m}_k - \mathbf{m}_{\text{ref}})$ is the penalty's own "downhill" pull towards
a simpler model.

<details>
<summary><b>Show the maths: where the extra terms come from</b></summary>

Repeat the Taylor-expansion derivation of Section 3, but minimise
$\Phi_d(\mathbf{m}_k + \Delta\mathbf{m}) + \alpha\Phi_m(\mathbf{m}_k + \Delta\mathbf{m})$.
The penalty is already quadratic in $\mathbf{m}$, so no approximation is needed for it:

$$\frac{\partial}{\partial \Delta\mathbf{m}}\Big[\alpha(\mathbf{m}_k + \Delta\mathbf{m} - \mathbf{m}_{\text{ref}})^T\mathbf{R}(\mathbf{m}_k + \Delta\mathbf{m} - \mathbf{m}_{\text{ref}})\Big]
= 2\alpha\mathbf{R}(\mathbf{m}_k - \mathbf{m}_{\text{ref}}) + 2\alpha\mathbf{R}\,\Delta\mathbf{m}.$$

Adding this to the derivative of the linearised data term and setting the sum to zero gives the
update above (after dividing everything by 2).
</details>

### Choosing α: the L-curve and the discrepancy principle

Small $\alpha$ fits the data closely but gives a rough, noisy model. Large $\alpha$ gives a very simple
model that no longer fits. Plotting $\Phi_m$ against $\Phi_d$ for many values of $\alpha$ traces out an
**L-curve** (Hansen, 1992, [doi:10.1137/1034115](https://doi.org/10.1137/1034115)). Its corner is a good
compromise. A second rule, the **discrepancy principle**, says: since $\Phi_d \approx N$ when a model fits
the data *to within the noise*, choose the $\alpha$ that gives $\Phi_d = N$. Fitting any better means
fitting the noise. **Occam's inversion** (Constable, Parker & Constable, 1987,
[doi:10.1190/1.1442303](https://doi.org/10.1190/1.1442303)) puts it as "find the smoothest model that fits
the data to the noise level".

Move the α slider and press **▶** to watch Gauss-Newton converge for that α (it starts from a flat
400 m basin). The big blue dot shows where your α sits on the L-curve.

**Things to try**

1. **α = 10⁻⁷ (tiny).** $\Phi_d \approx 19$, which is well below $N = 41$: the model is **fitting the
   noise**. It fits the data beautifully but has spurious spikes, e.g. near $x \approx 250$ m. This is
   *over-fitting*.
2. **α ≈ 1.5 × 10⁻³.** $\Phi_d \approx N$, the discrepancy principle. The model is smooth and close to
   the truth, though it rounds off the sharp fault, because a smoothness penalty dislikes jumps.
3. **α = 0.1 (large).** Far too smooth. The basin is too shallow and too wide, and $\Phi_d$ is over 1000.
4. **Switch R to damping** (try α ≈ 10⁻⁵). This changes *what "simple" means*: the model is now pulled
   towards 400 m wherever the data are weak, instead of being smoothed. The choice of regulariser is
   a choice about geology, not just mathematics.

<!-- code: regularisation_explorer -->

### What if our assumed density is wrong?

We assumed $\Delta\rho = -400$ kg/m³. What if the sediments are actually less (or more) dense? The
data below were generated with the true $\Delta\rho = -400$ kg/m³. The inversion (α = 10⁻⁴) uses
whatever density contrast you choose.

Think about the Bouguer slab, $g_z = 2\pi G\Delta\rho\,h$: gravity depends on the **product** of density
contrast and thickness. Try **Δρ = −600 kg/m³**. The inversion simply makes the basin much
shallower (about 470 m instead of about 800 m), **and the data are fitted just as well**
($\Phi_d \approx N$). No amount of regularisation can fix this. The gravity data cannot tell depth and
density apart, just as they couldn't separate radius and density for the sphere. Now try
**Δρ = −300 kg/m³**. The basin has to become much deeper (about 1200 m), and here the fit starts to
suffer, because the smoothness penalty resists such a deep, steep-sided trough. Only *outside
information* (a borehole, density logs, seismic) can pin down the density. Such information enters an
inversion as a fixed parameter, a constraint, or a **prior** (Section 4).

<!-- code: density_explorer -->

<details><summary>🧰 Aside: gravity inversion in practice — software</summary>

* [Harmonica](https://www.fatiando.org/harmonica) (Fatiando a Terra) provides gravity and magnetic forward models (prisms, tesseroids, point sources) and standard processing such as Bouguer and terrain corrections. Use it to check your own forward code.
* [SimPEG](https://docs.simpeg.xyz) (with its [gravity tutorials](https://simpeg.xyz/user-tutorials/gravity-index)) and [pyGIMLi](https://www.pygimli.org) do full 3-D regularised inversion, with depth weighting (Li & Oldenburg, 1998), smoothness and compactness regularisers, and automatic choice of α.
* [PyLops](https://pylops.readthedocs.io) handles very large *linear* inverse problems without ever building the matrix $\mathbf{G}$.
* [CoFI](https://cofi.readthedocs.io) connects one inverse problem to many solvers (SciPy optimisers, emcee, BayesBay, PyTorch …). It is a good way to repeat this notebook's comparisons on new problems, such as the ready-made test problems in [Espresso](https://geo-espresso.readthedocs.io).
</details>

> **🔗 Link to deep learning:** Tikhonov regularisation with $\mathbf{R} = \mathbf{I}$ is exactly the
> **L2 weight decay** used to train neural networks, and α is a *hyperparameter* tuned much like ours
> (Goodfellow, Bengio & Courville, 2016, *Deep Learning*, §7.1, https://www.deeplearningbook.org).
> Fitting the noise ($\Phi_d < N$) is what machine-learning people call **over-fitting**. Their
> discrepancy principle is a held-out validation set, and stopping the iterations early is itself a
> form of regularisation ("early stopping", §7.8). Goodfellow et al. also show that weight decay is
> equivalent to a Gaussian *prior* on the weights (§5.6.1), the same bridge we crossed in Section 4.
> It's why the stochastic methods can take over in the next section.
