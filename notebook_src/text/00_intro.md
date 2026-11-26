# Geophysical inversion with gravity data
### From "stepping downhill" to Bayesian uncertainty — an interactive introduction

Geophysicists rarely measure the thing they actually want. We measure **gravity at the
surface**, but we want to know **what is buried underneath**. Working backwards from
measurements to the Earth model that caused them is called **inversion**.

In this notebook you will invert synthetic gravity surveys over (1) a buried sphere and
(2) a sedimentary basin, using two families of methods:

| Family | Question it answers | Methods here |
|---|---|---|
| **Deterministic** (optimisation) | *What is the single best-fitting model?* | steepest descent, Gauss-Newton (Newton-Raphson) |
| **Stochastic** (Bayesian) | *Which models are consistent with the data, and how sure are we?* | MCMC, ES-MDA, variational inference (Gaussian VI, SVGD) |

**By the end you should be able to**

1. explain the difference between the forward problem and the inverse problem;
2. describe a misfit function and why inversion = minimising it;
3. explain why Gauss-Newton converges in far fewer steps than steepest descent;
4. explain why regularisation is needed and how it is the same thing as a prior;
5. describe, in words, how MCMC, ES-MDA and variational inference estimate uncertainty,
   and what each costs.

**How to use this notebook.** Run the cells in order (`Shift` + `Enter`). Most figures have
**sliders** — move them and watch the picture update. Iterative methods have a **▶ Play**
button and an iteration slider so you can watch the algorithm work step by step. Cells
marked *Run* do a heavier calculation when you press the button. Boxes like the one below
hide optional maths — click to open.

<details><summary>Show the maths: notation used throughout</summary>

* $\mathbf{m}$ — the **model**: the unknown numbers describing the Earth (e.g. depth and radius of a sphere).
* $\mathbf{d}$ — the **data**: the gravity measurements, one per station.
* $G(\mathbf{m})$ — the **forward model**: physics that predicts the data a model *would* produce.
* $\sigma_i$ — the standard deviation of the noise on measurement $i$.
* $\Phi_d$ — the **data misfit**: how badly a model's predictions disagree with the data.

This is the standard notation for regularised inversion in geophysics (e.g. Oldenburg & Li, 2005;
Aster, Borchers & Thurber, 2019; full references in Section 11), so you can read those alongside this notebook.
</details>

<!-- cell -->

## Setup

The helper code lives in the `gravinv` package next to this notebook, so the cells you see
stay short. You are encouraged to open the `gravinv/*.py` files — they are written to be read.

**On Google Colab**, the first cell downloads the package. Running locally, it does nothing.

<!-- code: colab_setup -->

<!-- code: imports -->
