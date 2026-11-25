## 1. The forward problem: gravity of a buried sphere

### Forward vs inverse

Every geophysical survey links two things:

* the **model** $\mathbf{m}$: what is underground (where a body is, how big it is, how dense it is), and
* the **data** $\mathbf{d}$: what we measure at the surface (here, small changes in the pull of gravity).

The **forward problem** is the physics that predicts the data from the model:

$$\mathbf{d} = G(\mathbf{m})$$

Read this as "the data are what the physics $G$ predicts for the model $\mathbf{m}$". The forward problem has one right answer: if you know what is underground, there is exactly one gravity profile it produces.

The **inverse problem** goes the other way: given measured $\mathbf{d}$, find $\mathbf{m}$. That is much harder, because

1. the data contain **noise**, so no model will fit them exactly,
2. **many different models can fit the data equally well** (non-uniqueness, below), and
3. $G$ is usually **non-linear**, so we can't simply "divide by $G$".

The rest of this notebook is about ways of tackling those three problems. First we need a forward model.

<!-- cell -->

### The physics

Imagine a sphere of dense rock (for example an ore body) buried in lighter rock. Compared with its surroundings it has an **excess mass**

$$M = \tfrac{4}{3}\pi R^3\,\Delta\rho$$

where $R$ is its radius (m) and $\Delta\rho$ its **density contrast**: how much denser it is than the surrounding rock (kg/m³).

Newton's law of gravitation says this extra mass pulls on a gravimeter at the surface with an extra acceleration $g = GM/r^2$, where $G = 6.674\times10^{-11}$ m³ kg⁻¹ s⁻² is the gravitational constant and $r$ is the distance from the sphere's centre to the instrument. A uniform sphere pulls exactly as if all its mass sat at its centre.

A gravimeter measures only the **vertical** part of this pull, $g_z$. Earth's own gravity (about 9.81 m/s²) points straight down and is a million times larger than our anomaly, so a small sideways pull barely changes the total. Only the part along the vertical adds to what we measure. For an instrument at horizontal position $x$ above a sphere centred at $x_0$ and depth $z$:

$$g_z(x) = \frac{G\,M\,z}{\big((x-x_0)^2 + z^2\big)^{3/2}}$$

| Symbol | Meaning | Units |
|---|---|---|
| $x$ | position of the gravity station along the profile | m |
| $x_0$ | horizontal position of the sphere's centre | m |
| $z$ | depth to the sphere's centre (positive downwards) | m |
| $R$, $\Delta\rho$ | radius and density contrast; together they give the mass $M$ | m, kg/m³ |
| $g_z$ | vertical gravity anomaly | mGal |

Gravity anomalies are tiny, so geophysicists use the **milligal**: 1 mGal = 10⁻⁵ m/s², about one millionth of Earth's gravity. Our sphere produces about half a milligal.

<details><summary><b>Show the maths:</b> where the $z/r^3$ comes from</summary>

The total pull has magnitude $GM/r^2$ and points from the instrument towards the sphere's centre. The vertical part is the total multiplied by the cosine of the angle between that direction and the vertical, which is $\cos\theta = z/r$. So

$$g_z = \frac{GM}{r^2}\cdot\frac{z}{r} = \frac{GMz}{r^3}, \qquad r = \sqrt{(x-x_0)^2 + z^2}.$$

Directly above the sphere ($x = x_0$, so $r = z$) this gives the peak value $g_z^{\max} = GM/z^2$. The anomaly falls to half its peak at a horizontal distance of about $0.77\,z$ from the centre. So **deeper bodies give broader, weaker anomalies**. Keep that in mind; it is the key to finding depth.
</details>

The code for this formula is a few lines in `gravinv/forward.py` (function `sphere_gz`). Use the sliders below to explore it.

<!-- code: forward_explorer -->

**Things to try**

* Move the sphere **deeper**. The peak gets smaller (it falls as $1/z^2$) *and* wider. Which of the two would you trust more to tell you the depth?
* Move $x_0$. The anomaly is always centred directly above the sphere.
* Turn up the **data noise**. Real gravimeters (and the corrections applied to their readings) have errors of roughly 0.01–0.05 mGal. How deep can the sphere go before its anomaly is lost in the noise?

<!-- cell -->

### Non-uniqueness: different spheres, identical data

Look at the formula again. $R$ and $\Delta\rho$ appear **only through the mass** $M = \tfrac{4}{3}\pi R^3 \Delta\rho$. A small, very dense sphere and a large, less dense sphere with the same mass, at the same place, produce **exactly** the same gravity profile.

Tick *"show a twin sphere with the same mass"* above and drag the twin's radius. The twin's density is adjusted automatically, $\Delta\rho_{\rm twin} = \Delta\rho\,(R/R_{\rm twin})^3$, and its curve (dashed) lies exactly on top of the original.

No amount of gravity data, however accurate, can tell these two apart. This is **non-uniqueness**, and it is not a quirk of spheres. For gravity it is a theorem: any gravity field measured at the surface can be produced by infinitely many different density distributions beneath it (see Blakely, 1995, in the further reading).

The way out is **outside information**. Suppose density measurements on rock samples tell us the body is about 500 kg/m³ denser than its host. Then $\Delta\rho$ is known and $R$ can be found. **From here on we take $\Delta\rho = 500$ kg/m³ as known.** Our synthetic "true" sphere sits at $x_0 = 60$ m, depth 300 m, with radius 150 m, and the data have 0.02 mGal of random noise.

Adding information that the data can't provide is something we will do again and again, under different names: *fixing* a parameter (here), *regularisation* (Section 3) and the *prior* (Section 4).

<!-- cell -->

> **🔗 Link to deep learning:** A neural network is also a forward model, $\text{prediction} = G(\mathbf{m})$, where the "model" $\mathbf{m}$ is its millions of weights. **Training** the network is an inverse problem: find the weights that make predictions match the training data. The network's non-uniqueness is much stronger than our sphere's: many different weight settings fit the training data equally well, which is why regularisation matters so much there too (Goodfellow, Bengio & Courville, 2016, *Deep Learning*, Ch. 5.2 and 7).
