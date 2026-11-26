# Gravity Inversion Demo — notes for Claude

An **interactive Jupyter notebook that teaches geophysical inversion to 2nd/3rd-year
geophysics undergraduates**, using synthetic gravity surveys. It compares a deterministic
iterative inversion (steepest descent vs Gauss-Newton / Newton-Raphson) with stochastic
inversions (MCMC, ES-MDA, variational inference: Gaussian VI + SVGD).

## Layout

```
gravinv/                  helper package: all complexity lives here
  forward.py              gravity physics: sphere_gz, basin_gz (+ analytic Jacobians)
  problems.py             InverseProblem container; make_sphere_problem, make_basin_problem
  deterministic.py        gradient_descent, gauss_newton, linearised_covariance, l_curve,
                          roughness_matrix, finite_difference_jacobian
  mcmc.py                 metropolis_hastings, autocorrelation, effective_sample_size
  esmda.py                es_mda
  variational.py          gaussian_vi (mean-field / full-rank), svgd
  plotting.py             shared plots + fixed method COLORS/LABELS (use these!)
  widgets_base.py         Explorer (controls + compute + draw + Play/iteration slider)
  explore_*.py            one module of interactive explorers per notebook topic
notebook_src/text/NN_name.md   section prose (Markdown) — edit words here
notebook_src/code/NN_name.py   section code cells, each headed "# %% <name>" (percent format)
notebook_src/images/           images used by the Markdown (embedded as attachments at build)
build_notebook.py              assembles text/ + code/ -> Gravity_Inversion_Demo.ipynb (--execute to smoke-test)
tools/split_sections.py        one-off migration from the old single-file CELLS format
tests/                    pytest suite
docs/references.md        verified reference list (DOIs checked); included at the end of section 11
docs/software.md          verified package list (checked 2026-11-25); included (collapsed) in section 11
docs/Review_Papers/       local background reading — git-ignored; never commit, mention or cite it
```

**Never hand-edit `Gravity_Inversion_Demo.ipynb`.** Edit `notebook_src/` and re-run `python build_notebook.py`.

**Text and code are kept separate (user's request — separation of concerns).** Prose lives only in
`text/NN_name.md`; code only in `code/NN_name.py`. Directives in the Markdown (HTML comments):
`<!-- code: name -->` inserts that code cell, `<!-- cell -->` starts a new Markdown cell,
`<!-- include: path -->` pastes another Markdown file (e.g. `../../docs/references.md`).
Every code cell must be placed exactly once (the build fails otherwise). Code cell names describe
what the cell does (e.g. `mcmc_explorer`). Images: `![caption](../images/file.png)` (relative to the
.md file) — embedded as cell attachments so they work in Jupyter, Colab and GitHub; prefer Markdown
image syntax over `<img>` tags (attachment support in raw HTML varies by front-end).

## Notebook storyline (section files)

| Section (text/ + code/) | Content | Explorer module |
|---|---|---|
| 00_intro | title, Colab/local setup, imports, what is inversion | — |
| 01_forward | gravity of a sphere, sliders, non-uniqueness (only mass R³Δρ matters) | explore_basics |
| 02_low_dim | 1 unknown (depth): misfit curve, grid search, 1-D Newton-Raphson tangents, 1-D posterior; 2 unknowns (depth, radius): misfit surface, cost of grid search ∝ nᵈ | explore_basics |
| 03_deterministic | 3 unknowns (x0, depth, radius): steepest descent vs Gauss-Newton paths on the misfit surface; line-search toggle; sensitivities; **aside: adjoint method** | explore_deterministic |
| 04_bayes_bridge | regularisation ⇔ Gaussian prior (MAP), Bayes' rule, why sample | — |
| 05_mcmc | Metropolis-Hastings: step size, local/global proposals, trace, ESS | explore_mcmc |
| 06_esmda | ES-MDA ensemble evolution, number of assimilations | explore_esmda |
| 07_variational | Gaussian VI (mean-field vs full-rank), ELBO; SVGD particles | explore_variational |
| 08_compare_sphere | all posteriors overlaid + cost table (forward runs) | explore_compare |
| 09_basin_deterministic | basin forward model, Tikhonov α slider, L-curve, wrong-Δρ "what if" | explore_deterministic |
| 10_basin_uncertainty | stochastic methods on the 30-parameter basin | explore_compare |
| 11_summary | summary table, exercises, further reading (from docs/references.md) | — |

## Conventions (user's explicit preferences)

- **Readable over fast.** Plain loops and spelled-out physics are fine; no clever vectorisation
  tricks that obscure the idea. Docstrings explain *what it means*, not just what it does.
- **Hide complexity in `gravinv/`**; notebook code cells stay short (typically 1–5 lines:
  build a problem, call an explorer).
- **Physical units wherever possible** (metres, kg/m³, mGal). Step sizes, proposal widths, etc.
  are in metres. Internal whitening (VI/SVGD) is an implementation detail — inputs/outputs physical.
- **Explain all maths clearly.** Every equation gets a plain-English sentence saying what each
  symbol means and why it matters. Longer derivations go in collapsible boxes:
  `<details><summary>Show the maths: …</summary> … </details>`.
  Asides (e.g. the adjoint method) use the same `<details>` pattern titled "Aside: …".
- **Notation** is the standard regularised-inversion notation (cite only published refs, e.g. Oldenburg & Li 2005;
  Aster, Borchers & Thurber 2019): d = G(m),
  Φd = (d − G(m))ᵀ W_dᵀ W_d (d − G(m)) with **W_d = diag(1/σ)**,
  Φ = Φd + αΦm, Φm = mᵀRm, Gauss-Newton update (Jᵀ W_dᵀ W_d J + αR)Δm = Jᵀ W_dᵀ W_d (d − G(m_k)) − αR(m_k − m_ref),
  Bayes p(m|d) ∝ p(d|m) p(m). Call it "Gauss-Newton (Newton-Raphson for least squares)".
- **Link to deep learning** (user request): each method section ends with a brief (2–4 sentence)
  `> **🔗 Link to deep learning:** …` callout, citing Goodfellow, Bengio & Courville (2016),
  *Deep Learning*, MIT Press, https://www.deeplearningbook.org (cite chapter/section). Mapping:
  Φ ↔ loss function; steepest descent ↔ (stochastic) gradient descent, learning rate (Ch. 4.3, 8.3);
  line search / step size ↔ learning-rate schedules; Gauss-Newton/Newton ↔ second-order methods (8.6);
  adjoint method ↔ backpropagation / reverse-mode autodiff (6.5); Tikhonov αΦm ↔ L2 weight decay,
  and regularisation ⇔ prior ↔ MAP view of weight decay (7.1, 5.6); overfitting the noise
  (Φd < N) ↔ overfitting / early stopping (7.8); MCMC ↔ Ch. 17; VI/ELBO ↔ Ch. 19 and VAEs (20.10.3);
  Adam (8.5.3) is literally used in our VI; ES-MDA ↔ derivative-free, ensemble-based learning (loose analogy —
  say so). Keep these brief: one callout per section, no more.
- Each method section has a collapsible `🧰 Aside: … in practice — software` box (before the deep-learning
  callout) linking real packages; links must come from docs/software.md (verified). Section 11 has a
  software table + the seismic-is-harder aside.
- Positivity via **hard bounds** (clip / reject), not log transforms.
- Interactivity: ipywidgets + inline matplotlib via `widgets_base.Explorer` (works in Jupyter
  **and** Google Colab). Iterative methods get a ▶ Play + iteration slider. Cheap → `auto=True`;
  anything > ~1 s → `auto=False` (Run button).
- Use `plotting.COLORS` / `LABELS` for methods (fixed colour per method, colour-blind safe);
  black = truth/data. Don't invent new method colours.
- Dependencies: **numpy, matplotlib, ipywidgets only** (no scipy/emcee/pymc/torch). Must work on
  NumPy 1.26 *and* 2.x (e.g. no `np.trapezoid`).

## Known facts / gotchas

- Gravity is linear in density, so the sphere problem inverts for geometry (x0, depth, radius) with
  Δρ known; radius and Δρ trade off exactly (only mass matters).
- Verified behaviour (seed defaults): sphere truth x0=60, depth=300, radius=150 m, Δρ=500, noise 0.02 mGal.
  MCMC reference posterior sd ≈ [4.4, 8.0, 2.1] m, depth–radius correlation ≈ 0.94.
  ES-MDA needs ~16 assimilations (4 is visibly wrong — good teaching point).
  Mean-field VI underestimates sd (correlations); SVGD needs its decaying step size.
- Basin: 30 columns, Δρ = −400 kg/m³, noise 0.15 mGal. With first-difference R: α ≈ 1.5e-3 gives Φd ≈ N
  (discrepancy principle); the L-curve corner is α ≈ 1e-4–3e-4 (Φd ≈ 21, lowest RMS error); α = 1e-7 fits the noise.
  MCMC needs the Gauss-Newton (Laplace) covariance as proposal (`proposal_cov=`), ~20 s for 50k steps.
- The base conda env on this machine has NumPy 1.26 with SciPy 1.18 (mismatch warning) — we don't use SciPy.
  `environment.yml` defines a clean env.

- **nbclient/nbconvert race:** headless kernel execution occasionally misses the "idle" message after a
  cell that displays ipywidgets and silently waits the full per-cell timeout (looks like a stall, kernel
  idle). Real Jupyter/VS Code are unaffected. Use `--execute` (in-process IPython) for smoke tests.

## Commands

```bash
python -m pytest -q                       # tests
python build_notebook.py                  # rebuild the notebook
python build_notebook.py --execute        # rebuild + run all code cells in-process (~90 s smoke test)
python build_notebook.py --execute-kernel # same through a real Jupyter kernel (nbclient) — see gotcha below
jupyter lab Gravity_Inversion_Demo.ipynb
```
