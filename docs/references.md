## Further reading / References

*Links and bibliographic details checked against Crossref, arXiv, publisher pages and the live URLs (November 2026). "No DOI" means the work has none, not that a DOI is missing.*

### 1. General inverse theory textbooks

- Tarantola, A. (2005). *Inverse Problem Theory and Methods for Model Parameter Estimation*. SIAM, Philadelphia. [doi](https://doi.org/10.1137/1.9780898717921) · [free PDF (archived copy of author's IPGP page)](https://web.archive.org/web/20230510142833/https://www.ipgp.fr/~tarantola/Files/Professional/Books/InverseProblemTheory.pdf) — The standard text on the probabilistic (Bayesian) view of inversion. Chapters 1–2 are a good place to start.
- Menke, W. (2018). *Geophysical Data Analysis: Discrete Inverse Theory* (4th ed.). Academic Press/Elsevier. [doi](https://doi.org/10.1016/C2016-0-05203-8) — The easiest textbook on least squares, damping and resolution, with MATLAB examples.
- Aster, R. C., Borchers, B. & Thurber, C. H. (2019). *Parameter Estimation and Inverse Problems* (3rd ed.). Elsevier. [doi](https://doi.org/10.1016/C2015-0-02458-3) — A clear, worked treatment of the SVD, Tikhonov regularisation and nonlinear inversion. It closely follows this notebook's linear-algebra approach.
- Snieder, R. & Trampert, J. (1999). Inverse problems in geophysics. In A. Wirgin (ed.), *Wavefield Inversion*, CISM Courses and Lectures 398, Springer, Vienna, pp. 119–190. [doi](https://doi.org/10.1007/978-3-7091-2486-4_3) · [free PostScript (Samizdat Press, Colorado School of Mines)](https://wpfiles.mines.edu/samizdat/snieder_trampert/snieder_trampert.ps.gz) — Short, intuitive lecture notes on non-uniqueness, the null space and resolution.
- Fichtner, A. (2021). *Lecture Notes on Inverse Theory*. Cambridge Open Engage (preprint). [doi](https://doi.org/10.33774/coe-2021-qpq2j) (free) — Modern, openly available notes that treat both the deterministic and the Bayesian views. They go with the ETH notebooks in Section 8.
- Parker, R. L. (1994). *Geophysical Inverse Theory*. Princeton University Press. [doi](https://doi.org/10.1515/9780691206837) — A more mathematical classic. Read it for its careful treatment of regularisation and of what the data can actually constrain.

### 2. Gravity forward modelling and gravity inversion

- Talwani, M., Worzel, J. L. & Landisman, M. (1959). Rapid gravity computations for two-dimensional bodies with application to the Mendocino submarine fracture zone. *Journal of Geophysical Research* 64(1), 49–59. [doi](https://doi.org/10.1029/JZ064i001p00049) — The polygon method for 2-D gravity anomalies, which is still the standard 2-D forward model.
- Bott, M. H. P. (1960). The use of rapid digital computing methods for direct gravity interpretation of sedimentary basins. *Geophysical Journal of the Royal Astronomical Society* 3(1), 63–67. [doi](https://doi.org/10.1111/j.1365-246X.1960.tb00065.x) — The original iterative scheme for finding basin depth from gravity. It is a simple nonlinear inversion you can code in a few lines. (The journal now indexes as *Geophysical Journal International*.)
- Nagy, D. (1966). The gravitational attraction of a right rectangular prism. *Geophysics* 31(2), 362–371. [doi](https://doi.org/10.1190/1.1439779) — The closed-form prism formula behind most 3-D voxel gravity codes.
- Blakely, R. J. (1995). *Potential Theory in Gravity and Magnetic Applications*. Cambridge University Press. [doi](https://doi.org/10.1017/CBO9780511549816) — The standard reference on gravity and magnetic potential theory and forward modelling.
- Last, B. J. & Kubik, K. (1983). Compact gravity inversion. *Geophysics* 48(6), 713–721. [doi](https://doi.org/10.1190/1.1441501) — Shows how the choice of regulariser (compactness rather than smoothness) changes the recovered body.
- Li, Y. & Oldenburg, D. W. (1998). 3-D inversion of gravity data. *Geophysics* 63(1), 109–119. [doi](https://doi.org/10.1190/1.1444302) — The standard 3-D gravity inversion. It introduces depth weighting to counter gravity's lack of depth resolution.
- Oldenburg, D. W. & Li, Y. (2005). Inversion for applied geophysics: A tutorial. In D. K. Butler (ed.), *Near-Surface Geophysics*, SEG, pp. 89–150. [doi](https://doi.org/10.1190/1.9781560801719.ch5) — A readable tutorial on the full workflow: misfit, model norm, trade-off parameter and depth weighting.

### 3. Regularisation and deterministic optimisation

- Tikhonov, A. N. & Arsenin, V. Y. (1977). *Solutions of Ill-Posed Problems*. V. H. Winston & Sons, Washington DC (distributed by Wiley/Halsted, New York). No DOI. — The founding text of Tikhonov regularisation. Cite it for the history; for learning, use Hansen (2010) or Aster et al. instead.
- Hansen, P. C. (1992). Analysis of discrete ill-posed problems by means of the L-curve. *SIAM Review* 34(4), 561–580. [doi](https://doi.org/10.1137/1034115) — The L-curve method for choosing the regularisation parameter.
- Hansen, P. C. (2010). *Discrete Inverse Problems: Insight and Algorithms*. SIAM. [doi](https://doi.org/10.1137/1.9780898718836) — A short, very readable book on the SVD, Picard plots and how to choose the regularisation parameter.
- Constable, S. C., Parker, R. L. & Constable, C. G. (1987). Occam's inversion: A practical algorithm for generating smooth models from electromagnetic sounding data. *Geophysics* 52(3), 289–300. [doi](https://doi.org/10.1190/1.1442303) — "Find the smoothest model that fits the data": the most widely used regularisation idea in geophysics.
- Levenberg, K. (1944). A method for the solution of certain non-linear problems in least squares. *Quarterly of Applied Mathematics* 2(2), 164–168. [doi](https://doi.org/10.1090/qam/10666); Marquardt, D. W. (1963). An algorithm for least-squares estimation of nonlinear parameters. *Journal of the Society for Industrial and Applied Mathematics* 11(2), 431–441. [doi](https://doi.org/10.1137/0111030) — The two original papers on damped Gauss–Newton (Levenberg–Marquardt).
- Nocedal, J. & Wright, S. J. (2006). *Numerical Optimization* (2nd ed.). Springer. [doi](https://doi.org/10.1007/978-0-387-40065-5) — The standard reference on gradient descent, Newton, quasi-Newton (L-BFGS) and line searches.

### 4. Adjoint method

- Plessix, R.-E. (2006). A review of the adjoint-state method for computing the gradient of a functional with geophysical applications. *Geophysical Journal International* 167(2), 495–503. [doi](https://doi.org/10.1111/j.1365-246X.2006.02978.x) — A short, clear derivation of the adjoint-state method. Read this first.
- Tromp, J., Tape, C. & Liu, Q. (2005). Seismic tomography, adjoint methods, time reversal and banana-doughnut kernels. *Geophysical Journal International* 160(1), 195–216. [doi](https://doi.org/10.1111/j.1365-246X.2004.02453.x) — Shows how adjoints give gradients and sensitivity kernels in a large real inversion.
- Fichtner, A., Bunge, H.-P. & Igel, H. (2006). The adjoint method in seismology: I. Theory. *Physics of the Earth and Planetary Interiors* 157(1–2), 86–104. [doi](https://doi.org/10.1016/j.pepi.2006.03.016) — A general Lagrangian derivation of the adjoint problem. It complements Plessix.

### 5. MCMC and Bayesian inversion

- Metropolis, N., Rosenbluth, A. W., Rosenbluth, M. N., Teller, A. H. & Teller, E. (1953). Equation of state calculations by fast computing machines. *Journal of Chemical Physics* 21(6), 1087–1092. [doi](https://doi.org/10.1063/1.1699114) — The origin of the Metropolis algorithm.
- Hastings, W. K. (1970). Monte Carlo sampling methods using Markov chains and their applications. *Biometrika* 57(1), 97–109. [doi](https://doi.org/10.1093/biomet/57.1.97) — Extends Metropolis to asymmetric proposals, giving the Metropolis–Hastings algorithm.
- Mosegaard, K. & Tarantola, A. (1995). Monte Carlo sampling of solutions to inverse problems. *Journal of Geophysical Research: Solid Earth* 100(B7), 12431–12447. [doi](https://doi.org/10.1029/94JB03097) — The paper that brought MCMC sampling of the posterior into geophysical inversion. Its worked example is a gravity problem.
- Sambridge, M. & Mosegaard, K. (2002). Monte Carlo methods in geophysical inverse problems. *Reviews of Geophysics* 40(3), 1009. [doi](https://doi.org/10.1029/2000RG000089) — An accessible review of Monte Carlo methods in geophysics, covering both their history and how they work.
- Haario, H., Saksman, E. & Tamminen, J. (2001). An adaptive Metropolis algorithm. *Bernoulli* 7(2), 223–242. [doi](https://doi.org/10.2307/3318737) — Learns the proposal covariance from the chain's own history, which is a simple and effective fix for poorly tuned proposals.
- Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A. & Rubin, D. B. (2013). *Bayesian Data Analysis* (3rd ed.). Chapman & Hall/CRC. [doi](https://doi.org/10.1201/b16018) · [free PDF (author-hosted)](http://www.stat.columbia.edu/~gelman/book/BDA3.pdf) — The standard Bayesian statistics text. Chapters 11–12 cover MCMC practice and convergence diagnostics.
- Feng, C. *The Markov-chain Monte Carlo Interactive Gallery* (web app). [link](https://chi-feng.github.io/mcmc-demo/) — Watch Random-Walk Metropolis–Hastings, Adaptive Metropolis, HMC, NUTS and SVGD explore 2-D targets in your browser.

### 6. Ensemble methods

- Evensen, G. (1994). Sequential data assimilation with a nonlinear quasi-geostrophic model using Monte Carlo methods to forecast error statistics. *Journal of Geophysical Research: Oceans* 99(C5), 10143–10162. [doi](https://doi.org/10.1029/94JC00572) — The paper that introduced the Ensemble Kalman Filter (EnKF).
- Evensen, G. (2009). *Data Assimilation: The Ensemble Kalman Filter* (2nd ed.). Springer. [doi](https://doi.org/10.1007/978-3-642-03711-5) — The standard EnKF textbook.
- Emerick, A. A. & Reynolds, A. C. (2013). Ensemble smoother with multiple data assimilation. *Computers & Geosciences* 55, 3–15. [doi](https://doi.org/10.1016/j.cageo.2012.03.011) — ES-MDA, a simple, derivative-free ensemble inversion. Its central update is only a few lines of NumPy.
- Evensen, G., Vossepoel, F. C. & van Leeuwen, P. J. (2022). *Data Assimilation Fundamentals: A Unified Formulation of the State and Parameter Estimation Problem*. Springer. [doi (open access, CC BY 4.0)](https://doi.org/10.1007/978-3-030-96709-3) — A free modern textbook that derives EnKF, ES-MDA and related methods from Bayes' theorem.

### 7. Variational inference

- Blei, D. M., Kucukelbir, A. & McAuliffe, J. D. (2017). Variational inference: A review for statisticians. *Journal of the American Statistical Association* 112(518), 859–877. [doi](https://doi.org/10.1080/01621459.2017.1285773) · [arXiv:1601.00670](https://arxiv.org/abs/1601.00670) — The standard introduction to the ELBO and to VI as optimisation.
- Kucukelbir, A., Tran, D., Ranganath, R., Gelman, A. & Blei, D. M. (2017). Automatic differentiation variational inference. *Journal of Machine Learning Research* 18(14), 1–45. No DOI (JMLR). [free (JMLR)](https://www.jmlr.org/papers/v18/16-107.html) · [arXiv:1603.00788](https://arxiv.org/abs/1603.00788) — ADVI is mean-field or full-rank Gaussian VI driven by automatic differentiation.
- Liu, Q. & Wang, D. (2016). Stein variational gradient descent: A general purpose Bayesian inference algorithm. *Advances in Neural Information Processing Systems* 29 (NIPS 2016). No DOI. [free (NeurIPS)](https://proceedings.neurips.cc/paper/2016/hash/b3ba8f1bee1238a2f37603d90b58898d-Abstract.html) · [arXiv:1608.04471](https://arxiv.org/abs/1608.04471) — SVGD uses interacting particles to approximate the posterior. It sits between MCMC and gradient descent.
- Zhang, X., Nawaz, M. A., Zhao, X. & Curtis, A. (2021). An introduction to variational inference in geophysical inverse problems. *Advances in Geophysics* 62, 73–140. [doi](https://doi.org/10.1016/bs.agph.2021.06.003) · [arXiv:2205.08861](https://arxiv.org/abs/2205.08861) — A tutorial review of ADVI, SVGD and normalising flows with geophysical examples. (Author list confirmed on arXiv.)
- Zhang, X. & Curtis, A. (2020). Seismic tomography using variational inference methods. *Journal of Geophysical Research: Solid Earth* 125(4), e2019JB018589. [doi](https://doi.org/10.1029/2019JB018589) — Compares ADVI and SVGD with MCMC on a real tomography problem.

### 8. Educational resources and open-source tools

- Piggott, M. & Nelson, R. *Applied Inversion Methods*: a first course on inversion for geoscience undergraduates (Imperial College London). [course site](https://matt-piggott.github.io/Geophysical-inversion-undergraduate/) · [GitHub](https://github.com/matt-piggott/Geophysical-inversion-undergraduate) — Lectures and Jupyter exercises at the same level as this notebook.
- Fichtner, A. *Educational software* (ETH Zürich, Seismology and Wave Physics). [link](https://cos.ethz.ch/software/educational.html) — Jupyter notebooks (CC BY 4.0) on inverse theory, Bayes and gravity of extended bodies. They go with Fichtner's lecture notes.
- Cockett, R., Kang, S., Heagy, L. J., Pidlisecky, A. & Oldenburg, D. W. (2015). SimPEG: An open source framework for simulation and gradient based parameter estimation in geophysical applications. *Computers & Geosciences* 85, 142–154. [doi](https://doi.org/10.1016/j.cageo.2015.09.015) · [SimPEG gravity tutorials](https://simpeg.xyz/user-tutorials/gravity-index) ([3-D gravity inversion](https://simpeg.xyz/user-tutorials/inv-gravity-anomaly-3d)) — Production-quality Python implementation of the Li & Oldenburg-style regularised inversion.
- Fatiando a Terra project. *Harmonica*: forward modelling and processing of gravity and magnetic data in Python. [link](https://www.fatiando.org/harmonica/latest/) — Prism and point-mass forward models you can use to check your own code.
- de la Varga, M., Schaaf, A. & Wellmann, F. (2019). GemPy 1.0: open-source stochastic geological modeling and inversion. *Geoscientific Model Development* 12(1), 1–32. [doi (open access)](https://doi.org/10.5194/gmd-12-1-2019) — Implicit 3-D geological modelling with probabilistic inversion, including gravity. Use it to see how geology-driven models are inverted.

#### Verification notes
- **Tarantola free PDF.** The author-hosted copy (`ipgp.fr/~tarantola/.../InverseProblemTheory.pdf`) has returned HTTP 403 to automated requests since about 2025, and may also be blocked in a browser. The Wayback Machine link above serves the same SIAM PDF; I downloaded it and checked it. SIAM's own book page also blocks automated access, but the DOI is confirmed via Crossref.
- **Snieder & Trampert.** The free version is PostScript, not PDF. The Samizdat Press file contains the same chapter text, typeset for the Udine CISM course.
- **No DOIs.** Tikhonov & Arsenin (1977), the JMLR and NeurIPS papers, and the web resources have no DOI. Their URLs were checked instead.
- **Fichtner (2021).** This is a Cambridge Open Engage preprint rather than a formally published book.
- **Aster et al. and Menke.** Crossref lists these DOIs without author metadata. Authorship and edition come from the publisher's and author's pages.

### Deep learning connection

- Goodfellow, I., Bengio, Y. & Courville, A. (2016). *Deep Learning*. MIT Press. [free online](https://www.deeplearningbook.org) — Training a neural network is an inverse problem: minimise a loss (misfit) with gradient descent, compute gradients by backpropagation (the adjoint method), and regularise with weight decay (Tikhonov). Ch. 4, 5.6, 6.5, 7, 8, 17, 19.

