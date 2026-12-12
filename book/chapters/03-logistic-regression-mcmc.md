# 3. Bayesian Logistic Regression and Monte Carlo Sampling

Most useful posteriors have no closed form. This chapter covers how to judge a probabilistic regressor (metrics and calibration), how to approximate the posterior of logistic regression with the Laplace approximation, and how Markov chain Monte Carlo — from Metropolis–Hastings to Langevin, HMC and NUTS — draws samples from a posterior you can only evaluate up to a constant.

:::{admonition} After this chapter you should be able to
:class: tip
- Evaluate probabilistic predictions with CRPS, PIT histograms and calibration plots
- Fit Bayesian logistic regression with the Laplace approximation
- Explain why MCMC works and diagnose a chain
- Use gradient-based samplers (Langevin, HMC, NUTS)
:::

## Lecture video

% VIDEO: when the recording is ready, put its YouTube ID in place of VIDEO_ID,
% remove the '% ' in front of <iframe>, and delete the 'Video coming soon' line.
% <iframe width="100%" height="420" src="https://www.youtube-nocookie.com/embed/VIDEO_ID" title="Lecture video" frameborder="0" allowfullscreen></iframe>
*Video coming soon.*

## Slides

| Slides | Pages | |
|---|---|---|
| A short linear algebra primer | 11 | [PDF](../../Lec3/LinearAlgebra.pdf) |
| Performance metrics and calibration for Bayesian linear regression | 27 | [PDF](../../Lec3/MetricsCalibration.pdf) |
| Bayesian logistic regression | 30 | [PDF](../../Lec3/LogisticRegression.pdf) |
| Markov chain Monte Carlo (MCMC) sampling | 46 | [PDF](../../Lec3/MCMC.pdf) |
| MCMC sampling, part 2 | 20 | [PDF](../../Lec3/MCMC_Part2.pdf) |
| From drift–diffusion processes to Monte Carlo sampling *(Supplementary)* | 31 | [PDF](../../Lec3/LangevinMC.pdf) |

:::{dropdown} Preview: A short linear algebra primer
<iframe class="slide-preview" src="../../slides/Lec3/LinearAlgebra.pdf" loading="lazy" title="A short linear algebra primer"></iframe>

:::

:::{dropdown} Preview: Performance metrics and calibration for Bayesian linear regression
<iframe class="slide-preview" src="../../slides/Lec3/MetricsCalibration.pdf" loading="lazy" title="Performance metrics and calibration for Bayesian linear regression"></iframe>

:::

:::{dropdown} Preview: Bayesian logistic regression
<iframe class="slide-preview" src="../../slides/Lec3/LogisticRegression.pdf" loading="lazy" title="Bayesian logistic regression"></iframe>

:::

:::{dropdown} Preview: Markov chain Monte Carlo (MCMC) sampling
<iframe class="slide-preview" src="../../slides/Lec3/MCMC.pdf" loading="lazy" title="Markov chain Monte Carlo (MCMC) sampling"></iframe>

:::

:::{dropdown} Preview: MCMC sampling, part 2
<iframe class="slide-preview" src="../../slides/Lec3/MCMC_Part2.pdf" loading="lazy" title="MCMC sampling, part 2"></iframe>

:::

:::{dropdown} Preview: From drift–diffusion processes to Monte Carlo sampling
<iframe class="slide-preview" src="../../slides/Lec3/LangevinMC.pdf" loading="lazy" title="From drift–diffusion processes to Monte Carlo sampling"></iframe>

:::

## Notebooks

Open a notebook in Google Colab to run it and change the code. Nothing to install.

| Notebook | Run |
|---|---|
| CRPS and PIT: interactive explorers | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Health-Devices/Course-Uncertainty-Machine-Learning-2026/blob/master/Lec3/crps_pit_explorer.ipynb) |
| Laplace approximation + logistic regression | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Health-Devices/Course-Uncertainty-Machine-Learning-2026/blob/master/Lec3/Laplace_Approximation_Logistic_Regression.ipynb) |
| Markov chains and MCMC with NumPyro | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Health-Devices/Course-Uncertainty-Machine-Learning-2026/blob/master/Lec3/Lec3a_python_numpyro.ipynb) |
| Gradient-based MCMC: Langevin, HMC and NUTS<br>*Contains many animations; give it a moment to load.* | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Health-Devices/Course-Uncertainty-Machine-Learning-2026/blob/master/Lec3/gradient_mcmc.ipynb) |
| Drift–diffusion processes and Langevin Monte Carlo<br>*Supplementary* | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Health-Devices/Course-Uncertainty-Machine-Learning-2026/blob/master/Lec3/langevin_MALA.ipynb) |

## Reading

- Chapters 8.2 and 10 of [Villani, M. (2025), *Bayesian Learning*](https://github.com/mattiasvillani/BayesianLearningBook/raw/main/pdf/BayesBook.pdf)
- [Friedman, R. (2022), *A Simplified Overview of Langevin Dynamics*](https://friedmanroy.github.io/blog/2022/Langevin/)
