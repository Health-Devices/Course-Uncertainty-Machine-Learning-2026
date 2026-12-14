# 4. State Space Models, Kalman and Particle Filters

Engineering systems change over time and are observed through noisy sensors. State space models describe this, and Bayesian filtering tracks the hidden state and its uncertainty as each new measurement arrives. The Kalman filter gives the exact answer for linear-Gaussian systems; particle filters handle nonlinear, non-Gaussian ones such as bearings-only target tracking.

:::{admonition} After this chapter you should be able to
:class: tip
- Write a time series or a physical system as a discrete-time state space model
- Discretize a continuous-time model and check the result for stability
- Derive and implement the Kalman filter predict and update steps
- Implement a bootstrap particle filter and understand its failure modes
:::

## Read the chapters

This topic is written up as a book in three parts, with worked computations, interactive figures and problems.

**[4.1 State space models](../lectures/04-ssm/index.md)**

1. [Why state space models?](../lectures/04-ssm/01-why-state-space-models.md)
1. [The linear-Gaussian state space model](../lectures/04-ssm/02-linear-gaussian-ssm.md)
1. [From continuous to discrete time](../lectures/04-ssm/03-discretization.md)
1. [Latent variables and the probabilistic view](../lectures/04-ssm/04-latent-variables.md)
1. [Applications and summary](../lectures/04-ssm/05-applications-summary.md)
1. [Exercises: state space models](../lectures/04-ssm/06-exercises.md)

**[4.2 The Kalman filter](../lectures/04-kalman/index.md)**

1. [The filtering problem and the Bayesian filter](../lectures/04-kalman/01-bayesian-filtering.md)
1. [From the Bayesian filter to the Kalman filter](../lectures/04-kalman/02-from-bayes-to-kalman.md)
1. [The one-dimensional Kalman filter](../lectures/04-kalman/03-kalman-1d.md)
1. [Understanding the covariance](../lectures/04-kalman/04-covariance.md)
1. [Understanding the Kalman gain](../lectures/04-kalman/05-kalman-gain.md)
1. [Tuning and failure modes](../lectures/04-kalman/06-tuning-failure-modes.md)
1. [2-D tracking, properties and extensions](../lectures/04-kalman/07-tracking-and-extensions.md)
1. [Review and practice: Kalman filtering](../lectures/04-kalman/08-exercises.md)

**[4.3 Particle filters](../lectures/04-particle/index.md)**

1. [Monte Carlo and importance sampling](../lectures/04-particle/01-monte-carlo-importance-sampling.md)
1. [Sequential importance sampling and the bootstrap filter](../lectures/04-particle/02-sequential-importance-sampling.md)
1. [Resampling, degeneracy and the effective sample size](../lectures/04-particle/03-resampling-degeneracy.md)
1. [Example: bearings-only tracking](../lectures/04-particle/04-bearings-only-tracking.md)
1. [Better proposals, strengths and limits](../lectures/04-particle/05-proposals-and-summary.md)
1. [Exercises: particle filtering](../lectures/04-particle/06-exercises.md)

All slides and notebooks for the lecture are below.

## Lecture video

% VIDEO: when the recording is ready, put its YouTube ID in place of VIDEO_ID,
% remove the '% ' in front of <iframe>, and delete the 'Video coming soon' line.
% <iframe width="100%" height="420" src="https://www.youtube-nocookie.com/embed/VIDEO_ID" title="Lecture video" frameborder="0" allowfullscreen></iframe>
*Video coming soon.*

## Slides

| Slides | Pages | |
|---|---|---|
| State space models | 24 | [PDF](../../Lec4/ssm_slides.pdf) |
| The Kalman filter | 61 | [PDF](../../Lec4/Kalman_filter_slides.pdf) |
| Theory and implementation of particle filters | 45 | [PDF](../../Lec4/Particle_filter_slides.pdf) |

:::{dropdown} Preview: State space models
<iframe class="slide-preview" src="../../slides/Lec4/ssm_slides.pdf" loading="lazy" title="State space models"></iframe>

:::

:::{dropdown} Preview: The Kalman filter
<iframe class="slide-preview" src="../../slides/Lec4/Kalman_filter_slides.pdf" loading="lazy" title="The Kalman filter"></iframe>

:::

:::{dropdown} Preview: Theory and implementation of particle filters
<iframe class="slide-preview" src="../../slides/Lec4/Particle_filter_slides.pdf" loading="lazy" title="Theory and implementation of particle filters"></iframe>

:::

## Notebooks

Open a notebook in Google Colab to run it and change the code. Nothing to install.

| Notebook | Run |
|---|---|
| State space models: from time series to Kalman filtering | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Health-Devices/Course-Uncertainty-Machine-Learning-2026/blob/master/Lec4/ssm_examples.ipynb) |
| The Kalman filter: interactive companion to the slides<br>*Contains many animations; give it a moment to load.* | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Health-Devices/Course-Uncertainty-Machine-Learning-2026/blob/master/Lec4/KalmanFilters.ipynb) |
| Improved particle filters for bearings-only tracking | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Health-Devices/Course-Uncertainty-Machine-Learning-2026/blob/master/Lec4/bearings_only_particle_filter.ipynb) |
| Kalman and Bayesian Filters in Python (R. Labbe) *(external)* | [Open](https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python) |

## Reading

- Chapter 17 of [Villani, M. (2025), *Bayesian Learning*](https://github.com/mattiasvillani/BayesianLearningBook/raw/main/pdf/BayesBook.pdf)
- Chapters 4 and 7 of [Särkkä, S., *Bayesian Filtering and Smoothing*](https://users.aalto.fi/~ssarkka/pub/cup_book_online_20131111.pdf)
- [Labbe, R., *Kalman and Bayesian Filters in Python*](https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python)
