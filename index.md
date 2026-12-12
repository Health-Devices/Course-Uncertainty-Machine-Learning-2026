# Uncertainty-Aware Machine Learning for Engineers

**From measurement uncertainty to Bayesian deep learning, filtering and conformal prediction**

A sensor reading, a model's prediction and a control decision are only as useful as our knowledge of how far we can trust them. This open course teaches the methods engineers use to quantify, propagate and evaluate uncertainty, starting with Bayesian modeling and Gaussian models and ending with Bayesian neural networks, calibration, conformal prediction and decision making.

Each topic has lecture slides, notebooks that open in Google Colab with one click, and suggested reading. Lectures are being written up as book chapters with worked computations, interactive figures and exercises, starting with topic 4: [state space models](book/lectures/04-ssm/index.md), [the Kalman filter](book/lectures/04-kalman/index.md) and [particle filters](book/lectures/04-particle/index.md).

:::{admonition} All the slides in one PDF
:class: tip
[Download all lecture slides](book/downloads/UncertaintyInMachineLearningAllSlides.pdf) as a single PDF (885 pages, 18 MB). It opens with a clickable table of contents, and the PDF bookmarks take you to each topic and lecture.
:::

```{image} book/images/learning-path.svg
:alt: Course learning path. Part I Foundations, chapters 1 to 3. Part II Inference over time, chapter 4. Part III Deep probabilistic models, chapters 5 and 6. Part IV Trust and decisions, chapters 7 to 9. Then the course review.
:width: 100%
:align: center
```

## Course at a glance

| Chapter | What you will learn | Slides | Notebooks |
|---|---|:---:|:---:|
| [1. Probabilistic reasoning](book/chapters/01-probabilistic-reasoning.md) | Sources of uncertainty, prior, likelihood and posterior | 2 | 1 |
| [2. Gaussian models and Bayesian linear regression](book/chapters/02-gaussian-models-regression.md) | The Gaussian toolkit, conjugate posteriors, predictive distributions | 4 | 2 |
| [3. Logistic regression and Monte Carlo sampling](book/chapters/03-logistic-regression-mcmc.md) | Metrics and calibration, Laplace approximation, MCMC, HMC and NUTS | 6 | 5 |
| [4. Kalman and particle filters](book/chapters/04-kalman-particle-filters.md) **(book chapters)** | State space models, Kalman filtering, particle filtering | 3 | 3 |
| [5. Variational inference](book/chapters/05-variational-inference.md) | KL divergence, the ELBO, stochastic VI | 2 | 2 |
| [6. VAEs and Bayesian neural networks](book/chapters/06-vae-bnn.md) | Networks that output distributions, VAEs, BNNs, MC dropout | 4 | 3 |
| [7. Calibration and conformal prediction](book/chapters/07-calibration-conformal.md) | Proper scoring rules, calibration, coverage guarantees | 2 | 2 |
| [8. Sensor fusion](book/chapters/08-sensor-fusion.md) | Optimal fusion, covariance intersection, data association | 2 | 2 |
| [9. Decision making under uncertainty](book/chapters/09-decision-making.md) | Bayesian decisions, MDPs, reinforcement learning, Thompson sampling | 2 | 3 |
| [10. Course review](book/chapters/10-review.md) | Recurring patterns, open problems, revision problems | 2 | – |

## Built around engineering problems

The notebooks apply the methods to problems engineers meet in practice:

- **Wearable sensing:** a variational autoencoder that detects anomalies in breathing signals ([Chapter 6](book/chapters/06-vae-bnn.md))
- **Target tracking:** particle filters for bearings-only tracking ([Chapter 4](book/chapters/04-kalman-particle-filters.md))
- **Multi-sensor systems:** fusion, covariance intersection, gating and data association ([Chapter 8](book/chapters/08-sensor-fusion.md))
- **Trustworthy perception:** conformal prediction for object detection ([Chapter 7](book/chapters/07-calibration-conformal.md))
- **Sequential decisions:** Thompson sampling with Bayesian, Kalman and ensemble posteriors ([Chapter 9](book/chapters/09-decision-making.md))

## Who this course is for

Graduate students and practising engineers who know basic probability, linear algebra and Python. No prior Bayesian statistics is needed. New to the tools? Start with [How to use this course](book/how-to-use.md).

## About

This material comes from the graduate course *Uncertainty Evaluation in Engineering Measurements and Machine Learning* (ELG 5218 / CSI 5218 / EACJ 5600) at the University of Ottawa, taught by [Miodrag Bolic](https://www.site.uottawa.ca/~mbolic). The [course syllabus](Syllabus2.pdf) gives the schedule and assessment for the 2026 offering.

The course material is open: text, slides and figures are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and code under the MIT License, so you can reuse and adapt it with attribution. See [License and reuse](book/license.md).

Found a mistake or have a suggestion? [Open an issue](https://github.com/Health-Devices/Course-Uncertainty-Machine-Learning-2026/issues) on GitHub or [email the instructor](mailto:mbolic@site.uottawa.ca).

### How to cite

```bibtex
@misc{bolic2026uncertainty,
  author       = {Bolic, Miodrag},
  title        = {Uncertainty-Aware Machine Learning for Engineers},
  year         = {2026},
  howpublished = {\url{https://health-devices.github.io/Course-Uncertainty-Machine-Learning-2026/}},
  note         = {Course material, University of Ottawa}
}
```
