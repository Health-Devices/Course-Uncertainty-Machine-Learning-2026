# 2. Gaussian Models and Bayesian Linear Regression

Gaussians are the workhorse of uncertainty quantification: they stay Gaussian under conditioning, marginalisation and linear maps, so many posteriors can be written in closed form. This chapter builds the Gaussian toolkit and uses it for Bayesian linear regression, where the model returns a predictive distribution rather than a single line.

:::{admonition} After this chapter you should be able to
:class: tip
- Use the marginal, conditional and affine-transformation identities for Gaussians
- Derive conjugate posteriors for Gaussian models from real data
- Compute the posterior and predictive distribution in Bayesian linear regression
:::

## Lecture video

% VIDEO: when the recording is ready, put its YouTube ID in place of VIDEO_ID,
% remove the '% ' in front of <iframe>, and delete the 'Video coming soon' line.
% <iframe width="100%" height="420" src="https://www.youtube-nocookie.com/embed/VIDEO_ID" title="Lecture video" frameborder="0" allowfullscreen></iframe>
*Video coming soon.*

## Slides

| Slides | Pages | |
|---|---|---|
| The Gaussian toolkit | 16 | [PDF](../../Lec2/GaussianFormulasSlides.pdf) |
| Gaussian identities with examples (reference note) | 6 | [PDF](../../Lec2/GaussianFormulas.pdf) |
| Bayesian learning: Gaussian models | 31 | [PDF](../../Lec2/GaussianModels.pdf) |
| Bayesian linear regression | 37 | [PDF](../../Lec2/BayesianLinearRegression.pdf) |

:::{dropdown} Preview: The Gaussian toolkit
<iframe class="slide-preview" src="../../slides/Lec2/GaussianFormulasSlides.pdf" loading="lazy" title="The Gaussian toolkit"></iframe>

:::

:::{dropdown} Preview: Gaussian identities with examples (reference note)
<iframe class="slide-preview" src="../../slides/Lec2/GaussianFormulas.pdf" loading="lazy" title="Gaussian identities with examples (reference note)"></iframe>

:::

:::{dropdown} Preview: Bayesian learning: Gaussian models
<iframe class="slide-preview" src="../../slides/Lec2/GaussianModels.pdf" loading="lazy" title="Bayesian learning: Gaussian models"></iframe>

:::

:::{dropdown} Preview: Bayesian linear regression
<iframe class="slide-preview" src="../../slides/Lec2/BayesianLinearRegression.pdf" loading="lazy" title="Bayesian linear regression"></iframe>

:::

## Notebooks

Open a notebook in Google Colab to run it and change the code. Nothing to install.

| Notebook | Run |
|---|---|
| Gaussian distributions: visual learning<br>*Interactive sliders work when you run it.* | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Health-Devices/Course-Uncertainty-Machine-Learning-2026/blob/master/Lec2/Gaussian_Visual_Learning_Notebook1.ipynb) |
| Gaussian models with real data | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Health-Devices/Course-Uncertainty-Machine-Learning-2026/blob/master/Lec2/Gaussian_Models_Final.ipynb) |
| Bayesian regression using NumPyro (official tutorial) *(external)* | [Open](https://num.pyro.ai/en/stable/tutorials/bayesian_regression.html) |

## Reading

- Chapters 2, 3.3 and 5 of [Villani, M. (2025), *Bayesian Learning*](https://github.com/mattiasvillani/BayesianLearningBook/raw/main/pdf/BayesBook.pdf)
