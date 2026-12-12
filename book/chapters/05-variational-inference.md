# 5. Variational Inference

Variational inference replaces sampling with optimisation: pick a family of simple distributions and find the member closest to the posterior by maximising the ELBO. This chapter goes from entropy and KL divergence to stochastic variational inference, and then treats VI as a computation, from a noisy sensor model all the way to Bayesian neural networks.

:::{admonition} After this chapter you should be able to
:class: tip
- Explain entropy, KL divergence and the evidence lower bound (ELBO)
- Derive mean-field and stochastic variational inference
- Use reparameterisation gradients to fit a variational posterior
:::

## Lecture video

% VIDEO: when the recording is ready, put its YouTube ID in place of VIDEO_ID,
% remove the '% ' in front of <iframe>, and delete the 'Video coming soon' line.
% <iframe width="100%" height="420" src="https://www.youtube-nocookie.com/embed/VIDEO_ID" title="Lecture video" frameborder="0" allowfullscreen></iframe>
*Video coming soon.*

## Slides

| Slides | Pages | |
|---|---|---|
| Variational inference | 58 | [PDF](../../Lec5/VariationalInference.pdf) |
| Variational inference by computation | 19 | [PDF](../../Lec5/VariationalInference_Computational.pdf) |

:::{dropdown} Preview: Variational inference
<iframe class="slide-preview" src="../../slides/Lec5/VariationalInference.pdf" loading="lazy" title="Variational inference"></iframe>

:::

:::{dropdown} Preview: Variational inference by computation
<iframe class="slide-preview" src="../../slides/Lec5/VariationalInference_Computational.pdf" loading="lazy" title="Variational inference by computation"></iframe>

:::

## Notebooks

Open a notebook in Google Colab to run it and change the code. Nothing to install.

| Notebook | Run |
|---|---|
| From entropy to SVI | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Health-Devices/Course-Uncertainty-Machine-Learning-2026/blob/master/Lec5/From_entropy_to_SVI_2.ipynb) |
| Variational inference by computation<br>*Contains many animations; give it a moment to load.* | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Health-Devices/Course-Uncertainty-Machine-Learning-2026/blob/master/Lec5/VI_Computational_Notebook.ipynb) |
| Stochastic variational inference with NumPyro (P. Huijse) *(external)* | [Open](https://phuijse.github.io/BLNNbook/chapters/variational/svi.html) |
