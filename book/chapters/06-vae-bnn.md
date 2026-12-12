# 6. Variational Autoencoders and Bayesian Neural Networks

Neural networks can output whole probability distributions instead of single numbers. This chapter uses that idea twice: variational autoencoders learn a latent model of the data (applied here to anomaly detection in wearable breathing signals), and Bayesian neural networks put uncertainty on the network weights themselves, with MCMC, variational inference and Monte Carlo dropout.

:::{admonition} After this chapter you should be able to
:class: tip
- Use a neural network to parameterise a probability distribution
- Train a VAE and use it for anomaly detection on sensor data
- Compare MCMC, variational inference and MC dropout for Bayesian neural networks
:::

## Lecture video

% VIDEO: when the recording is ready, put its YouTube ID in place of VIDEO_ID,
% remove the '% ' in front of <iframe>, and delete the 'Video coming soon' line.
% <iframe width="100%" height="420" src="https://www.youtube-nocookie.com/embed/VIDEO_ID" title="Lecture video" frameborder="0" allowfullscreen></iframe>
*Video coming soon.*

## Slides

| Slides | Pages | |
|---|---|---|
| Neural networks as parameterizers of probability distributions | 28 | [PDF](../../Lec6/NN_Parameterization.pdf) |
| Variational autoencoders *(Adapted from P. Schulz and W. Aziz, VITutorial)* | 34 | [PDF](../../Lec6/VAE.pdf) |
| Case study: VAE for wearable respiration monitoring | 18 | [PDF](../../Lec6/VAE_Breathing_Anomaly.pdf) |
| Bayesian neural networks and Monte Carlo dropout | 35 | [PDF](../../Lec6/BNN.pdf) |

:::{dropdown} Preview: Neural networks as parameterizers of probability distributions
<iframe class="slide-preview" src="../../slides/Lec6/NN_Parameterization.pdf" loading="lazy" title="Neural networks as parameterizers of probability distributions"></iframe>

:::

:::{dropdown} Preview: Variational autoencoders
<iframe class="slide-preview" src="../../slides/Lec6/VAE.pdf" loading="lazy" title="Variational autoencoders"></iframe>

:::

:::{dropdown} Preview: Case study: VAE for wearable respiration monitoring
<iframe class="slide-preview" src="../../slides/Lec6/VAE_Breathing_Anomaly.pdf" loading="lazy" title="Case study: VAE for wearable respiration monitoring"></iframe>

:::

:::{dropdown} Preview: Bayesian neural networks and Monte Carlo dropout
<iframe class="slide-preview" src="../../slides/Lec6/BNN.pdf" loading="lazy" title="Bayesian neural networks and Monte Carlo dropout"></iframe>

:::

## Notebooks

Open a notebook in Google Colab to run it and change the code. Nothing to install.

| Notebook | Run |
|---|---|
| Neural networks as parameterizers: companion notebook | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Health-Devices/Course-Uncertainty-Machine-Learning-2026/blob/master/Lec6/NN_Parameterization_Notebook.ipynb) |
| Wearable sensor case study: VAE for breathing anomaly detection | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Health-Devices/Course-Uncertainty-Machine-Learning-2026/blob/master/Lec6/VAE_Breathing_Anomaly.ipynb) |
| Bayesian neural networks: implementation and inference | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Health-Devices/Course-Uncertainty-Machine-Learning-2026/blob/master/Lec6/Bnn_notebook.ipynb) |

## Reading

- Kingma, D. P. and Welling, M., *An Introduction to Variational Autoencoders*
- [Variational autoencoder](https://phuijse.github.io/BLNNbook/chapters/neural_networks/vae.html), from *Bayesian Learning and Neural Networks* by P. Huijse
- [Bayesian neural networks with NumPyro](https://phuijse.github.io/BLNNbook/chapters/neural_networks/bayesian.html), from *Bayesian Learning and Neural Networks* by P. Huijse
- [DPM 2: Variational inference for deep continuous LVMs](https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/DL2/deep_probabilistic_models_II/tutorial_2b.html) by W. Aziz
