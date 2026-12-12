# 9. Decision Making Under Uncertainty

Uncertainty matters because decisions depend on it. This chapter moves from Bayesian decision theory to Markov decision processes and reinforcement learning, and uses an advertising bandit to show how Thompson sampling turns posterior uncertainty into exploration — with Beta posteriors, a Kalman filter and an ensemble.

:::{admonition} After this chapter you should be able to
:class: tip
- Choose actions that minimise expected loss under a posterior
- Formulate a Markov decision process
- Implement Thompson sampling with Bayesian, Kalman and ensemble posteriors
:::

## Lecture video

% VIDEO: when the recording is ready, put its YouTube ID in place of VIDEO_ID,
% remove the '% ' in front of <iframe>, and delete the 'Video coming soon' line.
% <iframe width="100%" height="420" src="https://www.youtube-nocookie.com/embed/VIDEO_ID" title="Lecture video" frameborder="0" allowfullscreen></iframe>
*Video coming soon.*

## Slides

| Slides | Pages | |
|---|---|---|
| Decision making under uncertainty (B. Xia) | 57 | [PDF](../../Lec9/Ch34_Decision_Making_Under_Uncertainty.pdf) |
| Reinforcement learning under uncertainty (B. Xia) | 26 | [PDF](../../Lec9/ch_35_Reinforcement_Learning.pdf) |

:::{dropdown} Preview: Decision making under uncertainty (B. Xia)
<iframe class="slide-preview" src="../../slides/Lec9/Ch34_Decision_Making_Under_Uncertainty.pdf" loading="lazy" title="Decision making under uncertainty (B. Xia)"></iframe>

:::

:::{dropdown} Preview: Reinforcement learning under uncertainty (B. Xia)
<iframe class="slide-preview" src="../../slides/Lec9/ch_35_Reinforcement_Learning.pdf" loading="lazy" title="Reinforcement learning under uncertainty (B. Xia)"></iframe>

:::

## Notebooks

Open a notebook in Google Colab to run it and change the code. Nothing to install.

| Notebook | Run |
|---|---|
| Ad bandit 1: Bayesian Thompson sampling | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Health-Devices/Course-Uncertainty-Machine-Learning-2026/blob/master/Lec9/01_bandit_bayesian.ipynb) |
| Ad bandit 2: Kalman Thompson sampling | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Health-Devices/Course-Uncertainty-Machine-Learning-2026/blob/master/Lec9/02_bandit_kalman.ipynb) |
| Ad bandit 3: Ensemble Thompson sampling | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Health-Devices/Course-Uncertainty-Machine-Learning-2026/blob/master/Lec9/03_bandit_ensemble.ipynb) |

## Other material

- [UAV soft actor-critic example (PowerPoint, 21 MB)](https://github.com/Health-Devices/Course-Uncertainty-Machine-Learning-2026/raw/master/Lec9/UAV_SAC_example.pptx)

## Reading

- Murphy, K. P., *Probabilistic Machine Learning: Advanced Topics*, Chapters 34 and 35
