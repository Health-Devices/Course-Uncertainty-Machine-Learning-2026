# 8. Sensor Fusion and Data Association

Real systems combine many imperfect sensors. This chapter shows how to fuse measurements optimally when their errors are known, how to stay safe with covariance intersection when correlations are unknown, how to gate and associate measurements with tracks, and how deep multimodal networks fuse sensor streams.

:::{admonition} After this chapter you should be able to
:class: tip
- Fuse independent Gaussian measurements by precision weighting
- Apply covariance intersection inside a Kalman filter
- Use gating and data association for multi-target tracking
- Describe early, late and intermediate fusion in deep multimodal models
:::

## Lecture video

% VIDEO: when the recording is ready, put its YouTube ID in place of VIDEO_ID,
% remove the '% ' in front of <iframe>, and delete the 'Video coming soon' line.
% <iframe width="100%" height="420" src="https://www.youtube-nocookie.com/embed/VIDEO_ID" title="Lecture video" frameborder="0" allowfullscreen></iframe>
*Video coming soon.*

## Slides

| Slides | Pages | |
|---|---|---|
| Sensor fusion and association | 52 | [PDF](../../Lec8/Sensor_Fusion.pdf) |
| Deep learning for multimodal sensor fusion | 45 | [PDF](../../Lec8/MultimodalLearning.pdf) |

:::{dropdown} Preview: Sensor fusion and association
<iframe class="slide-preview" src="../../slides/Lec8/Sensor_Fusion.pdf" loading="lazy" title="Sensor fusion and association"></iframe>

:::

:::{dropdown} Preview: Deep learning for multimodal sensor fusion
<iframe class="slide-preview" src="../../slides/Lec8/MultimodalLearning.pdf" loading="lazy" title="Deep learning for multimodal sensor fusion"></iframe>

:::

## Notebooks

Open a notebook in Google Colab to run it and change the code. Nothing to install.

| Notebook | Run |
|---|---|
| Traditional sensor fusion, gating and data association<br>*Interactive sliders work when you run it.* | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Health-Devices/Course-Uncertainty-Machine-Learning-2026/blob/master/Lec8/notebook_traditional_fusion.ipynb) |
| Covariance intersection inside the Kalman filter<br>*Run it to see the outputs.* | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Health-Devices/Course-Uncertainty-Machine-Learning-2026/blob/master/Lec8/ci_vs_kf.ipynb) |

## Reading

- Li, X. R. and Jilkov, V. P. (2001), *Survey of maneuvering target tracking: III. Measurement models*, Signal and Data Processing of Small Targets, SPIE
