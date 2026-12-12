# 7. Calibration, Proper Scoring Rules and Conformal Prediction

An uncertainty estimate is only useful if it can be trusted. Proper scoring rules reward honest probabilities, and calibration checks whether a model's stated confidence matches how often it is right. Conformal prediction then wraps any trained model, including deep object detectors, to give prediction sets and intervals with a finite-sample coverage guarantee.

:::{admonition} After this chapter you should be able to
:class: tip
- Score probabilistic forecasts with proper scoring rules
- Measure and fix miscalibration (reliability diagrams, recalibration)
- Implement split conformal prediction for classification and regression
:::

## Lecture video

% VIDEO: when the recording is ready, put its YouTube ID in place of VIDEO_ID,
% remove the '% ' in front of <iframe>, and delete the 'Video coming soon' line.
% <iframe width="100%" height="420" src="https://www.youtube-nocookie.com/embed/VIDEO_ID" title="Lecture video" frameborder="0" allowfullscreen></iframe>
*Video coming soon.*

## Slides

| Slides | Pages | |
|---|---|---|
| Proper scoring rules and calibration | 34 | [PDF](../../Lec7/Proper_Scoring_Rules_and_Calibration.pdf) |
| Conformal prediction | 23 | [PDF](../../Lec7/Conformal_Prediction.pdf) |

:::{dropdown} Preview: Proper scoring rules and calibration
<iframe class="slide-preview" src="../../slides/Lec7/Proper_Scoring_Rules_and_Calibration.pdf" loading="lazy" title="Proper scoring rules and calibration"></iframe>

:::

:::{dropdown} Preview: Conformal prediction
<iframe class="slide-preview" src="../../slides/Lec7/Conformal_Prediction.pdf" loading="lazy" title="Conformal prediction"></iframe>

:::

## Notebooks

Open a notebook in Google Colab to run it and change the code. Nothing to install.

| Notebook | Run |
|---|---|
| Probabilistic calibration and proper scoring rules | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Health-Devices/Course-Uncertainty-Machine-Learning-2026/blob/master/Lec7/calibration_lab_notebook.ipynb) |
| Conformal prediction: finite-sample prediction sets and intervals<br>*Uses a GPU runtime in Colab for the object-detection part.* | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Health-Devices/Course-Uncertainty-Machine-Learning-2026/blob/master/Lec7/conformal_prediction_lab_notebook.ipynb) |

## Reading

- Murphy, K. P., *Probabilistic Machine Learning: Advanced Topics*, Sections 14.2 and 14.3 (calibration and proper scoring rules)
- [Calibration tutorial (L. Ferrer)](https://github.com/luferrer/CalibrationTutorial)
- [Conformal prediction: a gentle introduction and code (A. Angelopoulos)](https://github.com/aangelopoulos/conformal-prediction)
